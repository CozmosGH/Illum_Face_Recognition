"""
LMDB Preparation Script for CoLearning Dataset

This script converts the CoLearningDataset (thousands of small .jpg/.npy files)
into a single LMDB binary file for fast I/O during training.

Usage:
    python scripts/prepare_lmdb.py

Output:
    - train.lmdb: Training data in LMDB format
    - val.lmdb: Validation data in LMDB format

Performance:
    - 100-1000x faster random access
    - Reduces disk I/O from thousands of seeks to sequential reads
    - Enables efficient data loading with multiple workers
"""

import os
import sys
import lmdb
import pickle
import cv2
import numpy as np
from tqdm import tqdm
from pathlib import Path
import argparse

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.colearning_dataset import CoLearningDataset
import torch
from torch.utils.data import DataLoader


def serialize_sample(rgb_img, depth_img, lowlight_img, label, illum_class):
    """
    Serialize a single training sample.

    Args:
        rgb_img: RGB image tensor (3, H, W) in range [-1, 1]
        depth_img: Depth image tensor (1, H, W) normalized
        lowlight_img: Lowlight image tensor (3, H, W) in range [-1, 1]
        label: Identity label (int)
        illum_class: Illumination class (int)

    Returns:
        Serialized bytes for LMDB storage
    """
    # Convert tensors to numpy arrays
    rgb_np = rgb_img.numpy().transpose(1, 2, 0)  # (H, W, 3)
    lowlight_np = lowlight_img.numpy().transpose(1, 2, 0)  # (H, W, 3)
    depth_np = depth_img.numpy()[0]  # (H, W)

    # Denormalize RGB and Lowlight images to [0, 255] for JPEG encoding
    # They are normalized with mean=0.5, std=0.5, so range is [-1, 1]
    rgb_np = ((rgb_np * 0.5 + 0.5) * 255).astype(np.uint8)
    lowlight_np = ((lowlight_np * 0.5 + 0.5) * 255).astype(np.uint8)

    # Encode RGB and Lowlight as JPEG bytes (compression)
    _, rgb_bytes = cv2.imencode(
        ".jpg",
        cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )
    _, lowlight_bytes = cv2.imencode(
        ".jpg",
        cv2.cvtColor(lowlight_np, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    # Depth: Keep as float32 bytes (already normalized)
    depth_bytes = depth_np.astype(np.float32).tobytes()

    # Create sample dictionary
    sample = {
        "rgb": rgb_bytes.tobytes(),
        "lowlight": lowlight_bytes.tobytes(),
        "depth": depth_bytes,
        "depth_shape": depth_np.shape,  # Store shape for reconstruction
        "label": int(label),
        "illum_class": int(illum_class),
    }

    # Serialize with pickle (msgpack doesn't handle bytes well)
    return pickle.dumps(sample, protocol=pickle.HIGHEST_PROTOCOL)


def create_lmdb(dataset, output_path, map_size_gb=100):
    """
    Create LMDB database from dataset.

    Args:
        dataset: CoLearningDataset instance
        output_path: Path to output .lmdb file
        map_size_gb: Maximum LMDB size in GB (default: 100GB)
    """
    import time
    import shutil

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Compute map size in bytes
    map_size = int(map_size_gb * 1024 * 1024 * 1024)

    # Delete existing LMDB at this path if it exists
    if output_path.exists():
        if output_path.is_file():
            output_path.unlink()
        else:
            shutil.rmtree(output_path)

    # Open LMDB environment
    print(f"\nCreating LMDB at: {output_path}")
    print(f"Map size: {map_size_gb} GB")

    env = lmdb.open(
        str(output_path),
        map_size=map_size,
        readonly=False,
        meminit=False,
        map_async=True,
        writemap=False,
        subdir=True,
    )

    print(f"\nInitializing DataLoader...")
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,  # Important: maintain index order
        num_workers=4,
        pin_memory=False,
    )

    # Write data to LMDB
    total_size = 0
    num_samples = len(dataset)
    start_time = time.time()

    print(f"\nProcessing {num_samples:,} samples...")

    txn = env.begin(write=True)

    for idx, (rgb, depth, lowlight, label, illum_class) in enumerate(
        tqdm(loader, desc="Writing to LMDB", unit="samples")
    ):
        # Remove batch dimension
        rgb = rgb.squeeze(0)
        depth = depth.squeeze(0)
        lowlight = lowlight.squeeze(0)
        label = label.item()
        illum_class = illum_class.item()

        # Serialize sample
        serialized = serialize_sample(rgb, depth, lowlight, label, illum_class)

        key = f"{idx:08d}".encode("ascii")
        txn.put(key, serialized)

        total_size += len(serialized)

    # Final commit
    txn.commit()

    # Store metadata (overwrite/update)
    with env.begin(write=True) as txn:
        metadata = {
            "num_samples": num_samples,
            "num_classes": dataset.get_num_classes(),
            "input_shape": dataset.input_shape,
            "depth_clip_max": dataset.depth_clip_max,
            "depth_mean": dataset.depth_mean,
            "depth_std": dataset.depth_std,
        }
        txn.put(b"__metadata__", pickle.dumps(metadata))

    env.sync()
    env.close()

    elapsed_total = time.time() - start_time
    elapsed_minutes = elapsed_total / 60
    elapsed_hours = elapsed_total / 3600

    print("LMDB CREATION COMPLETE!")
    print(f"\nDataset Statistics:")
    print(f"  Dataset size (entries in index): {num_samples:,}")
    print(f"  Bytes actually written this run: {total_size / (1024**3):.2f} GB")
    if num_samples > 0:
        print(f"  Avg size per written sample: {total_size / num_samples / 1024:.2f} KB")

    print(f"\nPerformance:")
    print(f"  Total time this run: {elapsed_minutes:.1f} minutes ({elapsed_hours:.2f} hours)")
    if elapsed_total > 0 and num_samples > 0:
        print(f"  Processing speed: {num_samples / elapsed_total:.1f} samples/sec")
        print(f"  Throughput: {total_size / elapsed_total / (1024**2):.1f} MB/sec")

    return metadata


def main():
    """
    Simplified LMDB preparation script with hardcoded paths.

    Edit these values below to customize:
    """
    # ============================================================================
    # CONFIGURATION - Edit these values as needed
    # ============================================================================

    # Input data paths
    RGB_ROOT = r""
    DEPTH_ROOTS = [
    ]
    LOWLIGHT_ROOT = r""

    # Output directory
    OUTPUT_DIR = r""

    # Dataset parameters
    LOWLIGHT_ANGLE = "random"  # Which angle to use (sh0-sh9)

    VAL_SPLIT = 0.2  # 20% validation split
    SEED = 42  # Random seed for reproducibility

    # LMDB map sizes (virtual allocation, not actual disk usage)
    TRAIN_MAP_SIZE_GB = 70  # 90GB for training set
    VAL_MAP_SIZE_GB = 20  # 30GB for validation set

    # ============================================================================
    # No need to edit below this line
    # ============================================================================

    class Args:
        """Simple args container"""
        rgb_root = RGB_ROOT
        depth_root = DEPTH_ROOTS
        lowlight_root = LOWLIGHT_ROOT
        output_dir = OUTPUT_DIR
        lowlight_angle = LOWLIGHT_ANGLE
        val_split = VAL_SPLIT
        seed = SEED
        train_map_size_gb = TRAIN_MAP_SIZE_GB
        val_map_size_gb = VAL_MAP_SIZE_GB

    args = Args()

    # Fixed parameters (from colearning_dataset.py)
    INPUT_SHAPE = (3, 112, 112)
    DEPTH_CLIP_MAX = 448.08
    DEPTH_MEAN = 258.78
    DEPTH_STD = 116.88

    print("=" * 80)
    print("LMDB Dataset Preparation")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  RGB Root:      {args.rgb_root}")
    print(f"  Depth Root:    {args.depth_root}")
    print(f"  Lowlight Root: {args.lowlight_root}")
    print(f"  Output Dir:    {args.output_dir}")
    print(f"  Lowlight Angle: {args.lowlight_angle}")
    print(f"  Val Split:     {args.val_split}")
    print(f"  Train Map Size: {args.train_map_size_gb} GB")
    print(f"  Val Map Size:   {args.val_map_size_gb} GB")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # ========================================================================
    # Create Training Set
    # ========================================================================
    print("\n" + "=" * 80)
    print("CREATING TRAINING SET")
    print("=" * 80)

    train_dataset = CoLearningDataset(
        rgb_root=args.rgb_root,
        depth_root=args.depth_root,
        lowlight_root=args.lowlight_root,
        phase="train",
        input_shape=INPUT_SHAPE,
        depth_clip_max=DEPTH_CLIP_MAX,
        depth_mean=DEPTH_MEAN,
        depth_std=DEPTH_STD,
        lowlight_angle=args.lowlight_angle,
        use_all_angles=False,
        val_split=args.val_split,
        seed=args.seed,
    )

    train_output = os.path.join(args.output_dir, "train.lmdb")
    train_metadata = create_lmdb(
        train_dataset,
        train_output,
        args.train_map_size_gb,
    )

    # Save metadata
    metadata_path = os.path.join(args.output_dir, "train_metadata.pkl")
    with open(metadata_path, "wb") as f:
        pickle.dump(train_metadata, f)
    print(f"\n✓ Saved metadata to: {metadata_path}")

    # ========================================================================
    # Create Validation Set
    # ========================================================================
    print("\n" + "=" * 80)
    print("CREATING VALIDATION SET")
    print("=" * 80)

    val_dataset = CoLearningDataset(
        rgb_root=args.rgb_root,
        depth_root=args.depth_root,
        lowlight_root=args.lowlight_root,
        phase='val',
        input_shape=INPUT_SHAPE,
        depth_clip_max=DEPTH_CLIP_MAX,
        depth_mean=DEPTH_MEAN,
        depth_std=DEPTH_STD,
        lowlight_angle=args.lowlight_angle,
        use_all_angles=False,
        val_split=args.val_split,
        seed=args.seed
    )

    val_output = os.path.join(args.output_dir, "val.lmdb")
    val_metadata = create_lmdb(
        val_dataset,
        val_output,
        args.val_map_size_gb,
    )

    # Save metadata
    metadata_path = os.path.join(args.output_dir, "val_metadata.pkl")
    with open(metadata_path, "wb") as f:
        pickle.dump(val_metadata, f)
    print(f"\n✓ Saved metadata to: {metadata_path}")

    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "=" * 80)
    print("✓ LMDB PREPARATION COMPLETE!")
    print("=" * 80)
    print(f"\nOutput files in: {args.output_dir}")
    print(f"  - train.lmdb")
    print(f"  - val.lmdb")
    print(f"  - train_metadata.pkl")
    print(f"  - val_metadata.pkl")


if __name__ == "__main__":
    main()
