r"""
Co-Learning Dataset for RGB + Depth Face Recognition

This module provides the CoLearningDataset class that loads synchronized triplets
of RGB, Depth, and Lowlight images for the same identity.

Dataset Structure:
    <data_root>/
    ├── RGB/{subject_id}/{image_id}.jpg
    ├── Depth/{subject_id}/{subject_id}_{image_id}.npy
    └── Lowlight/{condition}/{subject_id}/{subject_id}_{image_id}_sh{angle}.jpg

Author: DepthFace Team
"""

import os
import glob
import numpy as np
from PIL import Image
import torch
from torch.utils import data
from torchvision import transforms as T
import cv2


class CoLearningDataset(data.Dataset):
    """
    Dataset for co-learning with RGB, Depth, and Lowlight triplets.

    Loads synchronized triplets of:
    - RGB image (original UMD faces)
    - Depth map (.npy file)
    - Lowlight image (for illumination classification)

    Only includes samples where all three modalities exist.
    """

    def __init__(self,
                 rgb_root=None,
                 depth_root=None,
                 lowlight_root=None,
                 data_root=None,
                 phase='train',
                 input_shape=(3, 112, 112),
                 depth_clip_max=448.08,
                 depth_mean=258.78,
                 depth_std=116.88,
                 lowlight_angle='sh3',
                 use_all_angles=False,
                 val_split=0.2,
                 seed=42):
        """
        Args:
            rgb_root: Path to RGB folder (contains subject subfolders)
            depth_root: Path to Depth folder (contains subject subfolders)
            lowlight_root: Path to Lowlight folder (contains bright/dark/dim/dimv2/very-dark subfolders)
            data_root: (deprecated) Root directory containing RGB, Depth, and Lowlight folders
            phase: 'train' or 'val'
            input_shape: (C, H, W) for RGB/Lowlight (C=3)
            depth_clip_max: Max depth value for clipping (99th percentile)
            depth_mean: Mean depth value for normalization
            depth_std: Std depth value for normalization
            lowlight_angle: Which angle to use for lowlight images (default: 'sh3' for frontal)
                           Can be a single angle ('sh3') or list (['sh0', 'sh1', 'sh3'])
            use_all_angles: If True, use all available angles (overrides lowlight_angle)
            val_split: Fraction of identities for validation (default: 0.2)
            seed: Random seed for train/val split (default: 42)
        """
        # Support both old (data_root) and new (separate paths) API
        if data_root is not None:
            # Backward compatibility
            self.rgb_root = os.path.join(data_root, 'RGB')
            depth_root_single = os.path.join(data_root, 'Depth')
            self.lowlight_root = os.path.join(data_root, 'Lowlight')
        else:
            # New API with separate paths
            self.rgb_root = rgb_root
            depth_root_single = depth_root
            self.lowlight_root = lowlight_root

        # >>> NEW: support multiple depth roots
        if isinstance(depth_root_single, (list, tuple)):
            # List of depth roots
            self.depth_roots = list(depth_root_single)
        else:
            # Single root → wrap in list
            self.depth_roots = [depth_root_single]
        # For backward-compatibility with old code that uses self.depth_root
        self.depth_root = self.depth_roots[0]
        # <<< NEW

        self.phase = phase
        self.input_shape = input_shape

        # Handle angle specification
        # ---------------------------
        # Modes:
        #   'all'     -> use all sh0–sh9 (enumerate)
        #   'random'  -> pick ONE random sh0–sh6 per image (reproducible via seed)
        #   list      -> use a specific list of angles (e.g., ['sh0','sh3'])
        #   single    -> use a single fixed angle ( ['sh3'] )
        if use_all_angles:
            self.lowlight_angles = 'all'
        elif isinstance(lowlight_angle, list):
            self.lowlight_angles = lowlight_angle
        elif lowlight_angle == 'random':      # <<< NEW
            self.lowlight_angles = 'random'   # <<< NEW
        else:
            self.lowlight_angles = [lowlight_angle]

        # Depth normalization parameters
        self.depth_clip_max = depth_clip_max
        self.depth_mean = depth_mean
        self.depth_std = depth_std

        # Illumination condition mapping
        self.illum_map = {
            'bright': 0,  # Light
            'dim': 1,  # Dim
            'dark': 2,  # Dark
        }

        print(f"\nBuilding CoLearningDataset ({phase})...")
        print(f"  RGB root:      {self.rgb_root}")
        print(f"  Depth root:    {self.depth_root}")
        print(f"  Lowlight root: {self.lowlight_root}")
        print(f"  Lowlight angles: {self.lowlight_angles}")
        print(
            f"  Depth normalization: clip={depth_clip_max:.1f}, mean={depth_mean:.1f}, std={depth_std:.1f}"
        )

        # Build triplet index
        self.triplets = self._build_triplet_index(val_split, seed)

        print(f"  ✓ Found {len(self.triplets)} complete triplets")

        # Create label mapping (subject_id → 0-based index)
        unique_labels = sorted(set([t[3] for t in self.triplets]))
        self.label_map = {
            label: idx
            for idx, label in enumerate(unique_labels)
        }
        print(
            f"  Label mapping: {len(self.label_map)} identities → indices [0, {len(self.label_map)-1}]"
        )

        # Remap triplet labels to 0-based indices
        self.triplets = [
            (rgb, depth, lowlight, self.label_map[label], illum)
            for rgb, depth, lowlight, label, illum in self.triplets
        ]

        # Setup data transforms
        self._setup_transforms()

    def _build_triplet_index(self, val_split, seed):
        """
        Build index of complete RGB+Depth+Lowlight triplets.

        Returns:
            List of tuples: (rgb_path, depth_path, lowlight_path, label, illum_class)
        """
        # Get all subject folders from RGB
        subject_folders = sorted([
            d for d in os.listdir(self.rgb_root)
            if os.path.isdir(os.path.join(self.rgb_root, d))
        ])

        print(f"  Found {len(subject_folders)} subject folders")

        # Split subjects into train/val
        np.random.seed(seed)
        num_subjects = len(subject_folders)
        num_val = int(num_subjects * val_split)

        indices = np.random.permutation(num_subjects)
        if self.phase == 'val':
            selected_subjects = [subject_folders[i] for i in indices[:num_val]]
        else:  # train
            selected_subjects = [subject_folders[i] for i in indices[num_val:]]

        print(f"  Selected {len(selected_subjects)} subjects for {self.phase}")

        # Reproducible RNG for random sh angle selection
        # Use different stream for train/val but still tied to `seed`
        rng = np.random.RandomState(seed + (0 if self.phase == 'train' else 999))

        # Build triplet index
        triplets = []
        missing_depth = 0
        missing_lowlight = 0

        # Debug counters
        condition_counts = {cond: 0 for cond in self.illum_map.keys()}
        debug_first_subject = True

        for subject_id in selected_subjects:
            # Get all RGB images for this subject
            rgb_folder = os.path.join(self.rgb_root, subject_id)
            rgb_files = sorted(glob.glob(os.path.join(rgb_folder, '*.jpg')))

            for rgb_path in rgb_files:
                # Extract image_id from filename
                image_filename = os.path.basename(rgb_path)
                image_id = os.path.splitext(image_filename)[
                    0]  # e.g., "000001"

                # Check if corresponding depth file exists
                depth_filename = f"{subject_id}_{image_id}.npy"
                print("depth filename:", depth_filename)

                # >>> NEW: search across all depth roots
                depth_path = None
                for droot in self.depth_roots:
                    candidate = os.path.join(droot, subject_id, depth_filename)
                    if os.path.exists(candidate):
                        depth_path = candidate
                        break

                if depth_path is None:
                    missing_depth += 1
                    continue
                # <<< NEW

                # Check if corresponding lowlight files exist (try conditions + angles)
                # --------------------------------------------------------------------
                if self.lowlight_angles == 'all':
                    # Enumerate all sh0–sh9
                    angles_to_check = [f'sh{i}' for i in range(10)]

                    for angle in angles_to_check:
                        for condition in self.illum_map.keys():
                            lowlight_filename = f"{subject_id}_{image_id}_{angle}.jpg"
                            lowlight_candidate = os.path.join(
                                self.lowlight_root, condition, subject_id,
                                lowlight_filename)

                            # Debug first subject
                            if debug_first_subject:
                                exists = os.path.exists(lowlight_candidate)
                                print(
                                    f"    {condition:12s} {angle}: {exists} | {lowlight_candidate}"
                                )

                            if os.path.exists(lowlight_candidate):
                                label = int(subject_id)
                                illum_class = self.illum_map[condition]
                                triplets.append(
                                    (rgb_path, depth_path, lowlight_candidate,
                                     label, illum_class))
                                condition_counts[condition] += 1

                elif self.lowlight_angles == 'random':
                    # NEW: pick ONE random sh0–sh6 per (subject_id, image_id),
                    # and use the SAME angle for all illumination conditions.
                    angle_idx = rng.randint(0, 7)    # 0..6
                    angle = f"sh{angle_idx}"

                    for condition in self.illum_map.keys():
                        lowlight_filename = f"{subject_id}_{image_id}_{angle}.jpg"
                        lowlight_candidate = os.path.join(
                            self.lowlight_root, condition, subject_id,
                            lowlight_filename
                        )

                        if debug_first_subject:
                            exists = os.path.exists(lowlight_candidate)
                            print(
                                f"    {condition:12s} {angle}: {exists} | {lowlight_candidate}"
                            )

                        if os.path.exists(lowlight_candidate):
                            label = int(subject_id)
                            illum_class = self.illum_map[condition]
                            triplets.append(
                                (rgb_path, depth_path, lowlight_candidate,
                                label, illum_class)
                            )
                            condition_counts[condition] += 1


                            print(f"[LOWLIGHT random] subj={subject_id} img={image_id} "
                                  f"cond={condition} angle={angle} -> {lowlight_candidate}")

                else:
                    # Existing behavior: use a fixed list of angles (e.g. ['sh3'] or ['sh0','sh3'])
                    angles_to_check = self.lowlight_angles

                    for angle in angles_to_check:
                        for condition in self.illum_map.keys():
                            lowlight_filename = f"{subject_id}_{image_id}_{angle}.jpg"
                            lowlight_candidate = os.path.join(
                                self.lowlight_root, condition, subject_id,
                                lowlight_filename)

                            if debug_first_subject:
                                exists = os.path.exists(lowlight_candidate)
                                print(
                                    f"    {condition:12s} {angle}: {exists} | {lowlight_candidate}"
                                )

                            if os.path.exists(lowlight_candidate):
                                label = int(subject_id)
                                illum_class = self.illum_map[condition]
                                triplets.append(
                                    (rgb_path, depth_path, lowlight_candidate,
                                     label, illum_class))
                                condition_counts[condition] += 1


                if debug_first_subject:
                    debug_first_subject = False
                    print(f"  (Debug output disabled for remaining images)")

        print(
            f"  Missing depth: {missing_depth}, Missing lowlight: {missing_lowlight}"
        )
        print(f"  Debug - Triplets by condition: {condition_counts}")

        return triplets

    def _setup_transforms(self):
        """Setup data augmentation transforms"""
        h, w = self.input_shape[1], self.input_shape[2]

        # RGB/Lowlight normalization (same as existing code)
        self.rgb_normalize = T.Normalize(mean=[0.5, 0.5, 0.5],
                                         std=[0.5, 0.5, 0.5])

        # Base transforms (resize)
        self.base_transform = T.Compose([T.Resize((h, w)), T.ToTensor()])

    def __getitem__(self, index):
        """
        Get a triplet (RGB, Depth, Lowlight) for training/validation.

        Returns:
            rgb_tensor: (3, H, W) RGB image (normal lighting from RGB folder)
            depth_tensor: (1, H, W) Depth map
            lowlight_tensor: (3, H, W) Lowlight image (varied lighting: bright/dim/dark)
            label: Identity label (int)
            illum_class: Illumination class (0=light, 1=dim, 2=dark)
        """
        rgb_path, depth_path, lowlight_path, label, illum_class = self.triplets[
            index]

        # Decide on augmentation (same flip for all three modalities)
        flip = self.phase == 'train' and np.random.random() > 0.5

        # Load RGB image from RGB folder (normal lighting)
        rgb_img = Image.open(rgb_path).convert('RGB')
        if flip:
            rgb_img = rgb_img.transpose(Image.FLIP_LEFT_RIGHT)
        rgb_tensor = self.base_transform(rgb_img)
        rgb_tensor = self.rgb_normalize(rgb_tensor)

        # Load Depth map
        depth_data = np.load(depth_path,
                             allow_pickle=True)  # Shape: (H, W) or (H, W, 1)

        # Ensure 2D
        if depth_data.ndim == 3:
            depth_data = depth_data.squeeze(-1)

        # Resize to target size
        h, w = self.input_shape[1], self.input_shape[2]
        if depth_data.shape != (h, w):
            depth_data = cv2.resize(depth_data, (w, h),
                                    interpolation=cv2.INTER_LINEAR)

        # Horizontal flip (if augmenting)
        if flip:
            depth_data = np.fliplr(depth_data).copy()

        # Normalize depth: clip + z-score
        depth_data = np.clip(depth_data, 0, self.depth_clip_max)
        depth_data = (depth_data - self.depth_mean) / self.depth_std

        # Convert to tensor
        depth_data = np.expand_dims(depth_data,
                                    axis=0)  # Add channel dimension
        depth_tensor = torch.from_numpy(depth_data).float()

        # Load Lowlight image (varied lighting - used for illumination classification)
        lowlight_img = Image.open(lowlight_path).convert('RGB')
        if flip:
            lowlight_img = lowlight_img.transpose(Image.FLIP_LEFT_RIGHT)
        lowlight_tensor = self.base_transform(lowlight_img)
        lowlight_tensor = self.rgb_normalize(lowlight_tensor)

        return rgb_tensor, depth_tensor, lowlight_tensor, label, illum_class

    def __len__(self):
        return len(self.triplets)

    def get_num_classes(self):
        """Get number of unique identity classes"""
        unique_labels = set([t[3] for t in self.triplets])
        return len(unique_labels)

    def get_illumination_distribution(self):
        """Get distribution of illumination classes in the dataset"""
        illum_counts = {0: 0, 1: 0, 2: 0}  # light, dim, dark
        for _, _, _, _, illum_class in self.triplets:
            illum_counts[illum_class] += 1

        total = len(self.triplets)
        print(f"\nIllumination Distribution ({self.phase}):")
        print(
            f"  Light (bright):        {illum_counts[0]:6d} ({illum_counts[0]/total*100:.1f}%)"
        )
        print(
            f"  Dim (dim/dimv2):       {illum_counts[1]:6d} ({illum_counts[1]/total*100:.1f}%)"
        )
        print(
            f"  Dark (dark/very-dark): {illum_counts[2]:6d} ({illum_counts[2]/total*100:.1f}%)"
        )

        return illum_counts


def test_dataset():
    """Test the CoLearningDataset"""
    print("=" * 60)
    print("Testing CoLearningDataset")
    print("=" * 60)

    data_root = r'D:\depth_face_data'

    # Create train dataset
    print("\n1. Creating train dataset...")
    train_dataset = CoLearningDataset(
        data_root=data_root,
        phase='train',
        input_shape=(3, 112, 112),
        val_split=0.2,
        seed=42
    )

    # Create val dataset
    print("\n2. Creating val dataset...")
    val_dataset = CoLearningDataset(
        data_root=data_root,
        phase='val',
        input_shape=(3, 112, 112),
        val_split=0.2,
        seed=42
    )

    # Test data loading
    print("\n3. Testing data loading...")
    rgb, depth, lowlight, label, illum_class = train_dataset[0]
    print(f"  RGB shape: {rgb.shape}")
    print(f"  Depth shape: {depth.shape}")
    print(f"  Lowlight shape: {lowlight.shape}")
    print(f"  Label: {label}")
    print(f"  Illumination class: {illum_class}")

    # Get statistics
    print("\n4. Dataset statistics:")
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Val samples: {len(val_dataset)}")
    print(f"  Num classes: {train_dataset.get_num_classes()}")

    # Illumination distribution
    train_dataset.get_illumination_distribution()
    val_dataset.get_illumination_distribution()

    # Test DataLoader
    print("\n5. Testing DataLoader...")
    from torch.utils.data import DataLoader

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0
    )

    batch = next(iter(train_loader))
    rgb_batch, depth_batch, lowlight_batch, labels, illum_classes = batch

    print(f"  Batch RGB shape: {rgb_batch.shape}")
    print(f"  Batch Depth shape: {depth_batch.shape}")
    print(f"  Batch Lowlight shape: {lowlight_batch.shape}")
    print(f"  Batch labels: {labels}")
    print(f"  Batch illum classes: {illum_classes}")

    print("\n✓ All tests passed!")


if __name__ == '__main__':
    test_dataset()
