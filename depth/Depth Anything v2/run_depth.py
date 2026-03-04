"""
Adjusted run.py script from Depth Anything v2 repo.
    Input: 
        - RGB image (no detection / landmarks, any size)

    Output:
        - Raw depth map float-32 (.npy)
        - Depth map single channel 16-bit (.png)
        - RGB depth img for visualization (.png)
"""

import os
import cv2
import glob
import torch
import argparse
import matplotlib
import numpy as np
from depth_anything_v2.dpt import DepthAnythingV2

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Depth Anything V2')
    parser.add_argument('--img-path', type=str, required=True)
    # Default is 518 for input-size. Higher number -> more detail.
    parser.add_argument('--input-size', type=int, default=1024)
    parser.add_argument('--outdir', type=str, default='./vis_depth')
    parser.add_argument('--encoder', type=str, default='vitl',
                        choices=['vits', 'vitb', 'vitl', 'vitg'])
    # Mirror input subfolders under --outdir
    parser.add_argument('--mirror-subdirs', action='store_true')
    # Inclusive range of first-level folder names (e.g., 0001..0120)
    parser.add_argument('--start', type=int, default=None)
    parser.add_argument('--stop', type=int, default=None)

    args = parser.parse_args()
    DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    model_configs = {'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}}

    # Load model
    depth_anything = DepthAnythingV2(**model_configs[args.encoder])
    depth_anything.load_state_dict(torch.load(f'checkpoints/depth_anything_v2_{args.encoder}.pth', map_location='cpu'))
    depth_anything = depth_anything.to(DEVICE).eval()

    # Collect files
    if os.path.isfile(args.img_path):
        if args.img_path.endswith('txt'):
            with open(args.img_path, 'r') as f:
                filenames = [ln.strip() for ln in f if ln.strip()]
        else:
            filenames = [args.img_path]
    else:
        # only files, recursively
        filenames = [p for p in glob.glob(os.path.join(args.img_path, '**', '*'), recursive=True) if os.path.isfile(p)]

        # Optional: filter by first-level numeric folder name in [start, stop]
        if args.start is not None or args.stop is not None:
            low = float('-inf') if args.start is None else args.start
            high = float('inf') if args.stop is None else args.stop
            root = os.path.abspath(args.img_path)

            def keep(path):
                rel_dir = os.path.relpath(os.path.dirname(os.path.abspath(path)), root)
                if rel_dir in ('.', ''):
                    return False  # skip files directly under root when filtering
                first = rel_dir.split(os.sep, 1)[0]
                return first.isdigit() and low <= int(first) <= high

            filenames = [p for p in filenames if keep(p)]

    os.makedirs(args.outdir, exist_ok=True)

    # Colormap (original style)
    #cmap = matplotlib.colormaps.get_cmap('Spectral_r')

    for k, filename in enumerate(filenames):
        print(f'Progress {k+1}/{len(filenames)}: {filename}')

        raw_image = cv2.imread(filename)
        if raw_image is None:
            continue
        H0, W0 = raw_image.shape[:2]
        print(f'Original image size: {W0} x {H0}')

        # --- Raw depth from model (HxW float32) ---
        depth = depth_anything.infer_image(raw_image, args.input_size)  # Save this to use for rgb depth img
        # Save to 32-bit 
        depth_npy = depth.astype(np.float32)
        # Continue with rgb depth img code 
        #depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
        #depth = depth.astype(np.uint8)

        # Decide output directory (mirror subfolders if requested)
        out_dir = args.outdir
        rel_from_root = None
        if os.path.isdir(args.img_path):
            rel_from_root = os.path.relpath(os.path.dirname(os.path.abspath(filename)), os.path.abspath(args.img_path))

        if args.mirror_subdirs and os.path.isdir(args.img_path):
            rel = rel_from_root
            out_dir = os.path.join(args.outdir, rel) if rel not in ('.', '') else args.outdir
            os.makedirs(out_dir, exist_ok=True)

        # Prefix output name with first-level subfolder (e.g., 0001_)
        prefix = ''
        if rel_from_root not in (None, '.', '',):
            first = rel_from_root.split(os.sep, 1)[0]
            if first:
                prefix = f'{first}_'

        # Save outputs using prefixed base name
        base = os.path.splitext(os.path.basename(filename))[0]
        base_out = prefix + base

        np.save(os.path.join(out_dir, base_out + '.npy'), depth_npy)

        Hd, Wd = depth_npy.shape
        print(f'Depth map size: {Wd} x {Hd}')

        depth16 = cv2.normalize(depth_npy, None, 0, 65535, cv2.NORM_MINMAX, dtype=cv2.CV_16U)
        cv2.imwrite(os.path.join(out_dir, base_out + '_depth16.png'), depth16)

        Hdm, Wdm = depth16.shape
        print(f'16-bit depth map size: {Wdm} x {Hdm}')

        #rgb_output = (cmap(depth)[:, :, :3] * 255)[:, :, ::-1].astype(np.uint8)
        #cv2.imwrite(os.path.join(out_dir, base_out + '.png'), rgb_output)

# https://blog.roboflow.com/depth-anything/
