import os
import sys
import cv2
import unittest
import numpy as np
import tkinter as tk
from tqdm import tqdm
from tkinter import filedialog, messagebox


def pad_to_square_and_resize(img_bgr, target_size=112):
    """
    img_bgr: H x W x 3 
    1) If not square, pad the shorter side with black bars equally
       on both sides (top/bottom or left/right) to make it square.
    2) Resize to target_size x target_size.

    Returns: resized BGR image
    """
    h, w = img_bgr.shape[:2]

    # If already target_size x target_size, just return as-is
    if h == target_size and w == target_size:
        return img_bgr

    # First, make it square by padding the smaller dimension
    if h == w:
        square = img_bgr
    elif h > w:
        pad = h - w
        pad_left = pad // 2
        pad_right = pad - pad_left
        square = cv2.copyMakeBorder(
            img_bgr, 0, 0, pad_left, pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=[0, 0, 0]
        )
    else:  # w > h
        pad = w - h
        pad_top = pad // 2
        pad_bottom = pad - pad_top
        square = cv2.copyMakeBorder(
            img_bgr, pad_top, pad_bottom, 0, 0,
            borderType=cv2.BORDER_CONSTANT,
            value=[0, 0, 0]
        )

    # resize to target_size x target_size
    resized = cv2.resize(square, (target_size, target_size), interpolation=cv2.INTER_AREA)
    return resized


def pick_paths_with_tk():
    """
    Single small Tk window:
      - Input directory (images)
      - Output directory
    """
    result = {"ok": False, "input": "", "output": ""}

    root = tk.Tk()
    root.title("Pad + Resize to 112x112")
    root.resizable(False, False)
    pad = {"padx": 8, "pady": 4}

    in_var = tk.StringVar()
    out_var = tk.StringVar()

    # Input
    tk.Label(root, text="Input dir:").grid(row=0, column=0, sticky="e", **pad)
    tk.Entry(root, width=40, textvariable=in_var).grid(row=0, column=1, **pad)

    def browse_in():
        p = filedialog.askdirectory(title="Select input directory (images)")
        if p:
            in_var.set(p)

    tk.Button(root, text="Browse", command=browse_in).grid(row=0, column=2, **pad)

    # Output
    tk.Label(root, text="Output dir:").grid(row=1, column=0, sticky="e", **pad)
    tk.Entry(root, width=40, textvariable=out_var).grid(row=1, column=1, **pad)

    def browse_out():
        p = filedialog.askdirectory(title="Select output directory")
        if p:
            out_var.set(p)

    tk.Button(root, text="Browse", command=browse_out).grid(row=1, column=2, **pad)

    def on_ok():
        inp = in_var.get().strip()
        out = out_var.get().strip()

        if not inp:
            messagebox.showerror("Error", "Please select an input directory.")
            return
        if not out:
            messagebox.showerror("Error", "Please select an output directory.")
            return

        result["ok"] = True
        result["input"] = os.path.abspath(inp)
        result["output"] = os.path.abspath(out)
        root.destroy()

    def on_cancel():
        root.destroy()
        sys.exit(1)

    btn_frame = tk.Frame(root)
    btn_frame.grid(row=2, column=0, columnspan=3, pady=(6, 10))
    tk.Button(btn_frame, text="OK", width=10, command=on_ok).pack(side="left", padx=6)
    tk.Button(btn_frame, text="Cancel", width=10, command=on_cancel).pack(side="left", padx=6)

    root.mainloop()

    if not result["ok"]:
        sys.exit(1)

    return result["input"], result["output"]


def process_images(input_dir, output_dir, target_size=112):
    """
    Process all images directly inside input_dir
    Keeps the same filenames
    """
    os.makedirs(output_dir, exist_ok=True)

    exts = (".jpg", ".jpeg", ".png")

    files = [
        f for f in os.listdir(input_dir)
        if os.path.splitext(f)[1].lower() in exts and
           os.path.isfile(os.path.join(input_dir, f))
    ]

    if not files:
        print("No images found")
        return

    files.sort()
    print(f"Found {len(files)} images")

    for fname in tqdm(files, desc="Processing", ncols=80):
        in_path = os.path.join(input_dir, fname)
        img = cv2.imread(in_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"Failed to read image: {in_path}")
            continue

        resized = pad_to_square_and_resize(img, target_size=target_size)

        # same filename
        out_path = os.path.join(output_dir, fname)
        cv2.imwrite(out_path, resized)

    print("✓ All images processed.")


# --- unit tests ---
class TestPadToSquareAndResize(unittest.TestCase):
    def test_already_target(self):
        img = np.full((112, 112, 3), 123, dtype=np.uint8)
        out = pad_to_square_and_resize(img, target_size=112)
        self.assertEqual(out.shape, (112, 112, 3))
        self.assertTrue(np.array_equal(out, img))

    def test_taller_than_wide(self):
        h, w = 10, 4
        img = np.ones((h, w, 3), dtype=np.uint8) * 255
        out = pad_to_square_and_resize(img, target_size=10)
        self.assertEqual(out.shape, (10, 10, 3))

        pad = h - w
        pad_left = pad // 2
        pad_right = pad - pad_left

        center = out[:, pad_left:pad_left + w, :]
        left_border = out[:, :pad_left, :]
        right_border = out[:, pad_left + w:, :]

        self.assertTrue(np.all(center == 255))
        self.assertTrue(np.all(left_border == 0))
        self.assertTrue(np.all(right_border == 0))

    def test_wider_than_tall(self):
        h, w = 4, 10
        img = np.ones((h, w, 3), dtype=np.uint8) * 255
        out = pad_to_square_and_resize(img, target_size=10)
        self.assertEqual(out.shape, (10, 10, 3))

        pad = w - h
        pad_top = pad // 2
        pad_bottom = pad - pad_top

        center = out[pad_top:pad_top + h, :, :]
        top_border = out[:pad_top, :, :]
        bottom_border = out[pad_top + h:, :, :]

        self.assertTrue(np.all(center == 255))
        self.assertTrue(np.all(top_border == 0))
        self.assertTrue(np.all(bottom_border == 0))

    def test_resize_to_112(self):
        h, w = 200, 100
        img = np.ones((h, w, 3), dtype=np.uint8) * 255
        out = pad_to_square_and_resize(img, target_size=112)
        self.assertEqual(out.shape, (112, 112, 3))


# --- main ---
def main():
    input_dir, output_dir = pick_paths_with_tk()
    print(f"Input dir : {input_dir}")
    print(f"Output dir: {output_dir}")
    process_images(input_dir, output_dir, target_size=112)

if __name__ == "__main__":
    main()
