import os
import re
import sys
import cv2
import glob
import numpy as np
import tkinter as tk
import mediapipe as mp
from tkinter import filedialog, messagebox

def pick_options_with_tk():
    """
    One dialog that asks for:
      - input_root
      - output_root
      - start_at (subdir number)
    """
    result = {"ok": False, "input": "", "output": "", "start": 0}

    root = tk.Tk()
    root.title("FaceMesh Cutouts")
    root.resizable(False, False)
    pad = {"padx": 8, "pady": 6}

    # Vars
    in_var = tk.StringVar()
    out_var = tk.StringVar()
    start_var = tk.StringVar(value="0")

    # Input
    tk.Label(root, text="Input root:").grid(row=0, column=0, sticky="e", **pad)
    in_entry = tk.Entry(root, width=48, textvariable=in_var)
    in_entry.grid(row=0, column=1, **pad)

    def browse_in():
        p = filedialog.askdirectory(title="Select root input folder of face images")
        if p:
            in_var.set(p)

    tk.Button(root, text="Browse…", command=browse_in).grid(row=0, column=2, **pad)

    # Output
    tk.Label(root, text="Output root:").grid(row=1, column=0, sticky="e", **pad)
    out_entry = tk.Entry(root, width=48, textvariable=out_var)
    out_entry.grid(row=1, column=1, **pad)

    def browse_out():
        p = filedialog.askdirectory(title="Select output folder for face cutouts")
        if p:
            out_var.set(p)

    tk.Button(root, text="Browse…", command=browse_out).grid(row=1, column=2, **pad)

    # Start subdir number
    tk.Label(root, text="Start at subdir #:").grid(row=2, column=0, sticky="e", **pad)
    start_entry = tk.Entry(root, width=12, textvariable=start_var)
    start_entry.grid(row=2, column=1, sticky="w", **pad)

    # Buttons
    def on_ok():
        inp = in_var.get().strip()
        if not inp:
            messagebox.showerror("Error", "Input root is required.")
            return

        outp = out_var.get().strip()
        if not outp:
            messagebox.showerror("Error", "Output root is required.")
            return

        try:
            start_at = int(start_var.get().strip())
            if start_at < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Non negative int")
            return

        result["ok"] = True
        result["input"] = os.path.abspath(inp)
        result["output"] = os.path.abspath(outp)
        result["start"] = start_at
        root.destroy()

    def on_cancel():
        root.destroy()
        sys.exit(1)

    btn_frame = tk.Frame(root)
    btn_frame.grid(row=3, column=0, columnspan=3, pady=(0, 10))
    tk.Button(btn_frame, text="OK", width=12, command=on_ok).pack(side="left", padx=6)
    tk.Button(btn_frame, text="Cancel", width=12, command=on_cancel).pack(side="left", padx=6)

    in_entry.focus_set()
    root.mainloop()

    if not result["ok"]:
        sys.exit(1)

    return result["input"], result["output"], result["start"]


def build_face_hull_mask(h, w, landmarks, shrink=0.03):
    """
    Build a face-shaped mask from mesh landmarks
    """
    pts = np.array(landmarks, dtype=np.float32)
    if pts.size == 0:
        return np.zeros((h, w), dtype=np.uint8)

    hull = cv2.convexHull(pts).reshape(-1, 2)

    if shrink > 0.0:
        cx = hull[:, 0].mean()
        cy = hull[:, 1].mean()
        v = hull - np.array([[cx, cy]], dtype=np.float32)
        hull = np.stack([cx, cy], axis=0) + v * (1.0 - shrink)

    hull_int = hull.astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull_int, 255)
    return mask


def main():
    input_root, output_root, start_at = pick_options_with_tk()
    print(f"Input root : {input_root}")
    print(f"Output root: {output_root}")
    print(f"Start at subdir #: {start_at}")
    exts = (".jpg", ".jpeg", ".png")

    # Recursively collect all files under input_root
    all_paths = glob.glob(os.path.join(input_root, "**", "*"), recursive=True)
    filenames = [
        p
        for p in all_paths
        if os.path.isfile(p) and os.path.splitext(p)[1].lower() in exts
    ]

    if not filenames:
        print("No images found")
        return

    # Keep only files whose FIRST subdir under input_root is a numeric folder >= start_at
    def top_numeric_subdir_value(path):
        rel = os.path.relpath(os.path.dirname(os.path.abspath(path)), input_root)
        if rel in (".", ""):
            return None  # no subdir; ignore by default
        first = rel.split(os.sep, 1)[0]
        if re.fullmatch(r"\d+", first):
            return int(first)
        return None

    filtered = []
    for p in filenames:
        n = top_numeric_subdir_value(p)
        if n is not None and n >= start_at:
            filtered.append(p)

    # Sort for deterministic order
    filtered.sort()

    print(f"Found {len(filtered)} image files")

    mp_face_mesh = mp.solutions.face_mesh

    # FaceMesh in static image mode, 1 face per image
    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5,
    ) as face_mesh:

        for k, filename in enumerate(filtered):
            print(f"[{k+1}/{len(filtered)}] {filename}")

            img = cv2.imread(filename, cv2.IMREAD_COLOR)
            if img is None:
                print(f"Failed to read image: {filename}")
                continue

            h0, w0 = img.shape[:2]

            # Upscale small faces for more robust FaceMesh detection
            det_size = 256
            img_big = cv2.resize(
                img, (det_size, det_size), interpolation=cv2.INTER_LINEAR
            )

            # BGR -> RGB for MediaPipe
            img_rgb = cv2.cvtColor(img_big, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(img_rgb)

            # layout info (mirrored subdirs + prefix)
            rel_from_root = os.path.relpath(
                os.path.dirname(os.path.abspath(filename)), input_root
            )
            if rel_from_root in (".", ""):
                out_dir = output_root
            else:
                out_dir = os.path.join(output_root, rel_from_root)
            os.makedirs(out_dir, exist_ok=True)

            rel_dir = rel_from_root if rel_from_root not in (".", "") else None
            prefix = ""
            if rel_dir:
                first = rel_dir.split(os.sep, 1)[0]
                if first:
                    prefix = f"{first}_"

            base_name = os.path.basename(filename)
            base, ext = os.path.splitext(base_name)
            out_base = prefix + base
            out_img_path = os.path.join(out_dir, out_base + ext)

            if not results.multi_face_landmarks:
                print(f"No face detected in {filename}, no output written")
                continue

            face_landmarks = results.multi_face_landmarks[0]

            # Collect landmark positions in original pixel coords
            landmark_pts = []
            for lm in face_landmarks.landmark:
                x_big = lm.x * det_size
                y_big = lm.y * det_size
                x = x_big * (w0 / det_size)
                y = y_big * (h0 / det_size)
                x = max(0, min(w0 - 1, int(round(x))))
                y = max(0, min(h0 - 1, int(round(y))))
                landmark_pts.append((x, y))

            mask = build_face_hull_mask(h0, w0, landmark_pts, shrink=0.03)

            # Apply mask to original image
            cutout = cv2.bitwise_and(img, img, mask=mask)

            cv2.imwrite(out_img_path, cutout)
            print(f"OK {filename} -> {out_img_path}")

    print("All images processed.")


if __name__ == "__main__":
    main()