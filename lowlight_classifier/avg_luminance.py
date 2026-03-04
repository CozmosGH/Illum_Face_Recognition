import cv2
import colour
import numpy as np
import argparse, json
from pathlib import Path

# --- SETTINGS ---
BRIGHT_T = 0.23 # lower -> easier to be bright
DIM_T = 0.05    # lower -> easier to be dim & harder to be very dark
# ----------------


def face_luminance(img_rgb_uint8):
    """ Returns the average luminance of the input RGB image. """
    # debug for dtype
    # print(img_rgb_uint8.dtype)
    # to [0,1]
    rgb = img_rgb_uint8.astype(np.float32) / 255.0
    # sRGB -> linear
    lin = colour.cctf_decoding(rgb, function="sRGB")
    # Equation for luminance from linear RGB (Rec. 709)
    w = np.array([0.2126, 0.7152, 0.0722], np.float32)
    Y = np.tensordot(lin, w, axes=([-1], [0]))
    return float(Y.mean())


def label_from_luminance(y):
    if y >= BRIGHT_T:
        return "bright"
    elif y >= DIM_T:
        return "dim"
    else:
        return "very_dark"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    in_dir = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png"}
    files = sorted([p for p in in_dir.rglob("*") if p.suffix.lower() in exts])

    results = {}
    for p in files:
        bgr = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if bgr is None:
            results[p.name] = "Error reading img"
            continue

        # BGR -> RGB
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        y = face_luminance(rgb)
        results[p.name] = label_from_luminance(y)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
