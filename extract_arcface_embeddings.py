# Builds aligned face crops (112x112), 512-D ArcFace embeddings, and a manifest.csv.
import sys
import cv2
import csv
import json
import argparse
import numpy as np
from pathlib import Path
import onnxruntime as rt
from insightface.app import FaceAnalysis
from insightface.utils import face_align

#################
# --- Helpers --- 
#################
def pick_dir(title):
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    path = filedialog.askdirectory(title=title)
    root.destroy()
    if not path:
        sys.exit("Cancelled")
    return path

def find_images(root):
    suffixes = {".jpg", ".jpeg", ".png"}
    for pth in Path(root).rglob("*"):
        if pth.suffix.lower() in suffixes:
            yield pth

def best_providers():
    # Prefer CUDA if available; otherwise CPU
    try:
        provs = rt.get_available_providers()
        if "CUDAExecutionProvider" in provs:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    except Exception:
        pass
    print("!!! Using CPU !!!")
    return ["CPUExecutionProvider"]

def init_app(pack, model_root, det_size = (640, 640)):
    # InsightFace app: detect (RetinaFace) + recognize (ArcFace backbone)
    kwargs = {"name": pack, "providers": best_providers()}
    if model_root:
        kwargs["root"] = str(model_root)
    #print(f"ONNX Runtime providers: {kwargs['providers']}")
    app = FaceAnalysis(**kwargs)
    app.prepare(ctx_id=0, det_size=det_size)
    return app

def process_image(img_path, app, crops_dir, embs_dir):
    img = cv2.imread(str(img_path))
    if img is None:
        return None

    # Detect: face + 5 landmarks
    faces = app.get(img)
    # Expect exactly 1 face per image
    if len(faces) != 1:
        print(f"!!! Expected 1 face, found {len(faces)} in {img_path.name}; skipping !!!")
        return None
    face = faces[0]

    # Align: 5-point similarity to 112x112 (ArcFace standard)
    # Safeguard for kps
    kps = getattr(face, "kps", None)
    if kps is None: 
        return None
    
    kps = np.asarray(kps, dtype=np.float32)
    if kps.shape != (5, 2):
        return None
    crop = face_align.norm_crop(img, kps, image_size=112)

    # Embed: 512-D L2-normalized embedding from the recognition head
    # Safeguard for emb
    emb = getattr(face, "normed_embedding", None)
    if emb is None: 
        return None
    
    emb = np.asarray(emb, dtype=np.float32).reshape(-1)
    if emb.shape[0] != 512 or not np.isfinite(emb).all():
        return None

    # Save outputs
    stem = img_path.stem
    crop_path = crops_dir / f"{stem}_112.png"
    emb_path  = embs_dir  / f"{stem}_emb.npy"
    cv2.imwrite(str(crop_path), crop)
    np.save(str(emb_path), emb)

    # Row for manifest
    x1, y1, x2, y2 = [int(v) for v in face.bbox]
    kps_json = json.dumps(kps.tolist())

    return {
        "rgb_image_path": str(img_path),
        "rgb_crop_112":   str(crop_path),
        "embedding_npy":  str(emb_path),
        "det_score":      float(getattr(face, "det_score", 0.0)),
        "bbox_x1": x1, "bbox_y1": y1, "bbox_x2": x2, "bbox_y2": y2,
        "kps_5": kps_json,
    }

def write_manifest(out_dir, rows, append_arg):
    # Manifest: raw -> aligned crop -> embedding (+ metadata)
    manifest = out_dir / "manifest.csv"
    if not rows:
        print("!!! No faces processed !!!")
        return

    fieldnames = ["rgb_image_path","rgb_crop_112","embedding_npy","det_score","bbox_x1","bbox_y1","bbox_x2","bbox_y2","kps_5"]

    mode = "a" if (append_arg and manifest.exists()) else "w"
    if mode == "a":
        existing = set()
        with open(manifest, "r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                existing.add(r.get("rgb_crop_112", ""))
        rows = [r for r in rows if r["rgb_crop_112"] not in existing]

    with open(manifest, mode, newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if mode == "w":
            w.writeheader()
        w.writerows(rows)

    print(f"Wrote manifest: {manifest}  (added {len(rows)} rows {'append' if mode == 'a' else ''})")


##############
# --- Main --- 
##############
ap = argparse.ArgumentParser()
ap.add_argument("--in_dir", default="")    
ap.add_argument("--out_dir", default="") 
# Choose model (default buffalo_l b/c antelopev2 not available from import)  
ap.add_argument("--pack", default="buffalo_l", choices=["buffalo_l", "antelopev2"])
# Set path if you manually download antelopev2
ap.add_argument("--model_root", default="")
# Change detection size as needed (bigger = higher detail)
ap.add_argument("--det_w", type=int, default=640)
ap.add_argument("--det_h", type=int, default=640)
# Append to existing manifest (in case of batch processing or crash recovery)
ap.add_argument("--append", action="store_true")
args = ap.parse_args()

in_dir  = Path(args.in_dir)  if args.in_dir  else Path(pick_dir("Select input folder (raw RGB images):"))
out_dir = Path(args.out_dir) if args.out_dir else Path(pick_dir("Select output folder (will contain crops/embeddings/manifest):"))
crops_dir = out_dir / "crops"
embs_dir  = out_dir / "embeddings"
crops_dir.mkdir(parents=True, exist_ok=True)
embs_dir.mkdir(parents=True, exist_ok=True)

model_root = Path(args.model_root) if args.model_root else None
app = init_app(args.pack, model_root, det_size=(args.det_w, args.det_h))

rows = []
count = 0
for img_path in find_images(in_dir):
    count += 1
    row = process_image(img_path, app, crops_dir, embs_dir)
    if row:
        rows.append(row)

print(f"Found {count} images in: {in_dir}")
if count == 0:
    sys.exit("!!! No images found !!!")

write_manifest(out_dir, rows, append_arg=args.append)
print(f"Crops: {crops_dir}")
print(f"Embeddings: {embs_dir}")


#https://github.com/deepinsight/insightface/tree/master/python-package
#https://onnxruntime.ai/docs/execution-providers/
