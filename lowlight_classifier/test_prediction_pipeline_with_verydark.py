"""
Tests for prediction_pipeline_with_verydark.py

Goal:
- Create 3 solid 112x112 squares (black/gray/white)
- Ensure MediaPipe FaceMesh does NOT detect a face
"""

import os
import io
import sys
import cv2
import torch
import tempfile
import contextlib
import numpy as np
import mediapipe as mp
from prediction_pipeline_with_verydark import *


def make_solid_square_bgr(value):
    """Create a 112x112 solid BGR image"""
    return np.full((112, 112, 3), value, dtype=np.uint8)


def write_image(tmp_dir, filename, img_bgr):
    """Write BGR image and return the filepath"""
    path = os.path.join(tmp_dir, filename)
    ok = cv2.imwrite(path, img_bgr)
    assert ok, f"Failed to write image: {path}"
    return path


def mediapipe_has_face(face_mesh, img_bgr):
    """Return True if FaceMesh finds landmarks, else False"""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(img_rgb)
    return bool(results.multi_face_landmarks)


def run_one_case(face_mesh, tmp_dir, model_path, name, value):
    print(f"\n CASE: {name}")

    # 1) Create & save the synthetic test image
    img_bgr = make_solid_square_bgr(value)
    img_path = write_image(tmp_dir, f"{name}.png", img_bgr)
    print(f"[OK] wrote: {img_path}")

    # 2) Sanity check MediaPipe directly
    has_face = mediapipe_has_face(face_mesh, img_bgr)
    print(f"[MediaPipe] face_detected={has_face}")
    assert not has_face, f"MediaPipe detected a face on {name} square."

    # 3) Run the real pipeline and assert it also took the NO-face fallback path
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        pred, probs = predict_single(img_path, model_path, device=torch.device("cpu"))
    stdout = buf.getvalue()

    assert "No face detected, using full image" in stdout, (
        "Pipeline did NOT print the expected message.\n" f"Captured stdout:\n{stdout}"
    )

    # 4) Check on outputs
    assert isinstance(pred, int), "pred should be an int"
    assert (
        probs is not None and len(probs) == 3
    ), "probs should be length-3 (dark/dim/bright)"
    assert 0 <= pred <= 3, "pred should be in {0,1,2,3}"

    print(f"[predict_single] pred={pred}, probs={probs}")
    print("[OK] pipeline ran + confirmed no-face")


def main():
    model_path = sys.argv[1]  # model file path from command line
    assert os.path.exists(model_path), f"Model file not found: {model_path}"

    # Setup MediaPipe FaceMesh once for all tests
    mp_face_mesh = mp.solutions.face_mesh
    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5,
    ) as face_mesh:
        with tempfile.TemporaryDirectory() as td:
            run_one_case(face_mesh, td, model_path, "black", 0)
            run_one_case(face_mesh, td, model_path, "gray", 127)
            run_one_case(face_mesh, td, model_path, "white", 255)

    print("\nALL TESTS PASSED ✅")


if __name__ == "__main__":
    main()
