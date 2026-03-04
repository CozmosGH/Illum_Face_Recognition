"""
Predict illumination condition (dark/dim/bright/very_dark) for a single image.
Provides functions to build/load the model and make predictions.

Pipeline:
1. Load ResNet-18 classifier + trained weights
2. Read 112x112 face image
3. Detect face landmarks (MediaPipe FaceMesh)
4. Build face-shaped (oval) mask from landmarks and apply to image
5. Normalize masked image and run model to get dark/dim/bright prediction
6. If model says "dark", compute face luminance and optionally re-label as "very_dark"
"""

import sys
import cv2
import torch
import colour
import numpy as np
from PIL import Image
import torch.nn as nn
import mediapipe as mp
from torchvision import transforms, models

# Threshold for "very dark" (on [0,1] luminance scale)
# Smaller value -> harder to be very dark
VERY_DARK_LUM_THRESH = 0.045


def build_resnet18_classifier(num_classes=3):
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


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


def face_luminance(img_rgb_uint8):
    """Returns the average luminance of the input RGB image."""
    # to [0,1]
    rgb = img_rgb_uint8.astype(np.float32) / 255.0
    # sRGB -> linear
    lin = colour.cctf_decoding(rgb, function="sRGB")
    # Equation for luminance from linear RGB (Rec. 709)
    w = np.array([0.2126, 0.7152, 0.0722], np.float32)
    Y = np.tensordot(lin, w, axes=([-1], [0]))
    return float(Y.mean())


def predict_single(image_path, model_path, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model and weights (0=dark, 1=dim, 2=bright)
    num_classes = 3
    model = build_resnet18_classifier(num_classes=num_classes)

    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # Read image
    img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    h, w = img_bgr.shape[:2]

    # MediaPipe FaceMesh to get landmarks
    mp_face_mesh = mp.solutions.face_mesh
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5,
    ) as face_mesh:
        results = face_mesh.process(img_rgb)

    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]
        landmark_pts = []
        for lm in face_landmarks.landmark:
            x = lm.x * w
            y = lm.y * h
            x = max(0, min(w - 1, int(round(x))))
            y = max(0, min(h - 1, int(round(y))))
            landmark_pts.append((x, y))

        mask = build_face_hull_mask(h, w, landmark_pts, shrink=0.03)
    else:
        # Fallback: no face detected -> use full image
        print("No face detected, using full image")
        mask = np.full((h, w), 255, dtype=np.uint8)

    # Apply oval mask
    cutout_bgr = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)

    # Prepare tensor for model
    cutout_rgb = cv2.cvtColor(cutout_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(cutout_rgb)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    tensor = transform(img_pil).unsqueeze(0).to(device)

    # Forward pass (dark/dim/bright)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred = int(probs.argmax())  # 0,1,2

    # If model says "dark", refine with average face luminance
    if pred == 0:
        # Compute luminance on the face region only (exclude black background)
        ys, xs = np.where(mask > 0)
        if ys.size > 0 and xs.size > 0:
            y_min, y_max = ys.min(), ys.max()
            x_min, x_max = xs.min(), xs.max()
            face_region_rgb = cutout_rgb[y_min : y_max + 1, x_min : x_max + 1]
        else:
            # Fallback: use entire cutout if mask is weird
            face_region_rgb = cutout_rgb

        luminance = face_luminance(face_region_rgb)
        print(f"Face luminance: {luminance:.4f}")

        # If luminance is very low, label as "very_dark"
        if luminance < VERY_DARK_LUM_THRESH:
            pred = 3  # 3 = very_dark

    return pred, probs


def main():
    model_path = sys.argv[1]
    image_path = sys.argv[2]
    pred, probs = predict_single(image_path, model_path)

    label_names = {
        0: "dark",
        1: "dim",
        2: "bright",
        3: "very_dark",
    }

    print(f"Predicted class: {label_names.get(pred, f'class_{pred}')}")


if __name__ == "__main__":
    main()
