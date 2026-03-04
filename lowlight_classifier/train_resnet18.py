import os
import sys
import cv2
import random
import tkinter as tk
from tqdm import tqdm
from PIL import Image
from tkinter import filedialog, messagebox

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader, Subset


# --- Config ---
# Max images to sample from each subdirectory of bright/dim/dark dirs
MAX_PER_SUBDIR = 10
# Random seed for reproducibility
RANDOM_SEED = 42


# --- Dataset ---
class IlluminationDataset(Dataset):
    """
    Reads:
      - root_dir: root folder for images
      - label_file: txt file with lines "path label_int"

    Assumes ALL images are already 112x112.
    Applies:
      - transforms (ToTensor + Normalize)
    """

    def __init__(self, root_dir, label_file, transform=None):
        self.root_dir = root_dir or ""
        self.transform = transform
        self.samples = []  # list of (full_path, label_int)

        with open(label_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                path_str, label_str = parts[0], parts[1]
                try:
                    label = int(label_str)
                except ValueError:
                    continue

                if os.path.isabs(path_str):
                    full_path = path_str
                else:
                    full_path = os.path.join(self.root_dir, path_str)

                if not os.path.isfile(full_path):
                    print(f"File not found for label entry: {full_path}")
                    continue

                self.samples.append((full_path, label))

        if not self.samples:
            raise RuntimeError("No valid samples found")

        print(f"Loaded {len(self.samples)} labeled samples.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image: {img_path}")

        # Optional sanity-check on size (no resize is done)
        h, w = img_bgr.shape[:2]
        if (h, w) != (112, 112):
            print(f"Unexpected image size {h}x{w}")

        # BGR -> RGB
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)

        if self.transform:
            img_tensor = self.transform(img_pil)
        else:
            img_tensor = transforms.ToTensor()(img_pil)

        return img_tensor, label


# --- Model ---
def build_resnet18_classifier(num_classes=3, pretrained=True):
    """
    ResNet-18 backbone with final FC adapted for 3-class illumination classification.
    - Uses torchvision.models.resnet18
    - Pretrained on ImageNet
    """
    if pretrained:
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    else:
        model = models.resnet18(weights=None)

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


# --- Tkinter ---
def pick_dataset_with_tk():
    """
    Single Tk window to choose:
      - bright_dir (label 2)
      - dim_dir    (label 1)
      - dark_dir   (label 0)
      - multi_dir  (images with mixed brightness labels)
      - multi_label_file (.txt with 'filename label')
      - output_root
    """
    result = {
        "ok": False,
        "bright_dir": "",
        "dim_dir": "",
        "dark_dir": "",
        "multi_dir": "",
        "multi_label": "",
        "output_root": "",
    }

    root = tk.Tk()
    root.title("Illumination Dataset Setup")
    root.resizable(False, False)
    pad = {"padx": 8, "pady": 4}

    bright_var = tk.StringVar()
    dim_var = tk.StringVar()
    dark_var = tk.StringVar()
    multi_dir_var = tk.StringVar()
    multi_label_var = tk.StringVar()
    out_var = tk.StringVar()

    def add_path_row(row, label_text, var, select_dir=True, filetypes=None):
        tk.Label(root, text=label_text).grid(row=row, column=0, sticky="e", **pad)
        tk.Entry(root, width=50, textvariable=var).grid(row=row, column=1, **pad)

        def browse():
            if select_dir:
                p = filedialog.askdirectory(title=f"Select {label_text}")
            else:
                p = filedialog.askopenfilename(
                    title=f"Select {label_text}",
                    filetypes=(
                        filetypes if filetypes is not None else [("All files", "*.*")]
                    ),
                )
            if p:
                var.set(p)

        tk.Button(root, text="Browse…", command=browse).grid(row=row, column=2, **pad)

    row = 0
    add_path_row(row, "Bright dir (label=2):", bright_var, select_dir=True)
    row += 1
    add_path_row(row, "Dim dir (label=1):", dim_var, select_dir=True)
    row += 1
    add_path_row(row, "Dark dir (label=0):", dark_var, select_dir=True)
    row += 1
    add_path_row(row, "Multi-brightness dir:", multi_dir_var, select_dir=True)
    row += 1
    add_path_row(
        row,
        "Multi-brightness labels .txt:",
        multi_label_var,
        select_dir=False,
        filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
    )
    row += 1
    add_path_row(row, "Output root:", out_var, select_dir=True)
    row += 1

    def on_ok():
        bright = bright_var.get().strip()
        dim = dim_var.get().strip()
        dark = dark_var.get().strip()
        multi_dir = multi_dir_var.get().strip()
        multi_label = multi_label_var.get().strip()
        out = out_var.get().strip()

        if not (bright and dim and dark):
            messagebox.showerror(
                "Error", "Please select bright, dim, and dark directories."
            )
            return

        if (multi_dir and not multi_label) or (multi_label and not multi_dir):
            messagebox.showerror(
                "Error",
                "If you use the multi-brightness directory, you must also select its label .txt (and vice versa).",
            )
            return

        if not out:
            default_out = os.path.join(
                os.path.dirname(bright), "illumination_experiment"
            )
            os.makedirs(default_out, exist_ok=True)
            out = default_out
            messagebox.showwarning(
                "Output folder not selected",
                f"No output folder chosen.\nUsing default:\n{out}",
            )

        result["ok"] = True
        result["bright_dir"] = os.path.abspath(bright)
        result["dim_dir"] = os.path.abspath(dim)
        result["dark_dir"] = os.path.abspath(dark)
        result["multi_dir"] = os.path.abspath(multi_dir) if multi_dir else ""
        result["multi_label"] = os.path.abspath(multi_label) if multi_label else ""
        result["output_root"] = os.path.abspath(out)

        root.destroy()

    def on_cancel():
        root.destroy()
        sys.exit(1)

    btn_frame = tk.Frame(root)
    btn_frame.grid(row=row, column=0, columnspan=3, pady=(6, 10))
    tk.Button(btn_frame, text="OK", width=12, command=on_ok).pack(side="left", padx=6)
    tk.Button(btn_frame, text="Cancel", width=12, command=on_cancel).pack(
        side="left", padx=6
    )

    root.mainloop()

    if not result["ok"]:
        sys.exit(1)

    return (
        result["bright_dir"],
        result["dim_dir"],
        result["dark_dir"],
        result["multi_dir"],
        result["multi_label"],
        result["output_root"],
    )


# --- Manifest building with per-subdir sampling ---
def build_manifest(
    bright_dir,
    dim_dir,
    dark_dir,
    multi_dir,
    multi_label_file,
    output_root,
    exts=(".jpg", ".jpeg", ".png"),
    max_per_subdir=MAX_PER_SUBDIR,
):
    """
    Build a manifest with lines: "<absolute_path> <label>".
    This is the same format as the FIIQA dataset.

    For bright/dim/dark:
      - Recursively walk each directory
      - Group images by subdirectory
      - From each subdirectory, randomly sample up to max_per_subdir images
      - If a subdirectory has fewer than max_per_subdir, use all of them
      - Labels: bright->2, dim->1, dark->0

    For FIIQA multi-brightness:
      - Use ALL images listed in multi_label_file
      - This dataset was downloaded with pre-existing labels in a .txt file
    """
    rng = random.Random(RANDOM_SEED)
    samples = []

    def add_dir_limited(dir_path, label):
        if not dir_path:
            return
        print(
            f"Scanning {dir_path} (label={label}) with max_per_subdir={max_per_subdir}..."
        )

        groups = {}

        for root_dir, _, files in os.walk(dir_path):
            rel_dir = os.path.relpath(root_dir, dir_path)
            for fname in files:
                ext = os.path.splitext(fname)[1].lower()
                if ext not in exts:
                    continue
                full_path = os.path.join(root_dir, fname)
                groups.setdefault(rel_dir, []).append(full_path)

        total_selected = 0
        for rel_dir, paths in groups.items():
            if len(paths) > max_per_subdir:
                chosen = rng.sample(paths, max_per_subdir)
            else:
                chosen = paths
            for p in chosen:
                samples.append((p, label))
            total_selected += len(chosen)

        print(f"Selected {total_selected} images from {dir_path}")

    # Bright/dim/dark with per-subdir cap
    add_dir_limited(bright_dir, 2)
    add_dir_limited(dim_dir, 1)
    add_dir_limited(dark_dir, 0)

    # Multi-brightness using its label file (no subsampling)
    if multi_dir and multi_label_file and os.path.isfile(multi_label_file):
        print(f"Reading multi-brightness labels from {multi_label_file}...")
        with open(multi_label_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()

                name, label_str = parts[0], parts[1]
                label = int(label_str)
                full_path = os.path.join(multi_dir, name)
                samples.append((full_path, label))

        print(f"Multi-brightness samples added. Total samples so far: {len(samples)}")

    # Shuffle full list before splitting
    rng.shuffle(samples)

    os.makedirs(output_root, exist_ok=True)
    manifest_path = os.path.join(output_root, "illum_labels_all.txt")
    with open(manifest_path, "w", encoding="utf-8") as f:
        for path, label in samples:
            f.write(f"{path} {label}\n")

    print(f"Manifest written: {manifest_path} ({len(samples)} samples).")
    return manifest_path, len(samples)


# --- Training loop ---
def train_model(
    manifest_file,
    output_root,
    num_epochs=15,
    batch_size=128,
    splits=(0.7, 0.15, 0.15),
    lr=0.001,
):
    """
    Train illumination classifier using a manifest of absolute paths.
    Splits data into train/val/test.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.Compose(
        [
            transforms.ToTensor(),  # [0,1], keeps 112x112
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet mean
                std=[0.229, 0.224, 0.225],  # ImageNet std
            ),
        ]
    )

    dataset = IlluminationDataset(
        root_dir="", label_file=manifest_file, transform=transform
    )

    # --- Class-balanced split (bright/dim/dark) ---
    # Group indices by label
    label_to_indices = {}
    for idx, (_, label) in enumerate(dataset.samples):
        label_to_indices.setdefault(label, []).append(idx)

    # Use the smallest class size to balance all three
    min_count = min(len(idxs) for idxs in label_to_indices.values())
    print(f"Using {min_count} samples per class for balanced splits.")

    train_indices, val_indices, test_indices = [], [], []

    for label, idxs in label_to_indices.items():
        random.shuffle(idxs)

        # balance: keep only min_count samples for this label
        idxs = idxs[:min_count]

        n_train_c = int(min_count * splits[0])
        n_val_c = int(min_count * splits[1])

        train_indices.extend(idxs[:n_train_c])
        val_indices.extend(idxs[n_train_c : n_train_c + n_val_c])
        test_indices.extend(idxs[n_train_c + n_val_c :])

    # shuffle within each split (DataLoader will shuffle train, but this randomizes class order)
    random.shuffle(train_indices)
    random.shuffle(val_indices)
    random.shuffle(test_indices)

    train_ds = Subset(dataset, train_indices)
    val_ds = Subset(dataset, val_indices)
    test_ds = Subset(dataset, test_indices)

    print(f"Train samples: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
    )

    num_classes = 3
    model = build_resnet18_classifier(num_classes=num_classes, pretrained=True)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0
    os.makedirs(output_root, exist_ok=True)
    best_model_path = os.path.join(output_root, "illum_resnet18_best.pth")

    for epoch in range(1, num_epochs + 1):
        print(f"\n[Epoch {epoch}/{num_epochs}]")

        # ---- Train ----
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for imgs, labels in tqdm(train_loader, desc="Train", ncols=80):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(outputs, 1)
            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)

        train_loss = running_loss / running_total
        train_acc = running_correct / running_total
        print(f"Train loss: {train_loss:.4f}, acc: {train_acc:.4f}")

        # ---- Validation ----
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc="Val ", ncols=80):
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                outputs = model(imgs)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * imgs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total
        print(f"Val loss: {val_loss:.4f}, acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(
                f"New best model saved to: {best_model_path}, val_acc = {best_val_acc:.4f})"
            )

    print(
        f"\n[DONE] Training finished. Best val_acc={best_val_acc:.4f}. Model weights are at: {best_model_path}"
    )

    # ---- Test set evaluation with best model ----
    print("\nEvaluating best model on test set...")
    best_model = build_resnet18_classifier(num_classes=num_classes, pretrained=False)
    best_model.load_state_dict(torch.load(best_model_path, map_location=device))
    best_model.to(device)
    best_model.eval()

    test_correct = 0
    test_total = 0

    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="Test ", ncols=80):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = best_model(imgs)
            _, preds = torch.max(outputs, 1)
            test_correct += (preds == labels).sum().item()
            test_total += labels.size(0)

    test_acc = test_correct / test_total if test_total > 0 else 0.0
    print(f"Test accuracy: {test_acc:.4f}")


# --- main ---
def main():
    (
        bright_dir,
        dim_dir,
        dark_dir,
        multi_dir,
        multi_label_file,
        output_root,
    ) = pick_dataset_with_tk()

    manifest_file, total_samples = build_manifest(
        bright_dir=bright_dir,
        dim_dir=dim_dir,
        dark_dir=dark_dir,
        multi_dir=multi_dir,
        multi_label_file=multi_label_file,
        output_root=output_root,
        max_per_subdir=MAX_PER_SUBDIR,
    )
    print(f"Total samples after subsampling: {total_samples}")

    # Adjustable training params
    NUM_EPOCHS = 15
    BATCH_SIZE = 128
    SPLITS = (0.7, 0.15, 0.15)
    LR = 0.001

    train_model(
        manifest_file=manifest_file,
        output_root=output_root,
        num_epochs=NUM_EPOCHS,
        batch_size=BATCH_SIZE,
        splits=SPLITS,
        lr=LR,
    )


if __name__ == "__main__":
    main()
