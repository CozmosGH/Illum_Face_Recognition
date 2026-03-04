import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import os, time, random
from tqdm import tqdm
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from transformers import ViTForImageClassification, ViTImageProcessor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- SETTINGS ---
DATA_ROOT = r""
MODEL_NAME = "google/vit-base-patch16-224-in21k"
EPOCHS = 3
BATCH_SIZE = 64
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-2
SEED = 123
CLASS_NAMES = ["bright", "dim", "dark", "verydark"]
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


class CombinedImageDataset(Dataset):
    """
    Stores a list of (filepath, label) pairs and an optional transform to
    apply when samples are loaded.
    """

    def __init__(self, file_list, transform=None):
        self.file_list = file_list
        self.transform = transform

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        path, label = self.file_list[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def get_all_files(data_root):
    """Recursively scans subfolders and returns list of (filepath, class index)."""
    valid_exts = (".png", ".jpg", ".jpeg")
    files = []
    for cname in CLASS_NAMES:
        cdir = os.path.join(data_root, cname)
        label = CLASS_NAMES.index(cname)
        for root, _, fnames in os.walk(cdir):
            for f in fnames:
                if f.lower().endswith(valid_exts):
                    files.append((os.path.join(root, f), label))
    return files


def split_train_val_test(files, seed=SEED):
    """Splits the (filepath, label) list into train/val/test."""
    X = files
    y = [lbl for _, lbl in files]

    non_train_ratio = 1.0 - TRAIN_RATIO
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=non_train_ratio, stratify=y, random_state=seed
    )

    val_size = VAL_RATIO / non_train_ratio
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=1.0 - val_size, stratify=y_temp, random_state=seed
    )

    return X_train, X_val, X_test


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    all_files = get_all_files(DATA_ROOT)
    train_files, val_files, test_files = split_train_val_test(all_files, seed=SEED)
    print(
        f"Split: {len(train_files)} train, {len(val_files)} val, {len(test_files)} test"
    )

    processor = ViTImageProcessor.from_pretrained(MODEL_NAME)
    normalize = transforms.Normalize(mean=processor.image_mean, std=processor.image_std)

    # ViT expects 224x224
    # Do random augmentations
    train_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            normalize,
        ]
    )

    eval_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            normalize,
        ]
    )

    # Create datasets and loaders
    train_ds = CombinedImageDataset(train_files, transform=train_tf)
    test_ds = CombinedImageDataset(test_files, transform=eval_tf)
    val_ds = CombinedImageDataset(val_files, transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    id2label = {i: c for i, c in enumerate(CLASS_NAMES)}
    label2id = {c: i for i, c in id2label.items()}

    # Load model
    model = ViTForImageClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(CLASS_NAMES),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=2, factor=0.5
    )

    def train_epoch(loader):
        model.train()
        total_loss, correct, count = 0.0, 0, 0
        for x, y in tqdm(loader, desc="Training", leave=False):
            x, y = x.to(device), y.to(device)
            out = model(pixel_values=x).logits
            loss = criterion(out, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pred = out.argmax(1)
            correct += (pred == y).sum().item()
            count += y.size(0)
        return total_loss / len(loader), correct / float(count)

    def validate_epoch(loader):
        model.eval()
        total_loss, correct, count = 0.0, 0, 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                out = model(pixel_values=x).logits
                loss = criterion(out, y)
                total_loss += loss.item()
                pred = out.argmax(1)
                correct += (pred == y).sum().item()
                count += y.size(0)
        return total_loss / len(loader), correct / float(count)

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_val_loss = float("inf")
    PATIENCE = 2
    no_improve = 0

    for epoch in range(EPOCHS):
        print(f"Epoch {epoch+1}/{EPOCHS}")
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(train_loader)
        va_loss, va_acc = validate_epoch(val_loader)
        train_losses.append(tr_loss)
        train_accs.append(tr_acc)
        val_losses.append(va_loss)
        val_accs.append(va_acc)
        scheduler.step(va_loss)
        print(f"Train: loss {tr_loss:.4f} | acc {tr_acc*100:.2f}%")
        print(
            f"Val  : loss {va_loss:.4f} | acc {va_acc*100:.2f}% | epoch time {time.time()-t0:.1f}s"
        )

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print("Early stopage.")
                break

    # Curves
    epochs_range = range(1, len(train_losses) + 1)
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, train_losses, label="Train Loss")
    plt.plot(epochs_range, val_losses, label="Val Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Loss")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, [a * 100 for a in train_accs], label="Train Acc")
    plt.plot(epochs_range, [a * 100 for a in val_accs], label="Val Acc")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Test
    def test_model(loader):
        model.eval()
        total_loss, correct, count = 0.0, 0, 0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                out = model(pixel_values=x).logits
                loss = criterion(out, y)
                total_loss += loss.item()
                pred = out.argmax(1)
                correct += (pred == y).sum().item()
                count += y.size(0)
                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
        return (
            total_loss / len(loader),
            correct / float(count),
            np.array(all_labels),
            np.array(all_preds),
        )

    test_loss, test_acc, y_true, y_pred = test_model(test_loader)
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc*100:.2f}%")

    torch.save(model.state_dict(), "vit_lightlevels.pth")
    print("Saved: vit_lightlevels.pth")


if __name__ == "__main__":
    main()
