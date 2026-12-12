import json
import os
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ROOT = PROJECT_ROOT / "Dataset"
OUT = PROJECT_ROOT / "outputs"

OUT.mkdir(exist_ok=True)
SEED, IMG, BS, EPOCHS, LR, VAL_FRAC = 42, 224, 32, 10, 3e-4, 0.20
PARENTS = ["Bird", "Cat", "Dog"]

PARENT_DIRS = {
    "Bird": "Birds",
    "Cat": "Cats",
    "Dog": "Dogs",
}
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Use 0 workers on Windows to prevent multiprocessing hangs/BrokenPipeError
NUM_WORKERS = 0 if os.name == "nt" else 2

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def stem_map(folder: Path):
    return {p.stem: p for p in folder.rglob("*") if p.is_file()} if folder.exists() else {}


def build_index():
    rows, bad = [], []

    for parent in PARENTS:
        folder = ROOT / PARENT_DIRS[parent]

        masks = stem_map(folder / "masks")
        boxes = stem_map(folder / "bboxes")
        image_folder = folder / "images"

        print(f"\nChecking: {image_folder}")
        print(f"Exists: {image_folder.exists()}")

        for p in sorted(image_folder.rglob("*")):
            if p.suffix.lower() not in EXTS:
                continue

            try:
                with Image.open(p) as im:
                    im.verify()
            except Exception:
                bad.append(str(p))
                continue

            # Store cross-platform relative POSIX paths for portability across Windows/Linux
            rows.append(dict(
                path=p.relative_to(PROJECT_ROOT).as_posix(),
                parent=parent,
                subclass=p.parent.name,
                mask=masks[p.stem].relative_to(PROJECT_ROOT).as_posix() if p.stem in masks else "",
                bbox=boxes[p.stem].relative_to(PROJECT_ROOT).as_posix() if p.stem in boxes else "",
            ))

    df = pd.DataFrame(
        rows,
        columns=["path", "parent", "subclass", "mask", "bbox"]
    )

    print(f"\nIndexed {len(df)} images, skipped {len(bad)} corrupt.")

    if not df.empty:
        print(df["parent"].value_counts())
    else:
        print("ERROR: No images found. Check dataset paths.")

    return df, bad


def make_split(df):
    key = df.parent + "/" + df.subclass
    strat = key if key.value_counts().min() >= 2 else df.parent
    train_idx, val_idx = train_test_split(
        df.index, test_size=VAL_FRAC, stratify=strat, random_state=SEED
    )
    df["split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.to_csv(OUT / "splits.csv", index=False)  # Share this CSV across team pipelines
    print(df.groupby(["split", "parent"]).size().unstack())
    return df


MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
val_tf = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class ParentDS(Dataset):
    def __init__(self, df, tf):
        self.df, self.tf = df.reset_index(drop=True), tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img_path = PROJECT_ROOT / Path(r.path)
        img = Image.open(img_path).convert("RGB")  # Force 3 channels (handles grayscale/RGBA)
        return self.tf(img), PARENTS.index(r.parent)


def build_model():
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    m.fc = nn.Linear(m.fc.in_features, len(PARENTS))
    return m.to(DEVICE)


def run_epoch(model, loader, loss_fn, opt=None):
    train = opt is not None
    model.train(train)
    tot_loss = correct = n = 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            tot_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return tot_loss / n, correct / n


def train_model(df):
    tr, va = df[df.split == "train"], df[df.split == "val"]
    tl = DataLoader(ParentDS(tr, train_tf), BS, shuffle=True, num_workers=NUM_WORKERS)
    vl = DataLoader(ParentDS(va, val_tf), BS, shuffle=False, num_workers=NUM_WORKERS)

    counts = tr.parent.value_counts().reindex(PARENTS).values
    w = torch.tensor(counts.sum() / (len(PARENTS) * counts), dtype=torch.float32).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=w)

    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    hist, best, t0 = [], 0, time.time()
    for ep in range(1, EPOCHS + 1):
        trl, tra = run_epoch(model, tl, loss_fn, opt)
        vll, vaa = run_epoch(model, vl, loss_fn)
        hist.append((trl, tra, vll, vaa))
        print(
            f"Epoch {ep:02d}/{EPOCHS} | train loss {trl:.4f} acc {tra:.4f} | "
            f"val loss {vll:.4f} acc {vaa:.4f}"
        )
        if vaa > best:
            best = vaa
            torch.save(model.state_dict(), OUT / "best_parent_model.pt")
    train_time = time.time() - t0
    return model, vl, hist, best, train_time


@torch.no_grad()
def evaluate(model, vl, va_df, hist, best, train_time):
    model.load_state_dict(
        torch.load(OUT / "best_parent_model.pt", map_location=DEVICE, weights_only=True)
    )
    model.eval()
    t0 = time.time()
    ys, ps = [], []
    for x, y in vl:
        ps += model(x.to(DEVICE)).argmax(1).cpu().tolist()
        ys += y.tolist()
    test_time = time.time() - t0

    print(classification_report(ys, ps, target_names=PARENTS, digits=4))

    # Plot training and validation loss/accuracy curves
    h = np.array(hist)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(h[:, 0], label="train")
    ax[0].plot(h[:, 2], label="val")
    ax[0].set_title("Loss")
    ax[0].legend()
    ax[1].plot(h[:, 1], label="train")
    ax[1].plot(h[:, 3], label="val")
    ax[1].set_title("Accuracy")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(OUT / "curves.png", dpi=150)
    plt.close()

    # Plot confusion matrix
    cm = confusion_matrix(ys, ps)
    plt.figure(figsize=(4, 4))
    plt.imshow(cm, cmap="Blues")
    plt.xticks(range(3), PARENTS)
    plt.yticks(range(3), PARENTS)
    for i in range(3):
        for j in range(3):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix.png", dpi=150)
    plt.close()

    # Plot 4x4 grid of sample validation predictions
    sample = va_df.sample(min(16, len(va_df)), random_state=SEED).reset_index(drop=True)
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for ax, (_, r) in zip(axes.ravel(), sample.iterrows()):
        img_path = PROJECT_ROOT / Path(r.path)
        img = Image.open(img_path).convert("RGB")
        x = val_tf(img).unsqueeze(0).to(DEVICE)
        pred = PARENTS[model(x).argmax(1).item()]
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(f"T:{r.parent} P:{pred}", color="green" if pred == r.parent else "red", fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT / "val_predictions.png", dpi=150)
    plt.close()

    res = dict(
        train_pct=1 - VAL_FRAC,
        val_pct=VAL_FRAC,
        best_val_acc=best,
        train_time_sec=train_time,
        val_inference_time_sec=test_time,
    )
    (OUT / "results.json").write_text(json.dumps(res, indent=2))
    print(res)


def load_parent_model(path=OUT / "best_parent_model.pt"):
    m = build_model()
    m.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return m.eval()


@torch.no_grad()
def predict_parent(model, image_path):
    img = Image.open(image_path).convert("RGB")
    return PARENTS[model(val_tf(img).unsqueeze(0).to(DEVICE)).argmax(1).item()]


if __name__ == "__main__":
    splits_path = OUT / "splits.csv"
    if splits_path.exists():
        df = pd.read_csv(splits_path)
    else:
        df, bad = build_index()
        df = make_split(df)

    model, vl, hist, best, train_time = train_model(df)
    evaluate(model, vl, df[df.split == "val"], hist, best, train_time)
