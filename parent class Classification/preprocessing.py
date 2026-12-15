
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROOT = PROJECT_ROOT / "Dataset"
OUT = PROJECT_ROOT / "outputs"

SEED, IMG, VAL_FRAC = 42, 224, 0.20

PARENTS = ["Bird", "Cat", "Dog"]
PARENT_DIRS = {"Bird": "Birds", "Cat": "Cats", "Dog": "Dogs"}

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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

            rows.append(dict(
                path=str(p),
                parent=parent,
                subclass=p.parent.name,
                mask=str(masks.get(p.stem, "")),
                bbox=str(boxes.get(p.stem, "")),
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
    # Keep preprocessing usable without scikit-learn. Allocate validation samples
    # per breed when possible, otherwise stratify by the broader parent class.
    df = df.copy()
    key = df.parent + "/" + df.subclass
    strat = key if key.value_counts().min() >= 2 else df.parent
    rng = np.random.RandomState(SEED)
    validation_indices = []
    for _, group in df.groupby(strat, sort=True):
        indices = group.index.to_numpy(copy=True)
        rng.shuffle(indices)
        if len(indices) >= 2:
            count = min(len(indices) - 1, max(1, round(len(indices) * VAL_FRAC)))
            validation_indices.extend(indices[:count])

    # Tiny datasets may have only singleton groups; still reserve one image.
    if not validation_indices and len(df) > 1:
        indices = df.index.to_numpy(copy=True)
        rng.shuffle(indices)
        validation_indices = [indices[0]]

    df["split"] = "train"
    df.loc[validation_indices, "split"] = "val"
    df.to_csv(OUT / "splits.csv", index=False)   # share this CSV with the team!
    print(df.groupby(["split", "parent"]).size().unstack())
    return df


train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

val_tf = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class ParentDS(Dataset):
    def __init__(self, df, tf):
        self.df, self.tf = df.reset_index(drop=True), tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(r.path).convert("RGB")   # force 3 channels (handles gray/RGBA)
        return self.tf(img), PARENTS.index(r.parent)


if __name__ == "__main__":
    set_seed()
    make_split(build_index()[0])
