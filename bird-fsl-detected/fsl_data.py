"""Data loading for the bird few-shot model (Part D), driven by the shared splits.csv."""
import random
from pathlib import Path, PureWindowsPath

import pandas as pd
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

SEED = 42
IMG = 224
HOLDOUT_FRAC = 0.10  # subclasses never trained on, to mimic the unseen-bird test
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def load_birds(splits_csv, dataset_root):
    """Bird rows of splits.csv, with its Windows paths remapped onto dataset_root."""
    df = pd.read_csv(splits_csv)
    df = df[df.parent == "Bird"].reset_index(drop=True)

    def local(p):
        parts = PureWindowsPath(p).parts
        start = len(parts) - 1 - parts[::-1].index("Birds")  # keep Birds/images/<subclass>/<file>
        return str(Path(dataset_root, *parts[start:]))

    df["path"] = df["path"].map(local)
    missing = [p for p in df.path if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images not found, first: {missing[0]}")
    return df


def cache_inputs(df, preprocess, out_dir):
    """
    Run preprocess(image_path) -> PIL.Image once per row and save the result.
    Experiment A passes the detector crop, experiment B the segmented image.
    Delete out_dir after retraining the detector or segmenter, or old files are reused.
    """
    df = df.copy()
    inputs = []
    for r in df.itertuples():
        dst = Path(out_dir) / r.split / r.subclass / (Path(r.path).stem + ".png")
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            preprocess(r.path).save(dst)
        inputs.append(str(dst))
    df["input"] = inputs
    return df


def split_for_fsl(df):
    """Return (train, val of seen subclasses, all images of held-out subclasses)."""
    classes = sorted(df.subclass.unique())
    n = max(2, round(len(classes) * HOLDOUT_FRAC))
    held = set(random.Random(SEED).sample(classes, n))
    seen = df[~df.subclass.isin(held)]
    return (seen[seen.split == "train"].reset_index(drop=True),
            seen[seen.split == "val"].reset_index(drop=True),
            df[df.subclass.isin(held)].reset_index(drop=True))


def square_pad(img):
    """Pad with black to a square, so resizing does not distort the bird's shape."""
    side = max(img.size)
    return ImageOps.pad(img, (side, side), color=(0, 0, 0))


train_tf = transforms.Compose([
    transforms.Lambda(square_pad),
    transforms.RandomResizedCrop(IMG, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

# Use this for validation, references, anchors and test images
eval_tf = transforms.Compose([
    transforms.Lambda(square_pad),
    transforms.Resize((IMG, IMG)),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class TripletDS(Dataset):
    """(anchor, positive, negative), sampled anew each time an item is read."""

    def __init__(self, df, tf=train_tf):
        self.paths, self.labels, self.tf = list(df.input), list(df.subclass), tf
        self.by_class = {}
        for i, c in enumerate(self.labels):
            self.by_class.setdefault(c, []).append(i)
        self.classes = list(self.by_class)
        self.anchors = [i for i, c in enumerate(self.labels) if len(self.by_class[c]) > 1]

    def __len__(self):
        return len(self.anchors)

    def _load(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))

    def __getitem__(self, k):
        a = self.anchors[k]
        c = self.labels[a]
        p = random.choice([i for i in self.by_class[c] if i != a])
        neg_class = random.choice([x for x in self.classes if x != c])
        n = random.choice(self.by_class[neg_class])
        return self._load(a), self._load(p), self._load(n)


class LabeledDS(Dataset):
    """(image, class index). Used with PKBatchSampler for hard-negative mining."""

    def __init__(self, df, class_to_idx, tf=train_tf):
        self.paths, self.tf = list(df.input), tf
        self.y = [class_to_idx[c] for c in df.subclass]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.y[i]


class PKBatchSampler:
    """Each batch holds P subclasses x K images, so every image has many same- and other-class
    partners in its batch and the loss can pick the hardest ones."""

    def __init__(self, labels, p=16, k=4, batches=None):
        self.by_class = {}
        for i, c in enumerate(labels):
            self.by_class.setdefault(c, []).append(i)
        self.classes = [c for c, idx in self.by_class.items() if len(idx) >= 2]
        self.p, self.k = min(p, len(self.classes)), k
        self.batches = batches or max(1, len(labels) // (self.p * k))

    def __len__(self):
        return self.batches

    def __iter__(self):
        for _ in range(self.batches):
            batch = []
            for c in random.sample(self.classes, self.p):
                idx = self.by_class[c]
                batch += random.sample(idx, self.k) if len(idx) >= self.k else random.choices(idx, k=self.k)
            yield batch
