import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

_path = Path(__file__).resolve().parent.parent / "parent class Classification" / "preprocessing.py"
_spec = importlib.util.spec_from_file_location("parent_preprocessing", _path)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Could not load shared preprocessing module at {_path}")
mp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mp)

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "outputs" / "Cat & Dog Recognition"


def setup_paths(data=None, out=None):
    if data:
        mp.ROOT = Path(data).expanduser().resolve()
    out = Path(out).expanduser() if out else DEFAULT_OUT
    if not out.is_absolute():
        out = Path(__file__).resolve().parent.parent / out
    mp.OUT = out.resolve()
    out = mp.OUT
    out.mkdir(parents=True, exist_ok=True)
    return out


# Which images to use
def load_catdog_splits(csv_path=None):
    csv_path = Path(csv_path or mp.OUT / "splits.csv")
    if csv_path.exists():
        df = pd.read_csv(csv_path, keep_default_na=False)
    else:
        mp.OUT.mkdir(parents=True, exist_ok=True)
        df = mp.make_split(mp.build_index()[0]) # Shared functions create the split

    rows = []
    for r in df[df.parent.isin(["Cat", "Dog"])].itertuples():
        parts = list(Path(r.path).relative_to(mp.ROOT).parts)
        parts[1] = "masks"
        found = list((mp.ROOT / Path(*parts[:-1])).glob(Path(parts[-1]).stem + ".*"))
        if not found:
            continue # image without a mask is skipped
        species = r.parent.lower()
        rows.append(dict(image=r.path, mask=str(found[0]), species=species,
                         label=f"{species}/{r.subclass}", split=r.split))
    if not rows:
        raise RuntimeError("No cat/dog images with masks found. Check ROOT and splits.csv")
    return [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "val"]


# Segmented image: keep the animal, make the background black
def foreground(mask):
    m = np.array(mask.convert("RGB")).max(axis=2)
    return m > (30 if m.max() > 30 else 0)


def apply_mask(image, fg):
    fg = np.asarray(fg, dtype=bool)
    if fg.shape != (image.height, image.width): # predicted mask has another size
        fg = np.array(Image.fromarray(fg.astype(np.uint8) * 255).resize(image.size)) > 127
    if not fg.any(): # empty mask: keep the original image
        return image
    return Image.fromarray(np.array(image) * fg[..., None])


def load_image(record, mode, mask_dir=None):
    image = Image.open(record["image"]).convert("RGB")
    if mode == "original":
        return image
    if mask_dir:
        rel = Path(record["mask"]).relative_to(mp.ROOT)
        return apply_mask(image, np.array(Image.open((Path(mask_dir) / rel).with_suffix(".png"))) != 0)
    return apply_mask(image, foreground(Image.open(record["mask"])))


# Transforms and Dataset
def pad_to_square(img):
    side = max(img.size)
    canvas = Image.new("RGB", (side, side))
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas


def build_transform(train, size=None):
    size = size or mp.IMG
    if train:   # random changes so the model sees slightly different images each epoch
        change = [T.RandomResizedCrop(size, scale=(0.6, 1.0)), T.RandomHorizontalFlip(),
                  T.RandomRotation(15), T.ColorJitter(0.2, 0.2, 0.2)]
    else:
        change = [T.Resize((size, size))]
    return T.Compose([T.Lambda(pad_to_square), *change, T.ToTensor(), T.Normalize(mp.MEAN, mp.STD)])


class PetDataset(Dataset):
    def __init__(self, records, classes, mode, train, size=None, mask_dir=None):
        self.records, self.mode, self.mask_dir = records, mode, mask_dir
        self.index = {c: i for i, c in enumerate(classes)}   # breed name -> number
        self.transform = build_transform(train, size)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        image = load_image(r, self.mode, self.mask_dir)
        return self.transform(image), self.index[r["label"]]


# Quick check
if __name__ == "__main__":
    setup_paths()
    train, val = load_catdog_splits()
    print(f"{len(train)} train + {len(val)} val images, {len({r['label'] for r in train + val})} breeds")
    for r in train[:3]:
        m = Image.open(r["mask"])
        print(Path(r["mask"]).name, ", mask values:", np.unique(np.array(m))[:6],
              ", animal covers", f"{foreground(m).mean():.0%}", "of the image")
