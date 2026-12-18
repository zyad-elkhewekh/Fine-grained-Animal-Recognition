import json
import os
import time
import warnings
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF
import segmentation_models_pytorch as smp
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

SEED = 42
IMG_SIZE = 256
NUM_CLASSES = 4
PARENT_TO_ID = {"Bird": 1, "Cat": 2, "Dog": 3}
PALETTE = np.array([
    [0, 0, 0],        # 0: background
    [220, 20, 60],    # 1: bird
    [30, 144, 255],   # 2: cat
    [50, 205, 50],    # 3: dog
], dtype=np.uint8)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def remap_path(p, dataset_root: Path):
    if not p or pd.isna(p):
        return ""
    parts = PureWindowsPath(str(p)).parts
    for folder in ("Birds", "Cats", "Dogs"):
        if folder in parts:
            idx = len(parts) - 1 - parts[::-1].index(folder)
            return str(dataset_root / Path(*parts[idx:]))
    return str(p)


def load_label_mask(mask_path: str, parent: str, size: tuple[int, int]) -> np.ndarray:
    cls_id = PARENT_TO_ID[parent]
    if not mask_path or pd.isna(mask_path) or not Path(mask_path).is_file():
        return np.zeros(size, dtype=np.int64)
    m = np.array(Image.open(mask_path).convert("L").resize(size, Image.NEAREST))
    out = np.zeros_like(m, dtype=np.int64)
    out[m > 127] = cls_id
    return out


class SegDataset(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool = True):
        self.rows = df[["path", "mask", "parent"]].to_dict("records")
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        img = Image.open(r["path"]).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        mask = load_label_mask(r["mask"], r["parent"], (IMG_SIZE, IMG_SIZE))

        if self.train:
            if torch.rand(1).item() < 0.5:
                img = TF.hflip(img)
                mask = np.ascontiguousarray(mask[:, ::-1])
            if torch.rand(1).item() < 0.3:
                img = TF.adjust_brightness(img, float(torch.empty(1).uniform_(0.8, 1.2)))
                img = TF.adjust_contrast(img, float(torch.empty(1).uniform_(0.8, 1.2)))

        x = TF.normalize(TF.to_tensor(img), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        return x, torch.from_numpy(mask).long()


def colorize_mask(mask_2d: np.ndarray) -> Image.Image:
    return Image.fromarray(PALETTE[np.clip(mask_2d, 0, NUM_CLASSES - 1)])


@torch.no_grad()
def evaluate_and_save_vis(model, loader, out_dir: Path, max_vis: int = 16):
    model.eval()
    tp = np.zeros(NUM_CLASSES, dtype=np.int64)
    fp = np.zeros(NUM_CLASSES, dtype=np.int64)
    fn = np.zeros(NUM_CLASSES, dtype=np.int64)

    vis_dir = out_dir / "val_vis"
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved = 0

    for x, y in loader:
        pred = model(x.to(DEVICE)).argmax(1).cpu().numpy()
        gt = y.numpy()

        for c in range(NUM_CLASSES):
            p_c, g_c = pred == c, gt == c
            tp[c] += int((p_c & g_c).sum())
            fp[c] += int((p_c & ~g_c).sum())
            fn[c] += int((~p_c & g_c).sum())

        for i in range(pred.shape[0]):
            if saved >= max_vis:
                break
            Image.fromarray(pred[i].astype(np.uint8)).save(vis_dir / f"pred_{saved:02d}_id.png")
            colorize_mask(pred[i]).save(vis_dir / f"pred_{saved:02d}_color.png")
            saved += 1

    ious = {c: tp[c] / max(1, tp[c] + fp[c] + fn[c]) for c in range(NUM_CLASSES)}
    return float(np.mean(list(ious.values()))), ious


def load_seg_df(splits_csv: Path, dataset_root: Path) -> pd.DataFrame:
    df = pd.read_csv(splits_csv)
    df = df[df["parent"].isin(PARENT_TO_ID)].copy()
    df["path"] = df["path"].map(lambda p: remap_path(p, dataset_root))
    df["mask"] = df["mask"].map(lambda p: remap_path(p, dataset_root))
    df = df.reset_index(drop=True)
    if df.empty:
        raise RuntimeError("No valid rows after filtering; check splits.csv and PARENT_TO_ID.")
    return df


def train_seg(splits_csv, dataset_root, out_dir, epochs=25, batch_size=16, lr=3e-4, num_workers=0):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)

    df = load_seg_df(Path(splits_csv), Path(dataset_root))
    train_loader = DataLoader(
        SegDataset(df[df["split"] == "train"], train=True),
        batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=(DEVICE == "cuda"),
    )
    val_loader = DataLoader(
        SegDataset(df[df["split"] == "val"], train=False),
        batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=(DEVICE == "cuda"),
    )

    model = smp.Unet(
        encoder_name="resnet34", encoder_weights="imagenet",
        in_channels=3, classes=NUM_CLASSES,
    ).to(DEVICE)

    ce = nn.CrossEntropyLoss()
    dice = smp.losses.DiceLoss(mode="multiclass", from_logits=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_miou = -1.0
    train_sec = eval_sec = 0.0

    for epoch in range(1, epochs + 1):
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        model.train()
        total_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = 0.5 * ce(model(x), y) + 0.5 * dice(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
        sched.step()

        if DEVICE == "cuda":
            torch.cuda.synchronize()
        ep_train = time.perf_counter() - t0
        train_sec += ep_train

        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        miou, ious = evaluate_and_save_vis(model, val_loader, out_dir)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        ep_eval = time.perf_counter() - t1
        eval_sec += ep_eval

        print(
            f"Epoch {epoch:02d}/{epochs} | loss {total_loss/len(train_loader):.4f} | "
            f"mIoU {miou:.4f} | bg {ious[0]:.3f} bird {ious[1]:.3f} cat {ious[2]:.3f} dog {ious[3]:.3f} | "
            f"train {ep_train:.1f}s | eval {ep_eval:.1f}s"
        )
        if miou > best_miou:
            best_miou = miou
            torch.save(model.state_dict(), out_dir / "best_seg_unet.pt")

    timing = {"train_time_sec": round(train_sec, 2), "eval_time_sec": round(eval_sec, 2)}
    (out_dir / "timing.json").write_text(json.dumps(timing, indent=2))
    print(f"Total train time: {train_sec:.2f}s | Total eval time: {eval_sec:.2f}s")
    return timing


@torch.no_grad()
def predict_segmented_image(model, img_path: str | Path):
    model.eval()
    orig = Image.open(img_path).convert("RGB")
    w, h = orig.size
    x = TF.normalize(
        TF.to_tensor(orig.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)),
        [0.485, 0.456, 0.406], [0.229, 0.224, 0.225],
    ).unsqueeze(0).to(DEVICE)

    pred_small = model(x).argmax(1).squeeze(0).cpu().numpy().astype(np.uint8)
    pred_full = np.array(Image.fromarray(pred_small).resize((w, h), Image.NEAREST))
    fg = pred_full > 0
    fg_black_bg = np.where(fg[..., None], np.array(orig), 0)
    return pred_full, colorize_mask(pred_full), Image.fromarray(fg_black_bg)


splits_csv = Path("/kaggle/input/datasets/zyad5alah/splits/splits.csv")
dataset_root = Path("/kaggle/input/datasets/zyad5alah/cvdataset2027/CVDatasetFall26")

df = pd.read_csv(splits_csv)
print("Total rows:", len(df))
print(df.groupby(["split", "parent"]).size())

train_seg(
    splits_csv=splits_csv,
    dataset_root=dataset_root,
    out_dir="/kaggle/working/part_b_segmentation",
    epochs=25,
    batch_size=16,
    num_workers=0,
)