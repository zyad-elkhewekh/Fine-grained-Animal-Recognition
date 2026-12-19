"""Experiment B: bird few-shot model on SEGMENTED original birds (black background).

Reuses the exact same dataset split, ResNet-50 Encoder, batch-hard triplet loss,
evaluation, and checkpoint format (`best_encoder.pt` state_dict) as
`bird-fsl-detected/` so both Part D / e experiments are directly comparable and
plug into `pipeline.py` seamlessly.

Usage (local):
    python "bird-fsl-segmented/run_fsl_segmented.py"

Optional environment variables (also configurable via CLI flags):
    ANIMAL_DATASET_ROOT   folder that CONTAINS Birds/ (default: <repo>/Dataset)
    SPLITS_CSV            path to shared splits.csv (default: <repo>/outputs/splits.csv)
    SEG_WEIGHTS           path to best_seg_unet.pt (default: <repo>/outputs/part_b_segmentation/best_seg_unet.pt)
    FSL_OUT               output parent folder (default: <repo>/outputs) -> writes to <FSL_OUT>/fsl-segmented
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm.auto import tqdm

REPO_DIR = Path(__file__).resolve().parent.parent
_DETECTED_DIR = REPO_DIR / "bird-fsl-detected"
if _DETECTED_DIR.is_dir():
    sys.path.insert(0, str(_DETECTED_DIR))

from fsl_data import MEAN, STD, load_birds, split_for_fsl  # noqa: E402
from fsl_train import DEVICE, train  # noqa: E402

# Must match animal_segmentation/animal_multi_class_segmentation.py and pipeline.py
SEG_SIZE = 256
SEG_NUM_CLASSES = 4
SEG_IDS = {"bird": 1, "cat": 2, "dog": 3}

DEFAULT_EPOCHS = 15
DEFAULT_SEG_BATCH_SIZE = 32
DEFAULT_WORKERS = 2
DEFAULT_CROP = False # Must match SEGMENTED_CROP in pipeline.py


def find_dataset_root(given: str | None = None) -> Path:
    if given:
        return Path(given).expanduser()
    env = os.environ.get("ANIMAL_DATASET_ROOT")
    if env:
        return Path(env).expanduser()
    local = REPO_DIR / "Dataset"
    if (local / "Birds").is_dir():
        return local
    if Path("/kaggle/input").exists():
        return next(Path("/kaggle/input").rglob("Birds")).parent
    raise RuntimeError("Set ANIMAL_DATASET_ROOT or pass --data-root to the folder that contains Birds/")


def default_splits_csv() -> Path:
    env = os.environ.get("SPLITS_CSV")
    if env:
        return Path(env).expanduser()
    return REPO_DIR / "outputs" / "splits.csv"


def default_seg_weights() -> Path:
    env = os.environ.get("SEG_WEIGHTS")
    if env:
        return Path(env).expanduser()
    return REPO_DIR / "outputs" / "part_b_segmentation" / "best_seg_unet.pt"


def default_out_dir() -> Path:
    env = os.environ.get("FSL_OUT")
    base = Path(env).expanduser() if env else REPO_DIR / "outputs"
    return base / "fsl-segmented"


def load_segmenter(weights_path: Path, device: str):
    """Load the Part B multiclass U-Net (ResNet-34 encoder, 4 classes)."""
    import segmentation_models_pytorch as smp

    if not weights_path.is_file():
        raise FileNotFoundError(f"Segmentation weights not found: {weights_path}")
    net = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=SEG_NUM_CLASSES,
    )
    state = torch.load(weights_path, map_location=device, weights_only=True)
    net.load_state_dict(state)
    return net.to(device).eval()


def black_background(
    image: Image.Image,
    mask: np.ndarray,
    species: str = "bird",
    crop: bool = False,
) -> tuple[Image.Image, str]:
    """Keep the bird's RGB pixels and zero all non-bird pixels (matches pipeline.py).

    Returns (segmented_image, status) where status is one of:
      'bird'   -> mask contained bird pixels (class id 1)
      'any_fg' -> no bird class pixels; kept any non-background animal pixels (mask > 0)
      'empty'  -> empty predicted mask; kept original image unchanged
    """
    fg = mask == SEG_IDS[species]
    status = "bird"
    if not fg.any():
        fg = mask > 0
        status = "any_fg"
    if not fg.any():
        return image, "empty"
    out = Image.fromarray(np.array(image) * fg[..., None].astype(np.uint8))
    if crop:
        ys, xs = np.where(fg)
        out = out.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    return out, status


class _SegInferenceDS(Dataset):
    """Loads bird images and prepares 256x256 tensors for batched U-Net inference."""

    def __init__(self, rows: list[tuple[str, str]]):
        self.rows = rows  # list of (src_path, dst_path)
        self.tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        src, dst = self.rows[idx]
        with Image.open(src) as im:
            rgb = im.convert("RGB")
            x = self.tf(rgb.resize((SEG_SIZE, SEG_SIZE), Image.BILINEAR))
        return x, src, dst


def _gt_mask_for_row(row) -> Path | None:
    """Resolve the ground-truth bird mask path if available."""
    mask_col = getattr(row, "mask", None)
    if isinstance(mask_col, str) and mask_col and Path(mask_col).is_file():
        return Path(mask_col)
    src = Path(row.path)
    parts = list(src.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            candidate = Path(*parts[:i], "masks", *parts[i + 1 :]).with_suffix(".png")
            if candidate.is_file():
                return candidate
            break
    return None


def cache_segmented_inputs(
    df,
    out_cache_dir: Path,
    seg_weights: Path | None,
    mask_source: str = "pred",
    crop: bool = DEFAULT_CROP,
    seg_batch_size: int = DEFAULT_SEG_BATCH_SIZE,
    workers: int = DEFAULT_WORKERS,
) -> tuple[object, dict]:
    """Generate and cache segmented bird PNGs (RGB foreground, black background).

    Skips images that already exist in `out_cache_dir`. Delete `out_cache_dir`
    after retraining the segmenter or changing `crop` / `mask_source`.
    """
    df = df.copy()
    inputs: list[str] = []
    pending_pred: list[tuple[str, str]] = []
    pending_gt: list[tuple[object, str]] = []

    for r in df.itertuples():
        dst = out_cache_dir / r.split / r.subclass / (Path(r.path).stem + ".png")
        inputs.append(str(dst))
        if not dst.exists():
            if mask_source == "pred":
                pending_pred.append((r.path, str(dst)))
            else:
                pending_gt.append((r, str(dst)))

    df["input"] = inputs
    stats = {
        "mask_source": mask_source,
        "crop": crop,
        "total_images": len(df),
        "newly_processed": 0,
        "bird_mask": 0,
        "any_fg_fallback": 0,
        "empty_fallback": 0,
        "preprocess_seconds": 0.0,
    }

    if not pending_pred and not pending_gt:
        print("Segmented images already cached; delete the cache folder to regenerate.")
        return df, stats

    t0 = time.perf_counter()

    if mask_source == "pred":
        assert seg_weights is not None
        seg_model = load_segmenter(seg_weights, DEVICE)
        loader = DataLoader(
            _SegInferenceDS(pending_pred),
            batch_size=seg_batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=(DEVICE == "cuda"),
        )
        with torch.no_grad():
            for x, srcs, dsts in tqdm(loader, desc="Segmenting birds"):
                preds = seg_model(x.to(DEVICE, non_blocking=True)).argmax(1).cpu().numpy().astype(np.uint8)
                for pred_small, src, dst in zip(preds, srcs, dsts):
                    dst_path = Path(dst)
                    dst_path.parent.mkdir(parents=True, exist_ok=True)
                    with Image.open(src) as im:
                        orig = im.convert("RGB")
                        w, h = orig.size
                    mask = np.array(Image.fromarray(pred_small).resize((w, h), Image.NEAREST))
                    seg_img, status = black_background(orig, mask, species="bird", crop=crop)
                    seg_img.save(dst_path)
                    stats["newly_processed"] += 1
                    if status == "bird":
                        stats["bird_mask"] += 1
                    elif status == "any_fg":
                        stats["any_fg_fallback"] += 1
                    else:
                        stats["empty_fallback"] += 1
        del seg_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        for r, dst in tqdm(pending_gt, desc="Applying GT bird masks"):
            dst_path = Path(dst)
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(r.path) as im:
                orig = im.convert("RGB")
                w, h = orig.size
            mask_path = _gt_mask_for_row(r)
            if mask_path is not None:
                m = np.array(Image.open(mask_path).convert("L").resize((w, h), Image.NEAREST))
                mask = np.where(m > 127, SEG_IDS["bird"], 0).astype(np.uint8)
            else:
                mask = np.zeros((h, w), dtype=np.uint8)
            seg_img, status = black_background(orig, mask, species="bird", crop=crop)
            seg_img.save(dst_path)
            stats["newly_processed"] += 1
            if status == "bird":
                stats["bird_mask"] += 1
            elif status == "any_fg":
                stats["any_fg_fallback"] += 1
            else:
                stats["empty_fallback"] += 1

    stats["preprocess_seconds"] = round(time.perf_counter() - t0, 2)
    return df, stats


def save_contact_sheet(df, out_path: Path, n: int = 16, thumb: int = 160) -> None:
    """4x4 grid of cached segmented birds to visually verify masks before training."""
    sheet = Image.new("RGB", (4 * thumb, 4 * thumb))
    for k, p in enumerate(df.sample(min(n, len(df)), random_state=0).input):
        with Image.open(p) as im:
            im = im.convert("RGB")
            im.thumbnail((thumb, thumb))
            sheet.paste(im, ((k % 4) * thumb, (k // 4) * thumb))
    sheet.save(out_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", help="Folder containing Birds/ (env: ANIMAL_DATASET_ROOT)")
    p.add_argument("--splits-csv", help="Shared splits.csv (env: SPLITS_CSV)")
    p.add_argument("--seg-weights", help="best_seg_unet.pt from Part B (env: SEG_WEIGHTS)")
    p.add_argument("--out-dir", help="Output folder (default: <FSL_OUT or outputs>/fsl-segmented)")
    p.add_argument("--mask-source", choices=["pred", "gt"], default="pred",
                   help="Use predicted U-Net masks (default, per spec) or ground-truth masks")
    p.add_argument("--crop", action="store_true", default=DEFAULT_CROP,
                   help="Crop tight bounding box around segmented bird (default: False)")
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--p", type=int, default=16, help="Subclasses per PK batch")
    p.add_argument("--k", type=int, default=4, help="Images per subclass per PK batch")
    p.add_argument("--margin", type=float, default=0.3)
    p.add_argument("--seg-batch-size", type=int, default=DEFAULT_SEG_BATCH_SIZE)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--show", action="store_true", help="Display matplotlib figures interactively")
    p.add_argument("--cache-only", action="store_true", help="Only build segmented image cache and check sheet")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = find_dataset_root(args.data_root)
    splits_csv = Path(args.splits_csv).expanduser() if args.splits_csv else default_splits_csv()
    seg_weights = Path(args.seg_weights).expanduser() if args.seg_weights else default_seg_weights()
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {DEVICE}")
    print(f"Dataset root: {dataset_root}")
    print(f"Splits CSV:   {splits_csv}")
    print(f"Mask source:  {args.mask_source}" + (f" ({seg_weights})" if args.mask_source == "pred" else ""))
    print(f"Crop to mask: {args.crop}")
    print(f"Output dir:   {out_dir}")

    df = load_birds(splits_csv, dataset_root)
    cache_dir = out_dir / "crops_segmented"
    df, seg_stats = cache_segmented_inputs(
        df,
        out_cache_dir=cache_dir,
        seg_weights=seg_weights if args.mask_source == "pred" else None,
        mask_source=args.mask_source,
        crop=args.crop,
        seg_batch_size=args.seg_batch_size,
        workers=args.workers,
    )
    (out_dir / "seg_stats.json").write_text(json.dumps(seg_stats, indent=2), encoding="utf-8")
    print(
        f"Segmentation stats: processed {seg_stats['newly_processed']}/{seg_stats['total_images']} | "
        f"bird={seg_stats['bird_mask']} any_fg_fallback={seg_stats['any_fg_fallback']} "
        f"empty_fallback={seg_stats['empty_fallback']} | {seg_stats['preprocess_seconds']}s"
    )

    save_contact_sheet(df, out_dir / "seg_check.png")
    print("Check segmented samples before training:", out_dir / "seg_check.png")
    if args.cache_only:
        return

    train_df, val_df, unseen_df = split_for_fsl(df)
    print(
        f"train {len(train_df)} | val {len(val_df)} | unseen {len(unseen_df)} "
        f"({unseen_df.subclass.nunique()} unseen subclasses)"
    )

    train(
        train_df,
        val_df,
        unseen_df,
        out_dir,
        epochs=args.epochs,
        p=args.p,
        k=args.k,
        margin=args.margin,
        pretrained=not args.no_pretrained,
        workers=args.workers,
        show=args.show,
    )
    print(f"\nSaved checkpoint and metrics in {out_dir}")
    print("Checkpoint format: raw Encoder state_dict at", out_dir / "best_encoder.pt")


if __name__ == "__main__":
    main()
