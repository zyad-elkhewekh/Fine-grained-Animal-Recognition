"""Experiment A: bird few-shot model on DETECTED bird crops.

Run:  python run_fsl_detected.py

Before running, set these environment variables (see the EDIT 1 note below):
    ANIMAL_DATASET_ROOT   folder that CONTAINS Birds/
    SPLITS_CSV            path to the shared splits.csv
    BIRD_DETECTOR_WEIGHTS path to best.pt from the detection notebook
    FSL_OUT               where to write outputs (optional)
"""
import os
from pathlib import Path

from PIL import Image

from fsl_data import cache_inputs, load_birds, split_for_fsl
from fsl_train import train

# ---- EDIT 2: the module that holds load_bird_detector / detect_and_crop_bird ----
from pipeline import detect_and_crop_bird, load_bird_detector

# ---- EDIT 3: settings you may want to change ----
PAD_RATIO = 0.10     # extra margin around the detected box
EPOCHS = 15
BATCH_SIZE = 32


# ---- EDIT 1: nothing to edit here. Set the paths as environment variables instead ----
def find_dataset_root():
    env = os.environ.get("ANIMAL_DATASET_ROOT")
    if env:
        return Path(env).expanduser()
    if Path("/kaggle/input").exists():
        return next(Path("/kaggle/input").rglob("Birds")).parent
    raise RuntimeError("Set ANIMAL_DATASET_ROOT to the folder that contains Birds/")


DATASET_ROOT = find_dataset_root()
SPLITS_CSV = Path(os.environ.get("SPLITS_CSV", "splits.csv")).expanduser()
WEIGHTS = Path(os.environ.get("BIRD_DETECTOR_WEIGHTS", "weights/best.pt")).expanduser()
OUT_DIR = Path(os.environ.get("FSL_OUT", "outputs/fsl")).expanduser() / "detected"


def make_preprocess():
    """image path -> cropped bird (PIL). Also counts images where nothing was detected."""
    detector = load_bird_detector(WEIGHTS)
    stats = {"total": 0, "fallback": 0}

    def preprocess(path):
        crop, _ = detect_and_crop_bird(detector, path, pad_ratio=PAD_RATIO)
        with Image.open(path) as im:
            full_size = im.size
        stats["total"] += 1
        stats["fallback"] += int(crop.size == full_size)   # full image back = no bird found
        return crop

    return preprocess, stats


def save_contact_sheet(df, out_path, n=16, thumb=160):
    """4x4 grid of cached crops, to eyeball before training."""
    sheet = Image.new("RGB", (4 * thumb, 4 * thumb))
    for k, p in enumerate(df.sample(min(n, len(df)), random_state=0).input):
        im = Image.open(p).convert("RGB")
        im.thumbnail((thumb, thumb))
        sheet.paste(im, ((k % 4) * thumb, (k // 4) * thumb))
    sheet.save(out_path)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_birds(SPLITS_CSV, DATASET_ROOT)
    preprocess, stats = make_preprocess()
    df = cache_inputs(df, preprocess, OUT_DIR / "crops_detected")   # fast after the first run
    if stats["total"]:
        print(f"Detector ran on {stats['total']} images; "
              f"{stats['fallback']} had no detection (full image used).")
    else:
        print("Crops already cached, detector not run. Delete the crops folder to redo them.")

    save_contact_sheet(df, OUT_DIR / "crop_check.png")
    print("Check this before training:", OUT_DIR / "crop_check.png")

    train_df, val_df, unseen_df = split_for_fsl(df)
    print(f"train {len(train_df)} | val {len(val_df)} | unseen {len(unseen_df)} "
          f"({unseen_df.subclass.nunique()} unseen subclasses)")

    train(train_df, val_df, unseen_df, OUT_DIR, epochs=EPOCHS, bs=BATCH_SIZE)


if __name__ == "__main__":
    main()
