import os
from pathlib import Path
from fsl_data import *

def find_dataset_root():
    env = os.environ.get("ANIMAL_DATASET_ROOT")           # folder that contains Birds/
    if env:
        return Path(env).expanduser()
    if Path("/kaggle/input").exists():                  # Kaggle: search for it
        return next(Path("/kaggle/input").rglob("Birds")).parent
    raise RuntimeError("Set ANIMAL_DATASET_ROOT to the folder that contains Birds/")

DATASET_ROOT = find_dataset_root()
SPLITS_CSV = Path(os.environ.get("SPLITS_CSV", "splits.csv")).expanduser()
OUT_DIR = Path(os.environ.get("FSL_OUT", "outputs/fsl")).expanduser()

df = load_birds(SPLITS_CSV, DATASET_ROOT)

df = cache_inputs(df, my_preprocess_fn, "crops_detected")   # my_preprocess_fn: image path -> PIL image
train_df, val_df, unseen_df = split_for_fsl(df)
train_ds = TripletDS(train_df)