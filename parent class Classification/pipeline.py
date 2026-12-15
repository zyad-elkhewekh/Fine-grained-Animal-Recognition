import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import torch
from PIL import Image
from ultralytics import YOLO

os.environ["WANDB_DISABLED"] = "true"
os.environ["YOLO_VERBOSE"] = "True"

# Resolve project root reliably regardless of working directory
# Use .parent.parent if pipeline.py is inside a subfolder (e.g., src/), or .parent if at repo root
_FILE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _FILE_DIR.parent if _FILE_DIR.name in {"src", "scripts", "notebooks"} else _FILE_DIR

if Path("/kaggle/input").exists():
    SEARCH_ROOT = Path("/kaggle/input")
    OUT_DIR = Path("/kaggle/working/outputs/part_c_detection")
else:
    SEARCH_ROOT = PROJECT_ROOT
    OUT_DIR = PROJECT_ROOT / "outputs" / "part_c_detection"

YOLO_DATA_DIR = OUT_DIR / "yolo_birds_dataset"
DEFAULT_WEIGHTS = OUT_DIR / "bird_detector" / "weights" / "best.pt"

SEED = 42
IMG_SIZE = 640
EPOCHS = 30
BATCH_SIZE = 32  # Reduce to 16 if local GPU VRAM is limited


def load_bird_detector(weights_path: str | Path = DEFAULT_WEIGHTS) -> YOLO:
    """Load the trained bird object detection model."""
    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"Bird detector weights not found at: {weights_path}")
    return YOLO(str(weights_path))


def detect_and_crop_bird(model: YOLO, image_path: str | Path, pad_ratio: float = 0.05):
    """
    Detect the bird in an image and return:
      1. cropped_pil (PIL.Image): Cropped bird region with padding for Part D (Few-Shot).
      2. vis_bgr (np.ndarray): Annotated BGR image with bounding box for exam deliverable.
    """
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at: {image_path}")

    h, w = img_bgr.shape[:2]

    res = model.predict(img_bgr, conf=0.25, verbose=False)[0]
    if len(res.boxes) == 0:
        # Lower confidence fallback for small or occluded birds
        res = model.predict(img_bgr, conf=0.05, verbose=False)[0]

    vis_bgr = res.plot()

    if len(res.boxes) > 0:
        # Select highest-confidence detection
        best_idx = int(res.boxes.conf.argmax().item())
        x1, y1, x2, y2 = res.boxes.xyxy[best_idx].cpu().numpy()

        # Apply slight padding to preserve fine-grained cues (beak tip, tail feathers)
        bw, bh = x2 - x1, y2 - y1
        x1 = max(0, int(x1 - bw * pad_ratio))
        y1 = max(0, int(y1 - bh * pad_ratio))
        x2 = min(w, int(x2 + bw * pad_ratio))
        y2 = min(h, int(y2 + bh * pad_ratio))
        crop_bgr = img_bgr[y1:y2, x1:x2]
    else:
        # Fallback to full image if no bird is detected to prevent pipeline crashes
        crop_bgr = img_bgr

    cropped_pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    return cropped_pil, vis_bgr


if __name__ == "__main__":
    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("Device:", torch.cuda.get_device_name(0))
        print("CUDA version:", torch.version.cuda)

    splits_csv = next(SEARCH_ROOT.rglob("splits.csv"), None)
    birds_dir = next(SEARCH_ROOT.rglob("Birds"), None)
    dataset_root = birds_dir.parent if birds_dir else None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Environment :", "Kaggle" if Path("/kaggle/input").exists() else f"Local ({os.name})")
    print("SPLITS_CSV  :", splits_csv)
    print("DATASET_ROOT:", dataset_root)
    print("OUT_DIR     :", OUT_DIR)

    # Quick test on one validation image
    detector = load_bird_detector()
    val_imgs = sorted((YOLO_DATA_DIR / "images" / "val").glob("*"))
    if not val_imgs:
        raise FileNotFoundError(f"No validation images found in {YOLO_DATA_DIR / 'images' / 'val'}")

    cropped_bird, vis_img = detect_and_crop_bird(detector, val_imgs[0])

    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    ax[0].imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
    ax[0].set_title("Detection Visualization")
    ax[0].axis("off")

    ax[1].imshow(cropped_bird)
    ax[1].set_title("Cropped Output for Part D")
    ax[1].axis("off")
    plt.tight_layout()
    plt.show()
