#Imports
import argparse, json, time
from pathlib import Path, PureWindowsPath
import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import models
from torchvision.transforms import functional as TF
from ultralytics import YOLO


#Output Path and Model Weights
OUT = Path(__file__).resolve().parent / "outputs"
PARENT_W = OUT / "parent class Classification" / "best_parent_model.pt"
DETECT_W = OUT / "part_c_detection" / "bird_detector" / "weights" / "best.pt"
SEG_W = OUT / "part_b_segmentation" / "best_seg_unet.pt"
FSL_DIRS = {"detected": OUT / "fsl-detected", "segmented": OUT / "fsl-segmented"} #both fsl wights in one dictionary.
PET_W = OUT / "Cat & Dog Recognition" / "best_segmented.pt"


#Constants
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
PARENTS = ["Bird", "Cat", "Dog"]
PALETTE = np.array([[0, 0, 0], [220, 20, 60], [30, 144, 255], [50, 205, 50]], np.uint8)
REFS_PER_CLASS = 20


#change the size of the image to a tensor and normalize it for the model.
def tensor(img, size):
    x = TF.to_tensor(img.resize((size, size), Image.BILINEAR))
    return TF.normalize(x, MEAN, STD)[None].to(DEVICE)


#Pads the image to make it square, filling with black.
def square(img):
    side = max(img.size)
    return ImageOps.pad(img, (side, side), color=(0, 0, 0))


#Loads the model weights and sets it to evaluation mode.
def load_state(net, path):
    net.load_state_dict(torch.load(path, map_location=DEVICE))
    return net.to(DEVICE).eval()


#Creates a ResNet18 model with a custom number of output classes.
def resnet18(n):
    m = models.resnet18()
    m.fc = nn.Linear(m.fc.in_features, n)
    return m


#Defines an encoder model that uses a ResNet50 backbone and a custom head for feature extraction and normalization.
class Encoder(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.backbone = models.resnet50()
        self.backbone.fc = nn.Identity()
        self.head = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(), nn.BatchNorm1d(512), nn.Linear(512, dim))

    def forward(self, x):
        return F.normalize(self.head(self.backbone(x)), dim=1)


class Birds:
    #Loads the Yolo, Unet, and Encoder models for bird detection, segmentation, and embedding.
    def __init__(self):
        self.detector = YOLO(str(DETECT_W))
        self.segmenter = load_state(
            smp.Unet("resnet34", encoder_weights=None, classes=4), SEG_W)
        self.encoders = {k: load_state(Encoder(), d / "best_encoder.pt")
                         for k, d in FSL_DIRS.items()}

    #Applies the Yolo model to detect birds in an image,
    #returning the cropped bird image and a visualization with bounding boxes.
    def detect(self, path):
        bgr = cv2.imread(str(path))
        res = self.detector.predict(bgr, conf=0.25, verbose=False)[0]
        if len(res.boxes) == 0:
            res = self.detector.predict(bgr, conf=0.05, verbose=False)[0]
        vis, crop = bgr.copy(), bgr
        if len(res.boxes):
            i = int(res.boxes.conf.argmax())
            x1, y1, x2, y2 = res.boxes.xyxy[i].cpu().numpy()
            h, w = bgr.shape[:2]
            px, py = (x2 - x1) * 0.05, (y2 - y1) * 0.05
            crop = bgr[max(0, int(y1 - py)):min(h, int(y2 + py)),
                       max(0, int(x1 - px)):min(w, int(x2 + px))]
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(vis, f"bird {float(res.boxes.conf[i]):.2f}",
                        (int(x1), max(15, int(y1) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), vis

    #Applies the Unet model to segment the bird from the background,
    #returning a mask where the bird is labeled as 1 and the background as 0.
    @torch.no_grad()
    def mask(self, img):
        small = self.segmenter(tensor(img, 256)).argmax(1)[0].cpu().numpy().astype(np.uint8)
        return np.array(Image.fromarray(small).resize(img.size, Image.NEAREST))

    #Segments the bird from the image using the provided mask, 
    #returning a new image where the background is blacked out.
    def segmented_bird(self, img, mask):
        fg = mask == 1
        if not fg.any():
            fg = mask > 0
        if not fg.any():
            return img
        out = Image.fromarray(np.array(img) * fg[..., None].astype(np.uint8))
        return out

    #Processes an image by detecting the bird, segmenting it,
    #and returning both the cropped and segmented images along with the visualization and mask.
    def inputs(self, path):
        img = Image.open(path).convert("RGB")
        crop, vis = self.detect(path)
        mask = self.mask(img)
        return {"detected": crop, "segmented": self.segmented_bird(img, mask)}, vis, mask

    #Embeds the provided image using the appropriate encoder based on the kind (detected or segmented),
    #returning a normalized feature vector.
    @torch.no_grad()
    def embed(self, kind, img):
        return self.encoders[kind](tensor(square(img), 224))[0].cpu()


def build_gallery(birds, data_root):
    cache = OUT / "test_gallery.pt"
    stamp = [p.stat().st_mtime for p in
             (DETECT_W, SEG_W, *(d / "best_encoder.pt" for d in FSL_DIRS.values()))]
    if cache.exists():
        saved = torch.load(cache)
        if saved["stamp"] == stamp:
            return saved["gallery"]

    df = pd.read_csv(OUT / "splits.csv")
    df = df[(df.parent == "Bird") & (df.split == "train")]
    refs = df.groupby("subclass").head(REFS_PER_CLASS)
    embs = {k: {} for k in FSL_DIRS}
    print(f"Building bird references from {len(refs)} images (first run only)...")
    for r in refs.itertuples():
        parts = PureWindowsPath(r.path).parts
        start = len(parts) - 1 - parts[::-1].index("Birds")
        inputs, _, _ = birds.inputs(Path(data_root, *parts[start:]))
        for kind, img in inputs.items():
            embs[kind].setdefault(r.subclass, []).append(birds.embed(kind, img))
    gallery = {}
    for kind, by_class in embs.items():
        names = sorted(by_class)
        protos = torch.stack([F.normalize(torch.stack(by_class[c]).mean(0), dim=0)
                              for c in names])
        gallery[kind] = (names, protos)
    torch.save({"stamp": stamp, "gallery": gallery}, cache)
    return gallery


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True, help="folder of test images")
    p.add_argument("--data", required=True, help="folder that contains Birds/")
    p.add_argument("--out", default="test_results")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    parent_net = load_state(resnet18(3), PARENT_W)
    ck = torch.load(PET_W, map_location=DEVICE, weights_only=False)
    classes = ck["classes"]
    pet_net = resnet18(len(classes))
    pet_net.load_state_dict(ck["state"])
    pet_net.to(DEVICE).eval()
    birds = Birds()
    gallery = build_gallery(birds, args.data)

    paths = sorted(x for x in Path(args.images).iterdir() if x.suffix.lower() in EXTS)
    start = time.time()
    for path in paths:
        img = Image.open(path).convert("RGB")
        parent = PARENTS[parent_net(tensor(img, 224)).argmax(1).item()]
        if parent == "Bird":
            inputs, vis, mask = birds.inputs(path)
            found = {}
            for kind, x in inputs.items():
                names, protos = gallery[kind]
                found[kind] = names[int((protos @ birds.embed(kind, x)).argmax())]
            subclass = f"detected: {found['detected']} | segmented: {found['segmented']}"
            cv2.imwrite(str(out / f"{path.stem}_detection.jpg"), vis)
        else:
            mask = birds.mask(img)
            fg = mask > 0
            seg = Image.fromarray(np.array(img) * fg[..., None].astype(np.uint8)) if fg.any() else img
            logits = pet_net(tensor(square(seg), 224))[0]
            ids = [i for i, c in enumerate(classes) if c.startswith(parent.lower() + "/")]
            subclass = classes[ids[int(logits[ids].argmax())]].split("/", 1)[1]
        Image.fromarray(PALETTE[mask]).save(out / f"{path.stem}_mask.png")
        (out / f"{path.stem}.txt").write_text(f"{parent.lower()}\n{subclass}\n", encoding="utf-8")
        print(f"{path.name}: {parent.lower()} | {subclass}")
    if paths:
        print(f"{len(paths)} images, {(time.time() - start) / len(paths):.3f} s per image")
    else:
        print("No images found in", args.images)


if __name__ == "__main__":
    main()