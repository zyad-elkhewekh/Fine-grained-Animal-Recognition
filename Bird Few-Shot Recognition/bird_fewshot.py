"""Bird few-shot recognition, training, and detector-crop comparison.

Run from the project root:
  python "Bird Few-Shot Recognition/bird_fewshot.py" --data-root ../CVDatasetFall26

The program trains a ResNet-18 embedding with episodic Prototypical Network
loss. It holds out entire bird species from representation training, then
uses a small support set to recognize those unseen species at validation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

SEED = 42
IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_dataset_root(given: str | None, project: Path) -> Path:
    candidates = [Path(given)] if given else []
    candidates += [project.parent.parent / "CVDatasetFall26", project.parent / "CVDatasetFall26"]
    for candidate in candidates:
        if (candidate / "Birds" / "images").is_dir():
            return candidate.resolve()
    raise FileNotFoundError("Could not find CVDatasetFall26/Birds/images. Pass --data-root.")


def load_rows(root: Path, split_csv: Path | None) -> list[dict]:
    """Index the live dataset; use only split labels from CSV (its paths may be stale)."""
    split_by_key: dict[tuple[str, str], str] = {}
    if split_csv and split_csv.is_file():
        with split_csv.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                subclass = row.get("subclass", "")
                name = Path(row.get("path", "")).name
                if subclass and name and row.get("split") in {"train", "val"}:
                    split_by_key[(subclass, name)] = row["split"]
    rows = []
    for image in sorted((root / "Birds" / "images").rglob("*")):
        if image.suffix.lower() not in IMAGE_EXTS:
            continue
        species = image.parent.name
        split = split_by_key.get((species, image.name))
        if split is None:
            # Stable per-image fallback, used only when an image is absent from the manifest.
            digest = hashlib.sha1(f"{SEED}|{species}|{image.name}".encode()).digest()
            split = "val" if int.from_bytes(digest[:4], "big") % 5 == 0 else "train"
        bbox = root / "Birds" / "bboxes" / species / f"{image.stem}.txt"
        rows.append({"path": image, "species": species, "split": split, "bbox": bbox})
    if not rows:
        raise RuntimeError(f"No bird images found below {root}")
    return rows


def crop_from_bbox(image: Image.Image, bbox_path: Path, pad: float = 0.05) -> Image.Image:
    """Crop using dataset boxes formatted as pixel xmin ymin xmax ymax."""
    if not bbox_path.is_file():
        return image
    try:
        values = bbox_path.read_text(encoding="utf-8").strip().split()
        # Some annotation writers include a leading class index; use the last four values.
        x1, y1, x2, y2 = map(float, values[-4:])
        w, h = image.size
        pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
        box = (max(0, int(x1 - pw)), max(0, int(y1 - ph)),
               min(w, int(x2 + pw)), min(h, int(y2 + ph)))
        if box[2] > box[0] and box[3] > box[1]:
            return image.crop(box)
    except (ValueError, OSError):
        pass
    return image


class BirdImages(Dataset):
    def __init__(self, rows: list[dict], training: bool = False):
        self.rows = rows
        pipeline = [transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.55, 1.0)) if training
                    else transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
        if training:
            pipeline.extend([transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.15, 0.15, 0.15)])
        pipeline.extend([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
        self.tf = transforms.Compose(pipeline)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        with Image.open(row["path"]) as source:
            image = source.convert("RGB")
        return self.tf(image), row["species"]


class EmbeddingNet(nn.Module):
    def __init__(self, pretrained: bool = True, dimension: int = 128):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        input_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.project = nn.Sequential(nn.Linear(input_dim, 256), nn.ReLU(inplace=True), nn.Linear(256, dimension))

    def forward(self, x):
        return nn.functional.normalize(self.project(self.backbone(x)), dim=1)


def episode_loss(embeddings: torch.Tensor, labels: torch.Tensor, ways: int, shots: int, queries: int):
    e = embeddings.view(ways, shots + queries, -1)
    prototypes = e[:, :shots].mean(dim=1)
    query_embeddings = e[:, shots:].reshape(ways * queries, -1)
    target = torch.arange(ways, device=embeddings.device).repeat_interleave(queries)
    logits = -torch.cdist(query_embeddings, prototypes).pow(2) * 10.0
    return nn.functional.cross_entropy(logits, target)


def train_model(rows: list[dict], seen_species: list[str], output: Path, device: torch.device,
                epochs: int, episodes_per_epoch: int, ways: int, shots: int, queries: int,
                batch_size: int, workers: int, pretrained: bool) -> tuple[EmbeddingNet, list[dict], float]:
    by_species: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["split"] == "train" and row["species"] in seen_species:
            by_species[row["species"]].append(row)
    usable = [s for s in seen_species if len(by_species[s]) >= shots + queries]
    if len(usable) < ways:
        raise RuntimeError(f"Need at least {ways} training species; found {len(usable)}")
    tf = BirdImages([], training=True).tf
    model = EmbeddingNet(pretrained=pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for _ in range(episodes_per_epoch):
            picked = random.sample(usable, ways)
            episode_rows = []
            for label, species in enumerate(picked):
                sampled = random.sample(by_species[species], shots + queries)
                episode_rows.extend((row, label) for row in sampled)
            # Each episode is small enough for one forward pass and is assembled in support/query order.
            tensors = []
            for row, _ in episode_rows:
                with Image.open(row["path"]) as im:
                    tensors.append(tf(im.convert("RGB")))
            x = torch.stack(tensors).to(device, non_blocking=True)
            y = torch.tensor([label for _, label in episode_rows], device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                z = model(x)
                loss = episode_loss(z, y, ways, shots, queries)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach())
        avg_loss = loss_sum / episodes_per_epoch
        history.append({"epoch": epoch, "episodic_loss": avg_loss})
        print(f"Epoch {epoch}/{epochs}: episodic loss={avg_loss:.4f}", flush=True)
        torch.save({"model": model.state_dict(), "species_train": seen_species,
                    "image_size": IMAGE_SIZE, "embedding_dim": 128, "seed": SEED}, output / "bird_fewshot.pt")
    return model, history, time.perf_counter() - started


@torch.inference_mode()
def embed_rows(model: EmbeddingNet, rows: list[dict], device: torch.device, batch_size: int,
               workers: int, crop_mode: str = "full", detector=None) -> tuple[torch.Tensor, list[str], float]:
    """Create embeddings; crop_mode is full, ground_truth, or detector."""
    if crop_mode == "full":
        ds = BirdImages(rows)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                            pin_memory=device.type == "cuda")
        model.eval()
        start = time.perf_counter()
        all_embeddings, all_labels = [], []
        for x, labels in loader:
            all_embeddings.append(model(x.to(device, non_blocking=True)).cpu())
            all_labels.extend(labels)
        return torch.cat(all_embeddings), all_labels, time.perf_counter() - start

    tf = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    model.eval()
    all_embeddings, all_labels = [], []
    start = time.perf_counter()
    batch = []
    def flush():
        if batch:
            x = torch.stack([tf(im) for im in batch]).to(device)
            all_embeddings.append(model(x).cpu())
            batch.clear()
    for row in rows:
        with Image.open(row["path"]) as source:
            image = source.convert("RGB")
        if crop_mode == "ground_truth":
            image = crop_from_bbox(image, row["bbox"])
        else:
            result = detector.predict(str(row["path"]), conf=0.05, verbose=False)[0]
            if len(result.boxes):
                idx = int(result.boxes.conf.argmax().item())
                x1, y1, x2, y2 = result.boxes.xyxy[idx].cpu().tolist()
                w, h = image.size
                dx, dy = (x2 - x1) * 0.05, (y2 - y1) * 0.05
                rect = (max(0, int(x1 - dx)), max(0, int(y1 - dy)), min(w, int(x2 + dx)), min(h, int(y2 + dy)))
                if rect[2] > rect[0] and rect[3] > rect[1]:
                    image = image.crop(rect)
        batch.append(image)
        all_labels.append(row["species"])
        if len(batch) >= batch_size:
            flush()
    flush()
    return torch.cat(all_embeddings), all_labels, time.perf_counter() - start


def prototype_predict(support_z: torch.Tensor, support_y: list[str], query_z: torch.Tensor) -> tuple[list[str], list[float]]:
    classes = sorted(set(support_y))
    prototypes = torch.stack([support_z[[i for i, y in enumerate(support_y) if y == c]].mean(0) for c in classes])
    distances = torch.cdist(query_z, prototypes)
    indices = distances.argmin(dim=1)
    return [classes[i] for i in indices.tolist()], distances.min(dim=1).values.tolist()


def recognize_image(model: EmbeddingNet, image_path: str | Path, support_rows: list[dict],
                    device: torch.device, detector=None, batch_size: int = 32) -> dict:
    """Recognize one image using labeled support rows (species, path, bbox).

    Pass a YOLO detector to classify a detector-cropped query. For that path,
    support rows should include ground-truth bbox files so their crops match.
    """
    query = {"path": Path(image_path), "species": "query", "bbox": Path("__missing_bbox__")}
    support_mode = "ground_truth" if detector is not None else "full"
    query_mode = "detector" if detector is not None else "full"
    support_z, support_y, _ = embed_rows(model, support_rows, device, batch_size, 0, support_mode)
    query_z, _, _ = embed_rows(model, [query], device, batch_size, 0, query_mode, detector)
    predictions, distances = prototype_predict(support_z, support_y, query_z)
    return {"species": predictions[0], "prototype_distance": float(distances[0])}


def score(predictions: list[str], truth: list[str]) -> dict:
    correct = sum(p == y for p, y in zip(predictions, truth))
    per_class = {}
    for c in sorted(set(truth)):
        ids = [i for i, y in enumerate(truth) if y == c]
        per_class[c] = sum(predictions[i] == truth[i] for i in ids) / len(ids)
    return {"accuracy": correct / max(1, len(truth)), "macro_accuracy": float(np.mean(list(per_class.values()))),
            "queries": len(truth), "per_species_accuracy": per_class}


def make_comparison_plot(results: dict, output: Path) -> None:
    import matplotlib.pyplot as plt
    names = list(results)
    vals = [results[n]["accuracy"] * 100 for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(names, vals, color=["#4C78A8", "#F58518"])
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title("Few-shot bird recognition on unseen species")
    ax.set_ylim(0, 100)
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.tick_params(axis="x", rotation=8)
    fig.tight_layout()
    fig.savefig(output / "fewshot_detection_comparison.png", dpi=180)
    plt.close(fig)


def evaluate(model: EmbeddingNet, rows: list[dict], held_species: list[str], output: Path,
             device: torch.device, batch_size: int, workers: int, shots: int, detector_path: Path | None) -> dict:
    support = [r for r in rows if r["split"] == "train" and r["species"] in held_species]
    queries = [r for r in rows if r["split"] == "val" and r["species"] in held_species]
    support, queries = sorted(support, key=lambda r: (r["species"], str(r["path"]))), sorted(queries, key=lambda r: str(r["path"]))
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in support:
        groups[row["species"]].append(row)
    support_rng = random.Random(SEED)
    support_selected = []
    counts = defaultdict(int)
    for species in sorted(groups):
        chosen = support_rng.sample(groups[species], min(shots, len(groups[species])))
        support_selected.extend(chosen)
        counts[species] = len(chosen)
    held_species = [s for s in held_species if counts[s] == shots and any(q["species"] == s for q in queries)]
    support_selected = [r for r in support_selected if r["species"] in held_species]
    queries = [r for r in queries if r["species"] in held_species]
    if not queries:
        raise RuntimeError("No held-out validation queries found; verify outputs/splits.csv")

    # Full image: both support and query are uncropped.
    full_s, full_sy, t_full_s = embed_rows(model, support_selected, device, batch_size, workers, "full")
    full_q, truth, t_full_q = embed_rows(model, queries, device, batch_size, workers, "full")
    full_pred, _ = prototype_predict(full_s, full_sy, full_q)
    results = {"Full image (no detector)": score(full_pred, truth)}
    timing = {"support_embedding_seconds": t_full_s, "query_embedding_seconds": t_full_q}

    if detector_path and detector_path.is_file():
        try:
            from ultralytics import YOLO
            detector = YOLO(str(detector_path))
            gt_s, gt_sy, t_gt_s = embed_rows(model, support_selected, device, batch_size, workers, "ground_truth")
            det_q, det_truth, t_det_q = embed_rows(model, queries, device, batch_size, workers, "detector", detector)
            det_pred, _ = prototype_predict(gt_s, gt_sy, det_q)
            results["YOLO crop (detector based)"] = score(det_pred, det_truth)
            timing.update({"ground_truth_crop_support_seconds": t_gt_s,
                           "detector_crop_query_seconds_including_detection": t_det_q,
                           "mean_detector_crop_query_seconds": t_det_q / len(queries)})
        except Exception as exc:
            print(f"Detector comparison unavailable: {exc}", flush=True)
            results["YOLO crop (detector based)"] = {"error": str(exc)}
    else:
        print(f"Detector weights not found: {detector_path}; skipping detector comparison.", flush=True)

    payload = {"protocol": {"held_out_species": held_species, "support_shots_per_species": shots,
                            "query_split": "official validation images", "seed": SEED},
               "results": results, "timing": timing}
    payload["protocol"]["held_out_species_count"] = len(held_species)
    (output / "fewshot_validation_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_comparison_plot({k: v for k, v in results.items() if "accuracy" in v}, output)
    return payload


def find_split_csv(given: str | None, project: Path) -> Path | None:
    if given:
        return Path(given)
    for candidate in (
        project / "outputs" / "parent class Classification" / "splits.csv",
        project / "outputs" / "Cat & Dog Recognition" / "splits.csv",
        project / "outputs" / "splits.csv",
    ):
        if candidate.is_file():
            return candidate
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", help="Path to CVDatasetFall26")
    parser.add_argument("--split-csv", help="Shared image split manifest; auto-detects under outputs/")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--episodes-per-epoch", type=int, default=60)
    parser.add_argument("--ways", type=int, default=5)
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--queries", type=int, default=5)
    parser.add_argument("--support-shots", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--heldout-fraction", type=float, default=0.2)
    parser.add_argument("--no-pretrained", action="store_true", help="Do not load ImageNet initialization")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    seed_everything(SEED)
    project = Path(__file__).resolve().parent.parent
    root = find_dataset_root(args.data_root, project)
    output = project / "outputs" / "Bird Few-Shot Recognition"
    output.mkdir(parents=True, exist_ok=True)
    split_csv = find_split_csv(args.split_csv, project)
    rows = load_rows(root, split_csv)
    species = sorted({r["species"] for r in rows})
    random.Random(SEED).shuffle(species)
    held_n = max(1, int(round(len(species) * args.heldout_fraction)))
    held_species = sorted(species[:held_n])
    train_species = sorted(set(species) - set(held_species))
    (output / "species_split.json").write_text(json.dumps({"seed": SEED, "training_species": train_species,
        "held_out_species": held_species}, indent=2), encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dataset: {root}\nImages: {len(rows):,}; species: {len(species)}; training species: {len(train_species)}; "
          f"unseen validation species: {len(held_species)}\nDevice: {device}", flush=True)
    checkpoint = output / "bird_fewshot.pt"
    history_path = output / "fewshot_training_history.json"
    if args.evaluate_only:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        model = EmbeddingNet(pretrained=False).to(device)
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        train_time = None
        if history_path.is_file():
            train_time = json.loads(history_path.read_text(encoding="utf-8")).get("training_seconds")
    else:
        model, history, train_time = train_model(rows, train_species, output, device, args.epochs,
            args.episodes_per_epoch, args.ways, args.shots, args.queries, args.batch_size, args.workers,
            not args.no_pretrained)
        history_path.write_text(json.dumps({"history": history, "training_seconds": train_time}, indent=2), encoding="utf-8")
    detector_path = project / "outputs" / "part_c_detection" / "bird_detector" / "weights" / "best.pt"
    result = evaluate(model, rows, held_species, output, device, args.batch_size, args.workers,
                      args.support_shots, detector_path)
    result["training_seconds"] = train_time
    result["protocol"]["training_species_count"] = len(train_species)
    result["device"] = str(device)
    (output / "fewshot_validation_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result["results"].items()}, indent=2), flush=True)
    print(f"Saved checkpoint, validation metrics, species split, history, and plot in {output}", flush=True)


if __name__ == "__main__":
    main()
