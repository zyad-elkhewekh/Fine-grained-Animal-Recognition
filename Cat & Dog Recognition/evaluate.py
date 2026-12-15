import argparse,  json, time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score)
from torch.utils.data import DataLoader

from model import load_model, restrict
from preprocessing import PetDataset, load_catdog_splits, load_image, setup_paths


def predict_validation(mode, val_rows, device, out, mask_dir):
    net, saved = load_model(out / f"best_{mode}.pt", device)
    classes = saved["classes"]
    loader = DataLoader(PetDataset(val_rows, classes, mode, train=False, mask_dir=mask_dir), 32)
    truth, predicted = [], []
    start = time.time()
    with torch.no_grad():
        for x, y in loader:
            logits = net(x.to(device))
            species = [classes[i].split("/")[0] for i in y.tolist()]   # cat or dog (from stage 1)
            predicted += restrict(logits, classes, species).argmax(1).tolist()
            truth += y.tolist()
    return classes, truth, predicted, 1000 * (time.time() - start) / len(truth)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mask-dir", help="folder with predicted masks (default: ground-truth masks)")
    p.add_argument("--data", help="dataset folder (default: ROOT in preprocessing.py)")
    p.add_argument("--out", help="output folder (default: OUT in preprocessing.py)")
    p.add_argument("--splits", help="splits.csv (default: OUT/splits.csv)")
    args = p.parse_args()

    out = setup_paths(args.data, args.out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, val_rows = load_catdog_splits(args.splits)

    results, predictions = [], {}
    for mode in ("original", "segmented"):
        classes, truth, predicted, ms = predict_validation(mode, val_rows, device, out, args.mask_dir)
        predictions[mode] = predicted
        accuracy_by_species = {}
        for species in ("cat", "dog"):
            ids = [i for i, t in enumerate(truth) if classes[t].startswith(species)]
            accuracy_by_species[species] = accuracy_score([truth[i] for i in ids],
                                                          [predicted[i] for i in ids])
        try:
            minutes = json.load(open(out / f"train_info_{mode}.json"))["train_seconds"] / 60
        except FileNotFoundError:
            minutes = None
        results.append({"model": mode,
                        "accuracy": accuracy_score(truth, predicted),
                        "f1_macro": f1_score(truth, predicted, average="macro", zero_division=0),
                        "cat_accuracy": accuracy_by_species["cat"],
                        "dog_accuracy": accuracy_by_species["dog"],
                        "train_minutes": minutes,
                        "test_ms_per_image": ms})

        # per-breed report and confusion matrix
        labels = list(range(len(classes)))
        open(out / f"report_{mode}.txt", "w").write(classification_report(
            truth, predicted, labels=labels, target_names=classes, zero_division=0))
        size = max(8, len(classes) * 0.3)
        fig, ax = plt.subplots(figsize=(size, size))
        ConfusionMatrixDisplay.from_predictions(truth, predicted, labels=labels,
                                                display_labels=classes, xticks_rotation=90,
                                                include_values=len(classes) <= 20,
                                                colorbar=False, ax=ax)
        ax.set_title(f"Confusion matrix ({mode})")
        fig.tight_layout()
        fig.savefig(out / f"confusion_{mode}.png", dpi=150)
        plt.close(fig)

    table = pd.DataFrame(results).set_index("model").T
    table.to_csv(out / "comparison.csv")
    print(table.to_string(float_format=lambda v: f"{v:.4f}"))

    # sample images for the report: first the images where the two models disagree
    order = sorted(range(len(val_rows)),
                   key=lambda i: predictions["original"][i] == predictions["segmented"][i])[:6]
    fig, axes = plt.subplots(len(order), 2, figsize=(8, 3.4 * len(order)), squeeze=False)
    for row_axes, i in zip(axes, order):
        for ax, mode in zip(row_axes, ("original", "segmented")):
            guess = classes[predictions[mode][i]]
            ax.imshow(load_image(val_rows[i], mode, args.mask_dir))
            ax.set_title(f"true: {val_rows[i]['label']}\npredicted: {guess}", fontsize=8,
                         color="green" if guess == val_rows[i]["label"] else "red")
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "val_samples.png", dpi=130)


if __name__ == "__main__":
    main()
