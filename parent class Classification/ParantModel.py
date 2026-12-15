import json
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import models

from preprocessing import (BS, OUT, PARENTS, SEED, VAL_FRAC,
                           ParentDS, build_index, make_split, train_tf, val_tf)

EPOCHS = 10
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def build_model():
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    m.fc = nn.Linear(m.fc.in_features, len(PARENTS))
    return m.to(DEVICE)


def run_epoch(model, loader, loss_fn, opt=None):
    train = opt is not None
    model.train(train)
    tot_loss = correct = n = 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            tot_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return tot_loss / n, correct / n


def train_model(df):
    tr, va = df[df.split == "train"], df[df.split == "val"]
    tl = DataLoader(ParentDS(tr, train_tf), BS, shuffle=True, num_workers=2)
    vl = DataLoader(ParentDS(va, val_tf), BS, shuffle=False, num_workers=2)

    counts = tr.parent.value_counts().reindex(PARENTS).values
    w = torch.tensor(counts.sum() / (len(PARENTS) * counts), dtype=torch.float32).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=w)

    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    hist, best, t0 = [], 0, time.time()
    for ep in range(1, EPOCHS + 1):
        trl, tra = run_epoch(model, tl, loss_fn, opt)
        vll, vaa = run_epoch(model, vl, loss_fn)
        hist.append((trl, tra, vll, vaa))
        print(f"Epoch {ep:02d}/{EPOCHS} | train loss {trl:.4f} acc {tra:.4f} | "
              f"val loss {vll:.4f} acc {vaa:.4f}")
        if vaa > best:
            best = vaa
            torch.save(model.state_dict(), OUT / "best_parent_model.pt")
    train_time = time.time() - t0
    return model, vl, hist, best, train_time


@torch.no_grad()
def evaluate(model, vl, va_df, hist, best, train_time):
    model.load_state_dict(torch.load(OUT / "best_parent_model.pt", map_location=DEVICE))
    model.eval()
    t0 = time.time()
    ys, ps = [], []
    for x, y in vl:
        ps += model(x.to(DEVICE)).argmax(1).cpu().tolist()
        ys += y.tolist()
    test_time = time.time() - t0

    print(classification_report(ys, ps, target_names=PARENTS, digits=4))

    # curves
    h = np.array(hist)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(h[:, 0], label="train"); ax[0].plot(h[:, 2], label="val"); ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(h[:, 1], label="train"); ax[1].plot(h[:, 3], label="val"); ax[1].set_title("Accuracy"); ax[1].legend()
    plt.tight_layout(); plt.savefig(OUT / "curves.png", dpi=150); plt.close()

    # confusion matrix
    cm = confusion_matrix(ys, ps)
    plt.figure(figsize=(4, 4)); plt.imshow(cm, cmap="Blues")
    plt.xticks(range(3), PARENTS); plt.yticks(range(3), PARENTS)
    for i in range(3):
        for j in range(3):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close()

    sample = va_df.sample(min(16, len(va_df)), random_state=SEED).reset_index(drop=True)
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for ax, (_, r) in zip(axes.ravel(), sample.iterrows()):
        img = Image.open(r.path).convert("RGB")
        x = val_tf(img).unsqueeze(0).to(DEVICE)
        pred = PARENTS[model(x).argmax(1).item()]
        ax.imshow(img); ax.axis("off")
        ax.set_title(f"T:{r.parent} P:{pred}", color="green" if pred == r.parent else "red", fontsize=9)
    plt.tight_layout(); plt.savefig(OUT / "val_predictions.png", dpi=150); plt.close()

    res = dict(train_pct=1 - VAL_FRAC, val_pct=VAL_FRAC, best_val_acc=best,
               train_time_sec=train_time, val_inference_time_sec=test_time)
    json.dump(res, open(OUT / "results.json", "w"), indent=2)
    print(res)


def load_parent_model(path=OUT / "best_parent_model.pt"):
    m = build_model()
    m.load_state_dict(torch.load(path, map_location=DEVICE))
    return m.eval()


@torch.no_grad()
def predict_parent(model, image_path):
    img = Image.open(image_path).convert("RGB")
    return PARENTS[model(val_tf(img).unsqueeze(0).to(DEVICE)).argmax(1).item()]


if __name__ == "__main__":
    df, bad = build_index()
    df = make_split(df)
    model, vl, hist, best, train_time = train_model(df)
    evaluate(model, vl, df[df.split == "val"], hist, best, train_time)
