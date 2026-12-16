"""Training and evaluation for the bird few-shot model (Part D).

Import `train` from your start script:

    from fsl_train import train
    results = train(train_df, val_df, unseen_df, OUT_DIR)

Files written to out_dir:
    best_encoder.pt, fsl_results.json, train_log.csv   weights, final numbers, per-epoch log
    curves.png                       loss and accuracy per epoch (updated every epoch)
    predictions.png, errors.png      original + detected crop with true / predicted subclass
    per_subclass_accuracy.csv        which subclasses the model finds hardest
    embeddings_unseen.png            t-SNE of unseen subclasses (do they form clusters?)
    distance_hist.png                same-subclass vs different-subclass distances + threshold
"""
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from tqdm.auto import tqdm

from fsl_data import SEED, LabeledDS, PKBatchSampler, eval_tf

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- model and loss
class Encoder(nn.Module):
    """Pretrained ResNet50 -> small head -> L2-normalised embedding."""

    def __init__(self, dim=256, pretrained=True):
        super().__init__()
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Identity()
        self.backbone = m
        self.head = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(),
                                  nn.BatchNorm1d(512), nn.Linear(512, dim))

    def forward(self, x):
        return F.normalize(self.head(self.backbone(x)), dim=1)


def batch_hard_loss(emb, labels, margin):
    """For every image: hardest same-subclass partner vs hardest other-subclass image in the batch.
    Also returns the share of images where the hardest positive is already closer (train signal)."""
    d = (2 - 2 * emb @ emb.T).clamp(min=1e-8).sqrt()          # euclidean distance, safe gradient
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    hardest_pos = d.masked_fill(~same | eye, -1.0).max(1).values
    hardest_neg = d.masked_fill(same, 1e9).min(1).values
    loss = F.relu(hardest_pos - hardest_neg + margin).mean()
    return loss, (hardest_pos < hardest_neg).float().mean()


# ----------------------------------------------------------------------------- embeddings
class ImgDS(Dataset):
    def __init__(self, df):
        self.paths = list(df.input)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return eval_tf(Image.open(self.paths[i]).convert("RGB"))


@torch.no_grad()
def embed(enc, df, bs=64, workers=2):
    enc.eval()
    out = [enc(x.to(DEVICE)).cpu() for x in DataLoader(ImgDS(df), bs, num_workers=workers)]
    return torch.cat(out)


# ----------------------------------------------------------------------------- metrics
def evaluate_seen(er, ref_labels, ev, val_labels):
    """Nearest class prototype (mean reference embedding). Returns top-1, top-5, predictions."""
    classes = sorted(set(ref_labels))
    arr = np.array(ref_labels)
    protos = torch.stack([F.normalize(er[torch.from_numpy(arr == c)].mean(0), dim=0) for c in classes])
    top = (ev @ protos.T).topk(min(5, len(classes)), dim=1).indices.numpy()
    cls, true = np.array(classes), np.array(val_labels)
    pred = cls[top[:, 0]]
    top5 = float(np.mean([t in cls[row] for t, row in zip(true, top)]))
    return float((pred == true).mean()), top5, pred


def one_shot(eu, labels, n_draws=5):
    """Unseen subclasses: ONE random reference image per class, the rest are queries.
    Averaged over several random reference choices because a single draw is noisy."""
    labels, classes, accs = np.array(labels), None, []
    classes = sorted(set(labels))
    for s in range(n_draws):
        rng = np.random.default_rng(SEED + s)
        ref_idx = [int(rng.choice(np.where(labels == c)[0])) for c in classes]
        mask = np.ones(len(labels), bool)
        mask[ref_idx] = False
        pred = np.array(classes)[(eu[mask] @ eu[ref_idx].T).argmax(1).numpy()]
        accs.append((pred == labels[mask]).mean())
    return float(np.mean(accs)), float(np.std(accs))


def pair_distances(e, labels):
    d = (2 - 2 * e @ e.T).clamp(min=0).sqrt()
    iu = torch.triu_indices(len(e), len(e), 1)
    labels = np.asarray(labels)
    same = labels[iu[0].numpy()] == labels[iu[1].numpy()]
    return d[iu[0], iu[1]].numpy(), same


def balanced_acc(d, same, t):
    pred = d < t
    tpr = pred[same].mean() if same.any() else 0.0
    tnr = (~pred[~same]).mean() if (~same).any() else 0.0
    return (tpr + tnr) / 2


def no_match_threshold(eu, labels):
    """Distance below which two birds count as the same subclass.
    Tuned on half of the unseen subclasses and tested on the other half."""
    labels = np.array(labels)
    half_a = set(sorted(set(labels))[::2])
    in_a = np.array([l in half_a for l in labels])
    d_a, s_a = pair_distances(eu[torch.from_numpy(in_a)], labels[in_a])
    d_b, s_b = pair_distances(eu[torch.from_numpy(~in_a)], labels[~in_a])
    ts = np.linspace(0, 2, 201)
    t = float(ts[int(np.argmax([balanced_acc(d_a, s_a, x) for x in ts]))])
    return t, float(balanced_acc(d_a, s_a, t)), float(balanced_acc(d_b, s_b, t)), (d_b, s_b)


# ----------------------------------------------------------------------------- figures
def _finish(fig, path, show):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.show() if show else plt.close(fig)


def plot_curves(log, path, show=False):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(log.epoch, log.loss)
    ax[0].set_title("Training loss (batch-hard triplet)")
    ax[1].plot(log.epoch, log.train_bh_acc, label="train (hardest pair)")
    ax[1].plot(log.epoch, log.val_top1, label="val top-1")
    ax[1].plot(log.epoch, log.val_top5, label="val top-5")
    ax[1].set_title("Seen subclasses"); ax[1].legend()
    ax[2].plot(log.epoch, log.unseen_1shot)
    ax[2].fill_between(log.epoch, log.unseen_1shot - log.unseen_1shot_std,
                       log.unseen_1shot + log.unseen_1shot_std, alpha=0.2)
    ax[2].set_title("Unseen subclasses, 1-shot accuracy")
    for a in ax:
        a.set_xlabel("epoch")
    _finish(fig, path, show)


def plot_predictions(df, pred, path, n=8, errors_only=False, show=False):
    """Original image next to its detected crop, with true and predicted subclass."""
    d = df.assign(pred=pred)
    if errors_only:
        d = d[d.pred != d.subclass]
    if d.empty:
        return
    d = d.sample(min(n, len(d)), random_state=SEED)
    rows = math.ceil(len(d) / 2)
    fig, axes = plt.subplots(rows, 4, figsize=(13, 3.2 * rows))
    axes = np.atleast_2d(axes)
    for a in axes.ravel():
        a.axis("off")
    for k, r in enumerate(d.itertuples()):
        i, j = divmod(k, 2)
        axes[i, 2 * j].imshow(Image.open(r.path).convert("RGB"))
        axes[i, 2 * j].set_title("original", fontsize=8)
        axes[i, 2 * j + 1].imshow(Image.open(r.input).convert("RGB"))
        axes[i, 2 * j + 1].set_title(
            f"input to model\nTrue: {r.subclass.replace('_', ' ')}\nPred: {r.pred.replace('_', ' ')}",
            color="green" if r.pred == r.subclass else "red", fontsize=8)
    _finish(fig, path, show)


def plot_embeddings(eu, labels, path, show=False):
    from sklearn.manifold import TSNE
    z = TSNE(n_components=2, init="pca", perplexity=min(30, len(eu) - 1),
             random_state=SEED).fit_transform(eu.numpy())
    codes = np.unique(labels, return_inverse=True)[1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(z[:, 0], z[:, 1], c=codes, cmap="tab20", s=10)
    ax.set_title("Unseen subclasses, one colour each (t-SNE of embeddings)")
    ax.set_xticks([]); ax.set_yticks([])
    _finish(fig, path, show)


def plot_distance_hist(d, same, t, path, show=False):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(d[~same], bins=50, alpha=0.6, density=True, label="different subclass")
    if same.any():
        ax.hist(d[same], bins=50, alpha=0.6, density=True, label="same subclass")
    ax.axvline(t, color="k", linestyle="--", label=f'"no match" threshold {t:.2f}')
    ax.set_xlabel("embedding distance"); ax.legend()
    _finish(fig, path, show)


# ----------------------------------------------------------------------------- training
def train(train_df, val_df, unseen_df, out_dir, epochs=30, p=16, k=4, margin=0.3,
          pretrained=True, workers=2, show=True):
    """p subclasses x k images per batch. train_df / val_df / unseen_df need `input`, `path`, `subclass`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    torch.manual_seed(SEED)

    c2i = {c: i for i, c in enumerate(sorted(train_df.subclass.unique()))}
    sampler = PKBatchSampler(list(train_df.subclass), p, k)
    loader = DataLoader(LabeledDS(train_df, c2i), batch_sampler=sampler, num_workers=workers)

    enc = Encoder(pretrained=pretrained).to(DEVICE)
    opt = torch.optim.AdamW([{"params": enc.backbone.parameters(), "lr": 1e-4},
                             {"params": enc.head.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    refs = train_df.groupby("subclass").head(20)          # references for validation
    ref_l, val_l, un_l = list(refs.subclass), list(val_df.subclass), list(unseen_df.subclass)

    log, best, t0 = [], -1.0, time.time()
    for epoch in range(1, epochs + 1):
        enc.train()
        tot = bh = n = 0
        for x, y in tqdm(loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            loss, acc = batch_hard_loss(enc(x.to(DEVICE)), y.to(DEVICE), margin)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, bh, n = tot + loss.item(), bh + acc.item(), n + 1
        sched.step()

        er, ev, eu = embed(enc, refs, workers=workers), embed(enc, val_df, workers=workers), \
            embed(enc, unseen_df, workers=workers)
        top1, top5, _ = evaluate_seen(er, ref_l, ev, val_l)
        os_m, os_s = one_shot(eu, un_l)
        log.append(dict(epoch=epoch, loss=tot / n, train_bh_acc=bh / n, val_top1=top1, val_top5=top5,
                        unseen_1shot=os_m, unseen_1shot_std=os_s, minutes=(time.time() - t0) / 60))
        pd.DataFrame(log).to_csv(out_dir / "train_log.csv", index=False)
        plot_curves(pd.DataFrame(log), out_dir / "curves.png")
        print(f"Epoch {epoch:02d}/{epochs} | loss {tot / n:.4f} | train hardest-pair acc {bh / n:.3f} | "
              f"val top-1 {top1:.4f} top-5 {top5:.4f} | unseen 1-shot {os_m:.4f} +/- {os_s:.3f} | "
              f"{(time.time() - t0) / 60:.1f} min")
        if top1 > best:
            best = top1
            torch.save(enc.state_dict(), out_dir / "best_encoder.pt")
    train_time = time.time() - t0

    # ---- final evaluation with the best weights
    enc.load_state_dict(torch.load(out_dir / "best_encoder.pt", map_location=DEVICE))
    t1 = time.time()
    er, ev, eu = embed(enc, refs, workers=workers), embed(enc, val_df, workers=workers), \
        embed(enc, unseen_df, workers=workers)
    top1, top5, pred = evaluate_seen(er, ref_l, ev, val_l)
    eval_time = time.time() - t1
    os_m, os_s = one_shot(eu, un_l)
    thr, bal_tune, bal_test, (d_b, s_b) = no_match_threshold(eu, un_l)

    d = pd.DataFrame(dict(true=val_l, pred=pred))
    per = d.assign(ok=d.true == d.pred).groupby("true").ok.mean().sort_values()
    per.to_csv(out_dir / "per_subclass_accuracy.csv", header=["accuracy"])
    print("\nHardest subclasses (validation accuracy):")
    print(per.head(10).round(3).to_string())
    print("Most common confusions (true -> predicted):")
    for (t, q), c in Counter((t, q) for t, q in zip(d.true, d.pred) if t != q).most_common(10):
        print(f"  {t} -> {q}: {c}")

    log_df = pd.DataFrame(log)
    plot_curves(log_df, out_dir / "curves.png", show)
    plot_predictions(val_df, pred, out_dir / "predictions.png", show=show)
    plot_predictions(val_df, pred, out_dir / "errors.png", errors_only=True, show=show)
    plot_embeddings(eu, un_l, out_dir / "embeddings_unseen.png", show)
    plot_distance_hist(d_b, s_b, thr, out_dir / "distance_hist.png", show)

    results = dict(val_top1=top1, val_top5=top5, unseen_one_shot_acc=os_m, unseen_one_shot_std=os_s,
                   no_match_threshold=thr, threshold_balanced_acc_tuning_half=bal_tune,
                   threshold_balanced_acc_held_out_half=bal_test,
                   train_time_sec=round(train_time, 1), eval_time_sec=round(eval_time, 1),
                   history=log)
    (out_dir / "fsl_results.json").write_text(json.dumps(results, indent=2))
    print({k: v for k, v in results.items() if k != "history"})
    return results
