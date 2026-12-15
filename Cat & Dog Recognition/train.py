import argparse, json, time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader

from model import build_model
from preprocessing import PetDataset, load_catdog_splits, setup_paths

HEAD_EPOCHS = 3
BATCH_SIZE = 32


def run_epoch(net, loader, loss_fn, device, optimizer=None, keep_backbone_fixed=False):
    learning = optimizer is not None
    net.train(learning and not keep_backbone_fixed)
    total_loss, correct, count = 0, 0, 0
    with torch.set_grad_enabled(learning):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = net(x)
            loss = loss_fn(out, y)
            if learning:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["original", "segmented"])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--data", help="dataset folder (default: ROOT in preprocessing.py)")
    p.add_argument("--out", help="output folder (default: OUT in preprocessing.py)")
    p.add_argument("--splits", help="splits.csv (default: OUT/splits.csv)")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                   help="training device (default: auto; prefers CUDA when available)")
    args = p.parse_args()
    if args.epochs < 1:
        p.error("--epochs must be at least 1")

    out = setup_paths(args.data, args.out)
    
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this Python environment cannot access it")
    device = "cuda" if args.device == "cuda" or (
        args.device == "auto" and torch.cuda.is_available()
    ) else "cpu"
    if device == "cuda":
        print(f"Using CUDA GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Using CPU")
    head_epochs = min(HEAD_EPOCHS, args.epochs - 1)

    # data
    train_rows, val_rows = load_catdog_splits(args.splits)
    classes = sorted({r["label"] for r in train_rows + val_rows}) # e.g. "cat/Abyssinian"
    train_loader = DataLoader(PetDataset(train_rows, classes, args.mode, train=True),
                              BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(PetDataset(val_rows, classes, args.mode, train=False),
                            BATCH_SIZE, num_workers=2)
    print(f"{device} | {len(classes)} breeds | {len(train_rows)} train | {len(val_rows)} val")

    # model
    net = build_model(len(classes)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    history, best_acc, start = [], 0, time.time()

    for epoch in range(args.epochs):
        head_only = epoch < head_epochs
        if epoch in (0, head_epochs): # a new phase starts
            for param in net.parameters():
                param.requires_grad = not head_only # freeze everything in phase 1
            for param in net.fc.parameters():
                param.requires_grad = True # the new last layer always learns
            learning_params = [q for q in net.parameters() if q.requires_grad]
            optimizer = torch.optim.Adam(learning_params, lr=1e-3 if head_only else 1e-4)
            print("Phase 1: only the last layer learns" if head_only
                  else "Phase 2: fine-tuning all layers")

        train_loss, train_acc = run_epoch(net, train_loader, loss_fn, device, optimizer, head_only)
        val_loss, val_acc = run_epoch(net, val_loader, loss_fn, device)
        history.append((train_loss, train_acc, val_loss, val_acc))
        print(f"epoch {epoch + 1:02d}/{args.epochs} | train loss {train_loss:.3f} acc {train_acc:.3f}"
              f" | val loss {val_loss:.3f} acc {val_acc:.3f}", flush=True)

        # keep the best model (only from phase 2, so it is always a fine-tuned model)
        if not head_only and val_acc > best_acc:
            best_acc = val_acc
            torch.save({"state": net.state_dict(), "classes": classes, "mode": args.mode},
                       out / f"best_{args.mode}.pt")

    # training curves + training time, for the report
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name, (i_train, i_val) in ((ax1, "Loss", (0, 2)), (ax2, "Accuracy", (1, 3))):
        ax.plot([h[i_train] for h in history], label="train")
        ax.plot([h[i_val] for h in history], label="validation")
        ax.set_title(f"{args.mode}: {name}")
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"curves_{args.mode}.png", dpi=150)
    with open(out / f"train_info_{args.mode}.json", "w", encoding="utf-8") as f:
        json.dump({"train_seconds": time.time() - start, "best_val_acc": best_acc,
                   "train_images": len(train_rows), "val_images": len(val_rows)}, f, indent=2)
    print(f"Best validation accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
