"""Train the chest X-ray classifier.

Usage (GPU recommended, e.g. Google Colab):
    python -m xray_classifier.train --data-dir data

What it does
------------
1. Index data/train and data/test, remove exact duplicate images inside train
   and any train image that also appears in test.
2. Split train 85/15 into train/validation, stratified by class.
3. Stage 1: train only the new classifier head (backbone frozen).
4. Stage 2: fine-tune denseblock3-4 with a 10x lower learning rate, cosine
   schedule, class-weighted cross-entropy with label smoothing, mixed precision.
   Keep the epoch with the best validation macro-F1; stop after `patience`
   epochs without improvement.
5. Fit a temperature on validation logits so probabilities are calibrated.
6. Evaluate once on the untouched test set and save the checkpoint, metrics,
   per-image predictions and training history to models/.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from . import config as C
from .data import class_weights, make_loaders, remove_duplicates, scan_split, train_val_split
from .evaluate import collect, compute_metrics
from .model import XRayNet, fit_temperature, save_checkpoint, set_trainable


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_optimizer(groups, lr, weight_decay=1e-4):
    return torch.optim.AdamW([{"params": g["params"], "lr": lr * g["lr_mult"]} for g in groups],
                             weight_decay=weight_decay)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    train = optimizer is not None
    model.train(train)
    total, loss_sum, preds, targets = 0, 0.0, [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train), torch.autocast(device_type=device, enabled=scaler is not None):
            logits = model(x)
            loss = criterion(logits, y)
        if train:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
        loss_sum += loss.item() * len(y)
        total += len(y)
        preds.append(logits.argmax(1).cpu())
        targets.append(y.cpu())
    p, t = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    return loss_sum / total, float((p == t).mean()), float(f1_score(t, p, average="macro"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--head-epochs", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=25, help="maximum fine-tuning epochs")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="images per class per split (smoke tests)")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (offline tests only)")
    args = ap.parse_args()

    seed_everything(C.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    train_all, test = scan_split(f"{args.data_dir}/train"), scan_split(f"{args.data_dir}/test")
    if args.limit:
        pick = lambda d: d.groupby("label").head(args.limit).reset_index(drop=True)  # noqa: E731
        train_all, test = pick(train_all), pick(test)
    train_all, dedupe = remove_duplicates(train_all, test)
    train_df, val_df = train_val_split(train_all)
    print(f"device={device} | train {len(train_df)} | val {len(val_df)} | test {len(test)} | {dedupe}")
    print("train class counts:", train_df["label"].value_counts().to_dict())

    train_loader, val_loader, test_loader = make_loaders(train_df, val_df, test, args.batch_size, args.num_workers)
    model = XRayNet(pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_df["label_idx"].to_numpy()).to(device),
                                    label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None
    history = []

    # Stage 1: head only
    opt = make_optimizer(set_trainable(model, "head"), lr=1e-3)
    for ep in range(1, args.head_epochs + 1):
        tr = run_epoch(model, train_loader, criterion, device, opt, scaler)
        va = run_epoch(model, val_loader, criterion, device)
        history.append({"stage": "head", "epoch": ep, "train_loss": tr[0], "train_acc": tr[1], "train_f1": tr[2],
                        "val_loss": va[0], "val_acc": va[1], "val_f1": va[2]})
        print(f"[head {ep}] train loss {tr[0]:.4f} f1 {tr[2]:.3f} | val loss {va[0]:.4f} f1 {va[2]:.3f}")

    # Stage 2: fine-tune with early stopping on validation macro-F1
    opt = make_optimizer(set_trainable(model, "finetune"), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    best_f1, best_state, best_epoch, waited = -1.0, None, 0, 0
    for ep in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, criterion, device, opt, scaler)
        va = run_epoch(model, val_loader, criterion, device)
        sched.step()
        history.append({"stage": "finetune", "epoch": ep, "train_loss": tr[0], "train_acc": tr[1], "train_f1": tr[2],
                        "val_loss": va[0], "val_acc": va[1], "val_f1": va[2]})
        improved = va[2] > best_f1 + 1e-4
        if improved:
            # deepcopy matters: state_dict() returns live references that keep changing.
            best_f1, best_state, best_epoch, waited = va[2], copy.deepcopy(model.state_dict()), ep, 0
        else:
            waited += 1
        print(f"[finetune {ep}] train loss {tr[0]:.4f} f1 {tr[2]:.3f} | val loss {va[0]:.4f} "
              f"f1 {va[2]:.3f}{'  *best' if improved else ''}")
        if waited >= args.patience:
            print(f"Early stopping: no improvement for {args.patience} epochs.")
            break
    model.load_state_dict(best_state)

    # Calibration on validation, then a single evaluation on test
    val_logits, val_labels = collect(model, val_loader, device)
    temperature = fit_temperature(val_logits, val_labels)
    test_logits, test_labels = collect(model, test_loader, device)
    probs = torch.softmax(test_logits / temperature, 1).numpy()
    metrics = compute_metrics(test_labels.numpy(), probs)
    val_metrics = compute_metrics(val_labels.numpy(), torch.softmax(val_logits / temperature, 1).numpy())

    C.MODELS_DIR.mkdir(exist_ok=True)
    save_checkpoint(C.CHECKPOINT_PATH, model, temperature,
                    {"best_epoch": best_epoch, "best_val_macro_f1": best_f1})
    pd.DataFrame(history).to_csv(C.HISTORY_PATH, index=False)
    pd.DataFrame(probs, columns=[f"p_{c}" for c in C.CLASSES]).assign(
        image=test["path"].map(lambda p: "/".join(p.replace("\\", "/").split("/")[-2:])),
        label=test["label"].values, predicted=[C.CLASSES[i] for i in probs.argmax(1)],
    ).to_csv(C.PREDICTIONS_PATH, index=False)
    summary = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": device, "minutes": round((time.time() - t0) / 60, 1),
        "data": {"train": len(train_df), "val": len(val_df), "test": len(test),
                 "train_class_counts": train_df["label"].value_counts().to_dict(),
                 "test_class_counts": test["label"].value_counts().to_dict(), **dedupe},
        "config": {k: v for k, v in vars(args).items() if k != "data_dir"},
        "best_epoch": best_epoch, "temperature": temperature,
        "validation": {k: val_metrics[k] for k in ("accuracy", "macro_f1", "macro_auc_ovr")},
        "test": metrics,
        "smoke_test": bool(args.limit or args.no_pretrained),
    }
    with open(C.METRICS_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: metrics[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "macro_auc_ovr")}, indent=2))
    print(f"Saved {C.CHECKPOINT_PATH.relative_to(C.ROOT)} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
