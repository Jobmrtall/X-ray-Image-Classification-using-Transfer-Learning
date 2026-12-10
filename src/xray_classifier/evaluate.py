"""Evaluation metrics, and a command to evaluate a saved checkpoint.

Usage:
    python -m xray_classifier.evaluate --data-dir data
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader

from . import config as C
from .data import XRayDataset, eval_transform, scan_split


def bootstrap_ci(y_true, y_pred, metric, n: int = 1000, seed: int = C.SEED) -> list[float]:
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    stats = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        stats.append(metric(y_true[i], y_pred[i]))
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    y_true = np.asarray(y_true)
    y_pred = probs.argmax(1)
    labels = list(range(len(C.CLASSES)))
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = {}
    curves = {}
    for k, cls in enumerate(C.CLASSES):
        tn = cm.sum() - cm[k].sum() - cm[:, k].sum() + cm[k, k]
        fp = cm[:, k].sum() - cm[k, k]
        y_bin = (y_true == k).astype(int)
        auc = roc_auc_score(y_bin, probs[:, k]) if 0 < y_bin.sum() < len(y_bin) else float("nan")
        per_class[cls] = {"precision": float(prec[k]), "sensitivity": float(rec[k]),
                          "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
                          "f1": float(f1[k]), "auc": float(auc), "support": int(sup[k])}
        if 0 < y_bin.sum() < len(y_bin):
            fpr, tpr, _ = roc_curve(y_bin, probs[:, k])
            step = max(1, len(fpr) // 200)
            curves[cls] = {"fpr": fpr[::step].round(4).tolist(), "tpr": tpr[::step].round(4).tolist()}
    macro_f1 = lambda a, b: f1_score(a, b, average="macro", labels=labels, zero_division=0)  # noqa: E731
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "accuracy_95ci": bootstrap_ci(y_true, y_pred, accuracy_score),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(macro_f1(y_true, y_pred)),
        "macro_f1_95ci": bootstrap_ci(y_true, y_pred, macro_f1),
        "macro_auc_ovr": float(np.nanmean([v["auc"] for v in per_class.values()])),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "roc_curves": curves,
    }


@torch.no_grad()
def collect(model, loader, device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).float().cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def main() -> None:
    from .model import load_checkpoint

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_checkpoint(C.CHECKPOINT_PATH, device)
    test = scan_split(f"{args.data_dir}/test")
    loader = DataLoader(XRayDataset(test, eval_transform()), batch_size=args.batch_size)
    logits, labels = collect(model, loader, device)
    probs = torch.softmax(logits / ckpt["temperature"], 1).numpy()
    m = compute_metrics(labels.numpy(), probs)
    print(json.dumps({k: v for k, v in m.items() if k not in ("roc_curves",)}, indent=2))
    pd.DataFrame(probs, columns=[f"p_{c}" for c in C.CLASSES]).assign(
        path=test["path"], label=test["label"], predicted=[C.CLASSES[i] for i in probs.argmax(1)]
    ).to_csv(C.PREDICTIONS_PATH, index=False)


if __name__ == "__main__":
    main()
