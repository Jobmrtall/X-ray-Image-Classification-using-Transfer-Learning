"""Dataset indexing, duplicate checks, transforms and data loaders.

Expected layout (Kaggle "Chest X-ray (Covid-19 & Pneumonia)"):

    data/
      train/COVID19/*.jpg  train/NORMAL/*.jpg  train/PNEUMONIA/*.jpg
      test/COVID19/*.jpg   test/NORMAL/*.jpg   test/PNEUMONIA/*.jpg
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from . import config as C


# ---------------------------------------------------------------- indexing
def scan_split(split_dir: str | Path) -> pd.DataFrame:
    """List every image under split_dir/<CLASS>/ with its label."""
    split_dir = Path(split_dir)
    rows = []
    for idx, cls in enumerate(C.CLASSES):
        for path in sorted((split_dir / cls).rglob("*")):
            if path.suffix.lower() in C.IMAGE_EXTENSIONS:
                rows.append({"path": str(path), "label": cls, "label_idx": idx})
    if not rows:
        raise FileNotFoundError(f"No images found under {split_dir}/{{{','.join(C.CLASSES)}}}")
    return pd.DataFrame(rows)


def file_hash(path: str) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def remove_duplicates(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop exact duplicate files inside train and any train file that also appears in test.

    The test set is never modified. Duplicates across splits inflate test scores,
    and public chest X-ray collections often contain them.
    """
    train = train.assign(md5=train["path"].map(file_hash))
    test_hashes = set(test["path"].map(file_hash))
    before = len(train)
    train = train.drop_duplicates("md5")
    within = before - len(train)
    overlap = train["md5"].isin(test_hashes)
    report = {"train_internal_duplicates_removed": int(within),
              "train_test_overlap_removed": int(overlap.sum())}
    return train.loc[~overlap].drop(columns="md5").reset_index(drop=True), report


def train_val_split(df: pd.DataFrame, val_size: float = 0.15, seed: int = C.SEED):
    tr, va = train_test_split(df, test_size=val_size, stratify=df["label_idx"], random_state=seed)
    return tr.reset_index(drop=True), va.reset_index(drop=True)


# ---------------------------------------------------------------- transforms
class ToXRV:
    """Tensor in [0, 1] -> torchxrayvision range [-1024, 1024]."""

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        return (t * 2.0 - 1.0) * C.XRV_MAX


def eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((C.IMAGE_SIZE, C.IMAGE_SIZE)),
        transforms.ToTensor(),
        ToXRV(),
    ])


def train_transform() -> transforms.Compose:
    """The same augmentation for every class.

    The original notebook blurred and jittered only COVID-19 images. That gives
    the network a shortcut (blur means COVID) that does not exist at test time.
    Horizontal flips are also left out: they move the heart to the wrong side,
    which never happens in a real chest film.
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(C.IMAGE_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        ToXRV(),
    ])


def load_grayscale(path_or_file) -> Image.Image:
    return Image.open(path_or_file).convert("L")


class XRayDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["path"].tolist()
        self.labels = df["label_idx"].to_numpy()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(load_grayscale(self.paths[i])), int(self.labels[i])


def class_weights(labels: np.ndarray) -> torch.Tensor:
    """Inverse-frequency weights, normalised to mean 1."""
    counts = np.bincount(labels, minlength=len(C.CLASSES)).astype(float)
    w = counts.sum() / (len(C.CLASSES) * counts)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def make_loaders(train_df, val_df, test_df, batch_size=32, num_workers=2):
    pin = torch.cuda.is_available()
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin)
    return (
        DataLoader(XRayDataset(train_df, train_transform()), shuffle=True, drop_last=True, **kw),
        DataLoader(XRayDataset(val_df, eval_transform()), shuffle=False, **kw),
        DataLoader(XRayDataset(test_df, eval_transform()), shuffle=False, **kw),
    )
