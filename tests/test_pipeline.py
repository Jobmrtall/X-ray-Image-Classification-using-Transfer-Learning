"""Fast tests that need no dataset, GPU or internet (random weights, synthetic images)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xray_classifier import config as C  # noqa: E402
from xray_classifier.data import (class_weights, eval_transform, remove_duplicates, scan_split,  # noqa: E402
                                  train_transform)
from xray_classifier.evaluate import compute_metrics  # noqa: E402
from xray_classifier.model import (XRayNet, fit_temperature, grad_cam, load_checkpoint,  # noqa: E402
                                   save_checkpoint, set_trainable)


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(0)
    for split in ("train", "test"):
        for k, cls in enumerate(C.CLASSES):
            d = tmp_path / split / cls
            d.mkdir(parents=True)
            for i in range(4):
                Image.fromarray(rng.integers(0, 255, (64, 64), dtype=np.uint8)).save(d / f"{i}.png")
    # same bytes in train and test -> must be removed from train
    (tmp_path / "train" / "NORMAL" / "dup.png").write_bytes((tmp_path / "test" / "NORMAL" / "0.png").read_bytes())
    return tmp_path


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return XRayNet(pretrained=False).eval()


def test_scan_and_dedupe(dataset):
    train, test = scan_split(dataset / "train"), scan_split(dataset / "test")
    assert len(train) == 13 and len(test) == 12
    clean, report = remove_duplicates(train, test)
    assert report["train_test_overlap_removed"] == 1
    assert len(clean) == 12


def test_transforms_match_xrv_range(dataset):
    img = Image.open(next((dataset / "train" / "NORMAL").glob("*.png"))).convert("L")
    for t in (eval_transform(), train_transform()):
        x = t(img)
        assert x.shape == (1, C.IMAGE_SIZE, C.IMAGE_SIZE)
        assert x.min() >= -C.XRV_MAX - 1e-3 and x.max() <= C.XRV_MAX + 1e-3


def test_class_weights_favour_rare_class():
    w = class_weights(np.array([0] * 10 + [1] * 30 + [2] * 60))
    assert w[0] > w[1] > w[2]
    assert torch.isclose(w.mean(), torch.tensor(1.0))


def test_forward_and_freezing(model):
    out = model(torch.zeros(2, 1, C.IMAGE_SIZE, C.IMAGE_SIZE))
    assert out.shape == (2, len(C.CLASSES))
    head = sum(p.numel() for g in set_trainable(model, "head") for p in g["params"])
    ft = sum(p.numel() for g in set_trainable(model, "finetune") for p in g["params"])
    assert 0 < head < ft < sum(p.numel() for p in model.parameters())


def test_grad_cam(model):
    cam, idx = grad_cam(model, torch.randn(1, 1, C.IMAGE_SIZE, C.IMAGE_SIZE) * 500)
    assert cam.shape == (C.IMAGE_SIZE, C.IMAGE_SIZE)
    assert 0 <= cam.min() and cam.max() <= 1 and idx in range(len(C.CLASSES))


def test_temperature_reduces_overconfidence():
    torch.manual_seed(0)
    labels = torch.randint(0, 3, (300,))
    logits = torch.randn(300, 3) * 8  # random and very confident
    assert fit_temperature(logits, labels) > 1.0


def test_checkpoint_roundtrip(model, tmp_path):
    path = tmp_path / "m.pt"
    save_checkpoint(path, model, 1.7)
    loaded, ckpt = load_checkpoint(path)
    x = torch.randn(1, 1, C.IMAGE_SIZE, C.IMAGE_SIZE)
    assert ckpt["temperature"] == pytest.approx(1.7)
    assert torch.allclose(model(x), loaded(x), atol=1e-5)


def test_metrics():
    y = np.array([0, 1, 2, 2])
    probs = np.eye(3)[[0, 1, 2, 1]]
    m = compute_metrics(y, probs)
    assert m["accuracy"] == 0.75
    assert m["confusion_matrix"][2] == [0, 1, 1]
    assert m["per_class"]["COVID19"]["sensitivity"] == 1.0
