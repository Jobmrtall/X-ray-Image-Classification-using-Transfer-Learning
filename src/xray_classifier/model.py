"""Model definition, checkpoints, prediction and Grad-CAM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchxrayvision as xrv

from . import config as C


class XRayNet(nn.Module):
    """DenseNet-121 pretrained on chest X-rays (torchxrayvision) with a new 3-class head."""

    def __init__(self, num_classes: int = len(C.CLASSES), pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        backbone = xrv.models.DenseNet(weights=C.PRETRAINED_WEIGHTS if pretrained else None)
        self.features = backbone.features  # conv0 ... denseblock4, norm5
        in_features = backbone.classifier.in_features
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fmap = F.relu(self.features(x))
        pooled = F.adaptive_avg_pool2d(fmap, 1).flatten(1)
        return self.head(pooled)


def set_trainable(model: XRayNet, stage: str) -> list[dict]:
    """Freeze layers for a training stage and return optimizer parameter groups.

    stage "head":     only the new classifier trains.
    stage "finetune": denseblock3, denseblock4 and norm5 also train, with a
                      10x smaller learning-rate multiplier than the head.
    """
    for p in model.parameters():
        p.requires_grad = False
    for p in model.head.parameters():
        p.requires_grad = True
    groups = [{"params": list(model.head.parameters()), "lr_mult": 1.0}]
    if stage == "finetune":
        backbone = []
        for name, p in model.features.named_parameters():
            if name.startswith(("denseblock3", "transition3", "denseblock4", "norm5")):
                p.requires_grad = True
                backbone.append(p)
        groups.append({"params": backbone, "lr_mult": 0.1})
    elif stage != "head":
        raise ValueError(stage)
    return groups


def save_checkpoint(path: Path, model: XRayNet, temperature: float, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": C.CLASSES, "image_size": C.IMAGE_SIZE,
                "temperature": float(temperature), **(extra or {})}, path)


def load_checkpoint(path: Path = C.CHECKPOINT_PATH, device: str = "cpu") -> tuple[XRayNet, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = XRayNet(num_classes=len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    return model, ckpt


@torch.no_grad()
def predict_proba(model: XRayNet, batch: torch.Tensor, temperature: float = 1.0) -> np.ndarray:
    model.eval()
    return F.softmax(model(batch) / temperature, dim=1).cpu().numpy()


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Temperature scaling (Guo et al., 2017): one scalar fitted on validation logits
    so predicted probabilities better match observed accuracy."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(0.05, 20).item())


def grad_cam(model: XRayNet, image: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
    """Grad-CAM heat map (Selvaraju et al., 2017) over the last DenseNet feature map.

    image: tensor of shape [1, 1, H, W], already preprocessed.
    Returns (heat map in [0, 1] resized to H x W, class index explained).
    """
    model.eval()
    store = {}

    def hook(_module, _inp, out):
        out.retain_grad()
        store["fmap"] = out

    handle = model.features.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            logits = model(image.requires_grad_(True))
            idx = int(logits.argmax(1)) if class_idx is None else class_idx
            model.zero_grad()
            logits[0, idx].backward()
    finally:
        handle.remove()
    fmap, grads = store["fmap"][0], store["fmap"].grad[0]
    weights = grads.mean(dim=(1, 2))
    cam = F.relu((weights[:, None, None] * fmap).sum(0))
    cam = F.interpolate(cam[None, None], size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy(), idx
