"""Grad-CAM explanations for the DenseNet121 model."""
from __future__ import annotations

import cv2
import numpy as np
import torch

from .model import get_device


def compute_heatmap(model: torch.nn.Module, tensor: torch.Tensor, finding: str) -> np.ndarray:
    """Grad-CAM map for one finding.

    Returns a float32 array [H, W] scaled to [0, 1]. Gradients are taken with
    respect to the final spatial feature map, for the selected pathology only.
    """
    if finding not in model.pathologies:
        raise ValueError(f"Unknown finding: {finding}")
    idx = model.pathologies.index(finding)
    if tensor.ndim != 3 or tensor.shape[0] != 1:
        raise ValueError("Grad-CAM expects a single-channel [1, H, W] model input.")

    target_layer = model.features[-1]
    activations: list[torch.Tensor] = []
    handle = target_layer.register_forward_hook(
        lambda _module, _inputs, output: activations.append(output)
    )
    try:
        model.eval()
        x = tensor.unsqueeze(0).to(get_device())
        with torch.enable_grad():
            output = model(x)
            if output.ndim != 2 or idx >= output.shape[1]:
                raise RuntimeError("The model output does not contain the selected finding.")
            if not activations:
                raise RuntimeError("The Grad-CAM feature layer did not run.")
            activation = activations[-1]
            gradients = torch.autograd.grad(
                output[0, idx], activation, retain_graph=False, create_graph=False
            )[0]

        # Standard Grad-CAM: spatially average gradients into channel weights,
        # combine with feature activations, then keep positive contributions.
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(
            cam, size=tensor.shape[-2:], mode="bilinear", align_corners=False
        )[0, 0]
        cam = cam.detach().float().cpu().numpy()
    finally:
        handle.remove()

    if not np.isfinite(cam).all():
        raise RuntimeError("Grad-CAM produced non-finite values.")
    peak = float(cam.max()) if cam.size else 0.0
    if peak <= 0.0:
        return np.zeros(tuple(tensor.shape[-2:]), dtype=np.float32)
    return np.clip(cam / peak, 0.0, 1.0).astype(np.float32)


def has_signal(heat: np.ndarray, eps: float = 1e-3) -> bool:
    """False when Grad-CAM found no region that pushed the score up.

    This is normal for low-scoring findings: Grad-CAM applies a ReLU, so a
    finding with no positively contributing regions yields an all-zero map.
    """
    return bool(heat.size and np.isfinite(heat).all() and float(heat.max()) > eps)


def overlay(gray_u8: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a JET heatmap over grayscale, leaving zero-signal pixels untouched."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    gray = np.asarray(gray_u8, dtype=np.uint8)
    values = np.asarray(heat, dtype=np.float32)
    if gray.ndim != 2 or values.ndim != 2:
        raise ValueError("Overlay expects 2D grayscale image and heatmap arrays.")
    if values.shape != gray.shape:
        values = cv2.resize(values, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).clip(0.0, 1.0)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32)
    colour = cv2.applyColorMap((values * 255).astype(np.uint8), cv2.COLORMAP_JET)
    colour = cv2.cvtColor(colour, cv2.COLOR_BGR2RGB)
    strength = (values * alpha)[..., None]
    return np.clip(base * (1.0 - strength) + colour.astype(np.float32) * strength, 0, 255).astype(np.uint8)
