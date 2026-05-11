"""Interpretability tools: Grad-CAM and spatial-filter visualisation.

Grad-CAM (Selvaraju et al., 2017) highlights which positions in a convolutional
feature map were most important for a particular class prediction. For EEG /
EEGNet the feature map axis is (filters × 1 × time-after-pooling), so the CAM
becomes a 1-D temporal saliency curve per trial.

The depthwise spatial conv in EEGNet learns one spatial filter (over channels)
per temporal kernel. Plotting `|w|` as a (kernel x channel) heatmap shows which
electrodes the network leans on globally — a coarse but cheap channel-importance
view that complements the per-trial Grad-CAM.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .eegnet import EEGNet


def gradcam_temporal(model: EEGNet,
                     x: torch.Tensor,
                     target_class: int | None = None) -> np.ndarray:
    """Grad-CAM temporal saliency for a single trial.

    Args:
        model: trained EEGNet (in eval mode).
        x: tensor of shape (1, 1, n_channels, n_samples) or (1, C, T).
        target_class: which class to attribute. If None, uses the predicted class.

    Returns:
        A 1-D numpy array of length n_samples with non-negative saliency
        (upsampled from the feature-map time axis via linear interpolation).
    """
    model.eval()
    if x.dim() == 3:
        x = x.unsqueeze(1)
    x = x.clone().detach().requires_grad_(True)

    logits = model(x)
    if target_class is None:
        target_class = int(logits.argmax(1).item())

    model.zero_grad()
    score = logits[0, target_class]
    score.backward(retain_graph=False)

    fmap = model._last_feature_map           # (1, F2, 1, T')
    grads = fmap.grad                         # (1, F2, 1, T')
    if grads is None:
        raise RuntimeError("Grad-CAM: no gradients captured on feature map.")

    weights = grads.mean(dim=(2, 3), keepdim=True)  # GAP over spatial+time
    cam = (weights * fmap).sum(dim=1, keepdim=True)  # (1, 1, 1, T')
    cam = F.relu(cam)

    # Upsample back to input time length
    n_samples = x.shape[-1]
    cam = F.interpolate(cam.squeeze(2), size=n_samples,
                         mode="linear", align_corners=False)
    cam = cam.squeeze().detach().cpu().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


def spatial_filter_importance(model: EEGNet,
                              channel_names: list[str]) -> np.ndarray:
    """Aggregate channel importance from the depthwise spatial conv weights.

    Returns:
        (n_channels,) numpy array — L2 norm across all temporal kernels.
    """
    w = model.depthwise_conv.weight.detach().cpu().numpy()
    # Shape: (F1*D, 1, n_channels, 1)
    w = w[:, 0, :, 0]                              # (F1*D, n_channels)
    importance = np.linalg.norm(w, axis=0)         # (n_channels,)
    importance = importance / max(importance.max(), 1e-8)
    assert importance.shape[0] == len(channel_names)
    return importance
