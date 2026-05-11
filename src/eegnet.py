"""EEGNet implementation in PyTorch.

Reference:
  Lawhern et al., "EEGNet: a compact convolutional neural network for EEG-based
  brain-computer interfaces", J. Neural Eng., 2018.
  https://arxiv.org/abs/1611.08024

The model has three blocks:
  1) Temporal convolution (learns frequency filters along the time axis).
  2) Depthwise spatial convolution (learns one spatial filter per temporal kernel).
  3) Separable convolution (temporal + pointwise) for compact mixing.

Hyperparameters follow the paper's "EEGNet-8,2" preset, which works well across
many BCI tasks including 4-class motor imagery.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Conv2dWithConstraint(nn.Conv2d):
    """Conv2d with a max-norm constraint on its weights (per output filter)."""

    def __init__(self, *args, max_norm: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm

    def forward(self, x):
        with torch.no_grad():
            w = self.weight.data
            norm = w.norm(2, dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
            desired = norm.clamp(max=self.max_norm)
            w *= desired / norm
        return super().forward(x)


class _LinearWithConstraint(nn.Linear):
    def __init__(self, *args, max_norm: float = 0.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_norm = max_norm

    def forward(self, x):
        with torch.no_grad():
            w = self.weight.data
            norm = w.norm(2, dim=1, keepdim=True).clamp(min=1e-8)
            desired = norm.clamp(max=self.max_norm)
            w *= desired / norm
        return super().forward(x)


class EEGNet(nn.Module):
    """EEGNet for motor-imagery classification.

    Input shape:  (batch, 1, n_channels, n_samples)
    Output shape: (batch, n_classes)
    """

    def __init__(self,
                 n_classes: int = 4,
                 n_channels: int = 22,
                 n_samples: int = 1000,   # 4 s @ 250 Hz
                 F1: int = 8,
                 D: int = 2,
                 F2: int = 16,
                 kernel_length: int = 64,  # ~250 ms at 250 Hz
                 dropout: float = 0.5):
        super().__init__()
        self.n_classes = n_classes
        self.n_channels = n_channels

        # Block 1: temporal conv + depthwise spatial conv
        self.temporal_conv = nn.Conv2d(
            1, F1, kernel_size=(1, kernel_length),
            padding=(0, kernel_length // 2), bias=False,
        )
        self.bn1 = nn.BatchNorm2d(F1)
        self.depthwise_conv = _Conv2dWithConstraint(
            F1, F1 * D, kernel_size=(n_channels, 1),
            groups=F1, bias=False, max_norm=1.0,
        )
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(dropout)

        # Block 2: separable conv (depthwise temporal + pointwise)
        self.sep_depthwise = nn.Conv2d(
            F1 * D, F1 * D, kernel_size=(1, 16),
            padding=(0, 8), groups=F1 * D, bias=False,
        )
        self.sep_pointwise = nn.Conv2d(F1 * D, F2, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(dropout)

        # Compute flat feature size with a dummy forward
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            flat = self._features(dummy).shape[1]
        self.classifier = _LinearWithConstraint(flat, n_classes, max_norm=0.25)

        # Hook target for Grad-CAM: feature map right before global pooling.
        self._last_feature_map: torch.Tensor | None = None

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.temporal_conv(x)
        x = self.bn1(x)
        x = self.depthwise_conv(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.drop1(x)

        x = self.sep_depthwise(x)
        x = self.sep_pointwise(x)
        x = self.bn3(x)
        x = F.elu(x)
        # Stash feature map for Grad-CAM (before final pool & dropout)
        self._last_feature_map = x
        if x.requires_grad:
            x.retain_grad()
        x = self.pool2(x)
        x = self.drop2(x)
        return x.flatten(start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:  # (B, C, T) -> (B, 1, C, T)
            x = x.unsqueeze(1)
        feats = self._features(x)
        return self.classifier(feats)
