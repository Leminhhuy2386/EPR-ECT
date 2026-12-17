"""Compact multitask CNN, an exact port of the legacy `ImprovedMultimodelNet`
(`domain_adaptation/cnn/models.py`, heads without BatchNorm, sigmoid regression head).

Optionally predicts one (W, L, D) per class (`per_class_regression=True`), used by the
expected-residual physics loss; the head then outputs (B, 5, 3) and `select_wld` picks the
predicted class.
"""

from __future__ import annotations

import torch
import torch.nn as nn

Tensor = torch.Tensor


class MultitaskCNN(nn.Module):
    def __init__(self, num_shapes: int = 5, in_ch: int = 2, latent_dim: int = 128,
                 per_class_regression: bool = False):
        super().__init__()
        self.num_shapes = num_shapes
        self.per_class_regression = per_class_regression
        # Kendall et al. (2018) homoscedastic uncertainty weights: classification, W, L, D.
        self.log_var = nn.Parameter(torch.zeros(4))
        self.backbone = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.BatchNorm2d(32), nn.SiLU(), nn.MaxPool2d(2), nn.Dropout(0.05),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.SiLU(), nn.MaxPool2d(2), nn.Dropout(0.05),
            nn.Conv2d(64, latent_dim, 3, padding=1), nn.BatchNorm2d(latent_dim), nn.SiLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Linear(latent_dim, 64), nn.SiLU(), nn.Dropout(0.1), nn.Linear(64, num_shapes))
        n_out = 3 * num_shapes if per_class_regression else 3
        self.regressor = nn.Sequential(nn.Linear(latent_dim, 64), nn.SiLU(), nn.Dropout(0.1), nn.Linear(64, n_out),
                                       nn.Sigmoid())

    def features(self, x: Tensor) -> Tensor:
        return self.backbone(x).flatten(1)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Returns logits (B, C) and normalised sizes (B, 3) or (B, C, 3) in (0, 1)."""
        f = self.features(x)
        reg = self.regressor(f)
        if self.per_class_regression:
            reg = reg.view(-1, self.num_shapes, 3)
        return self.classifier(f), reg

    @staticmethod
    def select_wld(reg: Tensor, cls: Tensor) -> Tensor:
        """(B, C, 3) per-class sizes -> (B, 3) for the given classes; (B, 3) passes through."""
        if reg.ndim == 2:
            return reg
        return reg.gather(1, cls[:, None, None].expand(-1, 1, 3))[:, 0]


def build_model(name: str = "cnn", **kw) -> nn.Module:
    if name == "cnn":
        return MultitaskCNN(**kw)
    raise KeyError(f"unknown model {name!r}")
