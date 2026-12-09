"""L1, VGG perceptual and adversarial losses.

Owner: @ishakturk · Tracking issue: #7 (L1), #8 (VGG), #9 (adversarial)

A training run combines terms with fixed weights from its config, e.g. ``loss: {l1: 1.0}``:

    L = Σ_k w_k · L_k(ŷ, y)

    L1(ŷ, y) = 1 / (3·H·W) · Σ_{c,i,j} |ŷ_cij − y_cij|      (mean absolute error)
"""

from __future__ import annotations

import torch
from torch import nn


class L1Loss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (pred - target).abs().mean()


TERMS = {"l1": L1Loss}


class CompositeLoss(nn.Module):
    """Weighted sum of loss terms.

    ``forward`` returns the total and every unweighted term, detached (tensors, so logging does
    not force a GPU sync every iteration).
    """

    def __init__(self, weights: dict[str, float]):
        super().__init__()
        unknown = set(weights) - set(TERMS)
        if unknown or not weights:
            raise ValueError(f"loss terms must be a non-empty subset of {sorted(TERMS)}, got {sorted(weights)}")
        self.weights = {k: float(w) for k, w in weights.items()}
        self.terms = nn.ModuleDict({k: TERMS[k]() for k in weights})

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        parts = {k: term(pred, target) for k, term in self.terms.items()}
        total = sum(self.weights[k] * v for k, v in parts.items())
        return total, {k: v.detach() for k, v in parts.items()}
