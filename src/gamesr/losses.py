"""L1, VGG perceptual and adversarial losses.

Owner: @ishakturk · Tracking issue: #7 (L1), #8 (VGG), #9 (adversarial)

A training run combines terms with fixed weights from its config, e.g.
``loss: {l1: 1.0, vgg: 0.1}`` gives L = L1 + 0.1·L_VGG:

    L = Σ_k w_k · L_k(ŷ, y)

    L1(ŷ, y)    = 1 / (3·H·W) · Σ_{c,i,j} |ŷ_cij − y_cij|
    L_VGG(ŷ, y) = 1 / (C_l·H_l·W_l) · Σ |φ_l(N(ŷ)) − φ_l(N(y))|

φ_l is the frozen ImageNet VGG19 feature map at layer l (default ``conv5_4`` before its ReLU,
as in ESRGAN, Wang et al. 2018), with C_l·H_l·W_l its size, and N the ImageNet normalisation
(x − μ) / σ. Per-term options come from the config's ``loss_options``, e.g.
``loss_options: {vgg: {layer: conv5_4, distance: l1, amp: true}}``; ``amp`` runs the VGG
features in bfloat16 on the GPU (tensor cores), the distance itself stays in float32.

Adversarial fine-tuning (#9) adds ``adv: λ_adv`` to the loss with a PatchGAN discriminator D
(``gamesr.models.PatchDiscriminator``, logits D(·), σ the sigmoid) in the non-saturating
formulation of Goodfellow et al. (2014), averaged over the patch logits:

    L_D   = −E[log σ(D(y))] − E[log(1 − σ(D(ŷ)))]
    L_adv = −E[log σ(D(ŷ))]
    L_G   = L1(ŷ, y) + λ_adv · L_adv

The ``adv`` term is not part of :class:`CompositeLoss`: it needs the discriminator, so
``gamesr.train`` adds it (:func:`generator_adv_loss`, :func:`discriminator_loss`).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class L1Loss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (pred - target).abs().mean()


def vgg19_layer_names(features: nn.Sequential) -> list[str]:
    """Names of ``torchvision`` VGG19 ``features`` modules: conv1_1, relu1_1, ..., pool5."""
    names, block, conv = [], 1, 0
    for module in features:
        if isinstance(module, nn.Conv2d):
            conv += 1
            names.append(f"conv{block}_{conv}")
        elif isinstance(module, nn.ReLU):
            names.append(f"relu{block}_{conv}")
        else:
            names.append(f"pool{block}")
            block, conv = block + 1, 0
    return names


class VGGLoss(nn.Module):
    """Feature distance in a frozen VGG19 (always in eval mode, never trained).

    ``weights=None`` builds a randomly initialised VGG19 (unit tests, no download).
    """

    def __init__(self, layer: str = "conv5_4", distance: str = "l1", weights: str | None = "IMAGENET1K_V1",
                 amp: bool = False):
        super().__init__()
        from torchvision.models import vgg19

        if distance not in ("l1", "l2"):
            raise ValueError(f"distance must be 'l1' or 'l2', got {distance!r}")
        features = vgg19(weights=weights).features
        names = vgg19_layer_names(features)
        if layer not in names:
            raise ValueError(f"unknown VGG19 layer {layer!r}; choose one of {names}")
        self.layer, self.distance, self.amp = layer, distance, amp
        self.features = features[: names.index(layer) + 1].eval()
        for p in self.features.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        self.features.eval()  # frozen feature extractor: no mode switch with the generator
        return self

    def extract(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and x.is_cuda):
            features = self.features((x - self.mean) / self.std)
        return features.float()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        f_pred = self.extract(pred)
        with torch.no_grad():
            f_target = self.extract(target)
        diff = f_pred - f_target
        return diff.abs().mean() if self.distance == "l1" else diff.pow(2).mean()


TERMS = {"l1": L1Loss, "vgg": VGGLoss}
ADVERSARIAL = "adv"  # loss key of the adversarial term, handled by gamesr.train


def generator_adv_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    """Non-saturating generator loss −E[log σ(D(ŷ))]."""
    return F.binary_cross_entropy_with_logits(fake_logits, torch.ones_like(fake_logits))


def discriminator_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    """−E[log σ(D(y))] − E[log(1 − σ(D(ŷ)))]."""
    return (F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits))
            + F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits)))


class CompositeLoss(nn.Module):
    """Weighted sum of loss terms.

    ``forward`` returns the total and every unweighted term, detached (tensors, so logging does
    not force a GPU sync every iteration).
    """

    def __init__(self, weights: dict[str, float], options: dict[str, dict] | None = None):
        super().__init__()
        unknown = set(weights) - set(TERMS)
        if unknown or not weights:
            raise ValueError(f"loss terms must be a non-empty subset of {sorted(TERMS)}, got {sorted(weights)}")
        options = options or {}
        self.weights = {k: float(w) for k, w in weights.items()}
        self.terms = nn.ModuleDict({k: TERMS[k](**options.get(k, {})) for k in weights})

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        parts = {k: term(pred, target) for k, term in self.terms.items()}
        total = sum(self.weights[k] * v for k, v in parts.items())
        return total, {k: v.detach() for k, v in parts.items()}
