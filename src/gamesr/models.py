"""ESPCN generator (3- or 4-channel input) and PatchGAN discriminator.

Owner: @ishakturk · Tracking issue: #7 (ESPCN), #9 (discriminator)

ESPCN (Shi et al., CVPR 2016) runs every convolution at LR resolution and upsamples only at the
end with a sub-pixel convolution (PixelShuffle)::

    x (N, C_in, H, W)
      -> conv5x5(C_in -> 64) -> tanh
      -> conv3x3(64 -> 32)   -> tanh
      -> conv3x3(32 -> 3·r²)
      -> PixelShuffle(r)     -> y (N, 3, r·H, r·W)

``C_in`` is 3 for RGB and 4 for RGB + log-normalised depth (``gamesr.data.network_input``).
The output is not clamped during training; :meth:`ESPCN.upscale` clamps to [0, 1] for inference.

The discriminator of the adversarial fine-tuning (#9) is a small PatchGAN (Isola et al. 2017)
on HR RGB images, with spectral normalisation (Miyato et al. 2018) instead of batch norm::

    y (N, 3, H, W)
      -> conv4x4/2(3 -> 64)    -> LeakyReLU(0.2)
      -> conv4x4/2(64 -> 128)  -> LeakyReLU(0.2)
      -> conv4x4/2(128 -> 256) -> LeakyReLU(0.2)
      -> conv3x3(256 -> 1)     -> logits (N, 1, ~H/8, ~W/8)

Each logit judges one 38×38 HR patch as real or generated, i.e. local texture, which is
where ×2 super-resolution differs from the ground truth. It sees only the HR image (no LR or
depth input), so the same discriminator serves RGB and RGB-D generators.
"""

from __future__ import annotations

import torch
from torch import nn

from .utils import SCALE

INPUTS = {"rgb": 3, "rgbd": 4}
ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU}


class ESPCN(nn.Module):
    def __init__(self, in_channels: int = 3, scale: int = SCALE, out_channels: int = 3,
                 features: tuple[int, int] = (64, 32), kernels: tuple[int, int, int] = (5, 3, 3),
                 activation: str = "tanh"):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}, got {activation!r}")
        self.in_channels, self.out_channels, self.scale = in_channels, out_channels, scale
        widths = (in_channels, *features, out_channels * scale ** 2)
        layers: list[nn.Module] = []
        for i, k in enumerate(kernels):
            layers.append(nn.Conv2d(widths[i], widths[i + 1], k, padding=k // 2))
            if i < len(kernels) - 1:
                layers.append(ACTIVATIONS[activation]())
        self.body = nn.Sequential(*layers)
        self.shuffle = nn.PixelShuffle(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} input channels, got {x.shape[1]}")
        return self.shuffle(self.body(x))

    @torch.no_grad()
    def upscale(self, x: torch.Tensor) -> torch.Tensor:
        """Inference: forward pass clamped to the valid image range [0, 1]."""
        return self(x).clamp_(0.0, 1.0)


def build_espcn(inputs: str = "rgb", **kwargs) -> ESPCN:
    """``inputs`` is ``"rgb"`` (3 channels) or ``"rgbd"`` (RGB + log depth, 4 channels)."""
    if inputs not in INPUTS:
        raise ValueError(f"inputs must be one of {sorted(INPUTS)}, got {inputs!r}")
    return ESPCN(in_channels=INPUTS[inputs], **kwargs)


class PatchDiscriminator(nn.Module):
    """PatchGAN on HR RGB images; returns one real/fake logit per receptive field."""

    def __init__(self, in_channels: int = 3, widths: tuple[int, ...] = (64, 128, 256),
                 spectral_norm: bool = True):
        super().__init__()
        norm = nn.utils.parametrizations.spectral_norm if spectral_norm else (lambda m: m)
        layers: list[nn.Module] = []
        c = in_channels
        for w in widths:
            layers += [norm(nn.Conv2d(c, w, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True)]
            c = w
        layers.append(norm(nn.Conv2d(c, 1, 3, padding=1)))
        self.body = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)

    @property
    def receptive_field(self) -> int:
        rf = 1
        for m in reversed(self.body):
            if isinstance(m, nn.Conv2d):
                rf = (rf - 1) * m.stride[0] + m.kernel_size[0]
        return rf


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_model(path, device: str | torch.device = "cpu") -> tuple[ESPCN, dict]:
    """Rebuild a trained ESPCN from a checkpoint written by ``gamesr.train`` (``best.pt`` or a
    committed ``checkpoints/<method>/seed<k>.pt``). Returns the model in eval mode and the
    checkpoint metadata (``method``, ``seed``, ``iteration``, ``val_psnr_y``, ``config``)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_espcn(**ckpt["config"]["model"]).to(device).eval()
    model.load_state_dict(ckpt["model"])
    return model, {k: v for k, v in ckpt.items() if k != "model"}
