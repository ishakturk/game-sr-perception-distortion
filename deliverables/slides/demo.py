"""Live demo of the talk (#17): one Town05 frame upscaled by Bicubic, L1, L1 + VGG and L1 -> GAN.

Run it in a notebook cell after the setup cells (cache of the test split in place)::

    %run deliverables/slides/demo.py --frame dynamic_town05_06_00000020

Shows the frame with the crop marked, then LR input | ground truth | four methods on the same
crop (the most textured window outside the sky), and prints the time per frame of ESPCN on the
current GPU. Labels are Turkish because the figure is shown in the talk.
"""

from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from gamesr import metrics as M
from gamesr.baselines import get_method
from gamesr.data import load_pair
from gamesr.models import load_model
from gamesr.predict import upscale_frame

METHODS = (("Bikübik", "bicubic"), ("L1", "espcn_l1_rgb"), ("L1 + VGG", "espcn_vgg_rgb"),
           ("L1 → GAN", "espcn_gan_rgb"))


def textured_crop(hr: np.ndarray, hr_depth: np.ndarray | None, size: int) -> tuple[int, int]:
    """Top-left corner of the ``size`` window with the most high-frequency energy, sky excluded."""
    luma = M.rgb_to_luma(torch.from_numpy(hr).permute(2, 0, 1)[None].double() / 255)
    energy = M.highpass(luma)[0, 0] ** 2
    if hr_depth is not None:
        energy[torch.from_numpy(hr_depth) >= 999] = 0
    score = F.avg_pool2d(energy[None, None], size, stride=size // 4)[0, 0]
    iy, ix = divmod(int(score.argmax()), score.shape[1])
    return iy * (size // 4), ix * (size // 4)


@torch.no_grad()
def time_espcn(model, x: torch.Tensor, runs: int = 50) -> float:
    """Median ms per frame (batch 1, input already on the device)."""
    for _ in range(10):
        model.upscale(x)
    ms = []
    for _ in range(runs):
        if x.is_cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            model.upscale(x)
            end.record()
            torch.cuda.synchronize()
            ms.append(start.elapsed_time(end))
        else:
            t0 = time.perf_counter()
            model.upscale(x)
            ms.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ms))


def upscale_all(lr: np.ndarray, device: str) -> tuple[dict[str, np.ndarray], torch.nn.Module]:
    """Output of every method in ``METHODS`` (seed 0) as uint8 HR images, and the L1 model."""
    outputs, l1 = {}, None
    for label, name in METHODS:
        if name == "bicubic":
            x = torch.from_numpy(lr).permute(2, 0, 1)[None].float().div(255).to(device)
            sr = get_method(name)(x)[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
        else:
            model, _ = load_model(f"checkpoints/{name}/seed0.pt", device)
            sr = upscale_frame(model, lr, device=device)
            if name == "espcn_l1_rgb":
                l1 = model
        outputs[label] = sr
    return outputs, l1


def main(frame: str, cache: str | None, size: int, out: str | None) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pair = load_pair(frame, cache)
    lr, hr = np.array(pair["lr"]), np.array(pair["hr"])  # writable copies of the memory-mapped cache
    outputs, l1 = upscale_all(lr, device)
    ms = time_espcn(l1, torch.from_numpy(lr).permute(2, 0, 1)[None].float().div(255).to(device))

    y, x = textured_crop(hr, pair["hr_depth"], size)
    panels = [("LR girdi", lr[y // 2:(y + size) // 2, x // 2:(x + size) // 2]), ("Gerçek görüntü", hr[y:y + size, x:x + size])]
    panels += [(label, img[y:y + size, x:x + size]) for label, img in outputs.items()]

    fig = plt.figure(figsize=(16, 7.5))
    ax = fig.add_axes([0.01, 0.42, 0.3, 0.55])
    ax.imshow(hr)
    ax.add_patch(plt.Rectangle((x, y), size, size, fill=False, edgecolor="#f2b705", linewidth=2.5))
    ax.set_title(frame, fontsize=10)
    ax.axis("off")
    for k, (label, img) in enumerate(panels):
        ax = fig.add_axes([0.01 + k * 0.165, 0.02, 0.155, 0.36])
        ax.imshow(img, interpolation="nearest")
        ax.set_title(label, fontsize=12)
        ax.axis("off")
    fig.text(0.34, 0.8, f"ESPCN (L1, RGB): {ms:.2f} ms / kare · {1000 / ms:.0f} FPS\n"
                        f"{torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}, 960×720 → 1920×1440",
             fontsize=16)
    if out:
        fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frame", default="dynamic_town05_06_00000020", help="a Town05 frame id")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--size", type=int, default=192, help="crop size in HR pixels")
    ap.add_argument("--out", default=None, help="also save the figure (e.g. for the backup video)")
    a = ap.parse_args()
    main(a.frame, a.cache, a.size, a.out)
