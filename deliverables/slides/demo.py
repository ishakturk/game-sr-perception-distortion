"""Demo of the talk (#17): one frame upscaled by Bicubic, L1, L1 + VGG and L1 -> GAN.

From image files, e.g. a Town05 frame exported as PNG (runs locally, GPU or CPU)::

    python deliverables/slides/demo.py --lr data/demo/static_town05_08_00000000_lr.png \\
        --hr data/demo/static_town05_08_00000000_hr.png --at 544 0 --size 256

or, in a notebook, ``demo("frame_lr.png", "frame_hr.png")`` after ``%run -n deliverables/slides/demo.py``.
From the dataset cache (Colab, after the setup cells)::

    %run deliverables/slides/demo.py --frame dynamic_town05_06_00000020

Shows the frame with the crop marked, then LR input | [ground truth] | four methods on the same
crop (``--at``; else ``--crop gain`` / ``error`` with the ground truth, or the most textured
window outside the sky), and the time per frame of
ESPCN on the current device. The ground truth is optional. Labels are Turkish because the
figure is shown in the talk.
"""


from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from gamesr import metrics as M
from gamesr.baselines import get_method
from gamesr.models import load_model
from gamesr.predict import upscale_frame

ROOT = Path(__file__).resolve().parents[2]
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
def lpips_crop(outputs: dict[str, np.ndarray], hr: np.ndarray, size: int, mode: str, device: str) -> tuple[int, int]:
    """Top-left corner of the ``size`` window chosen with the spatial LPIPS map (AlexNet).

    ``gain``: where L1 + VGG is closer to the ground truth than Bicubic (a good example);
    ``error``: where L1 + VGG is furthest from the ground truth (a bad example).
    Both are weighted by the edge strength of the ground truth, so the crop shows structure.
    """
    net = M._lpips_model(device, spatial=True)
    t = lambda im: torch.from_numpy(im).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(device)  # noqa: E731
    vgg = net(t(outputs["L1 + VGG"]), t(hr))
    score = net(t(outputs["Bikübik"]), t(hr)) - vgg if mode == "gain" else vgg
    # weight by edge strength so that flat texture (asphalt grain, sky) does not win
    edges = M.sobel_magnitude(M.rgb_to_luma(torch.from_numpy(hr).permute(2, 0, 1)[None].double() / 255))
    edges = F.avg_pool2d(edges.float().to(device), size, stride=size // 4)[0, 0]
    pooled = F.avg_pool2d(score, size, stride=size // 4)[0, 0] * edges / edges.max()
    iy, ix = divmod(int(pooled.argmax()), pooled.shape[1])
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
            model, _ = load_model(ROOT / "checkpoints" / name / "seed0.pt", device)
            sr = upscale_frame(model, lr, device=device)
            if name == "espcn_l1_rgb":
                l1 = model
        outputs[label] = sr
    return outputs, l1


def read_rgb(path: str | Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB")).copy()


def demo(lr_path: str | Path | None = None, hr_path: str | Path | None = None, *, frame: str | None = None,
         cache: str | None = None, at: tuple[int, int] | None = None, crop: str = "texture",
         size: int = 192, out: str | Path | None = None) -> None:
    """Upscale one frame with every method and show it; give ``lr_path`` or a cached ``frame``."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hr_depth = None
    if lr_path is not None:
        lr = read_rgb(lr_path)
        hr = read_rgb(hr_path) if hr_path else None
        name = Path(lr_path).stem.removesuffix("_lr")
    else:
        from gamesr.data import load_pair

        pair = load_pair(frame, cache)
        lr, hr, hr_depth = np.array(pair["lr"]), np.array(pair["hr"]), pair["hr_depth"]  # writable copies
        name = frame
    if hr is not None and hr.shape[:2] != (2 * lr.shape[0], 2 * lr.shape[1]):
        raise ValueError(f"HR {hr.shape[:2]} is not twice the LR {lr.shape[:2]}")
    outputs, l1 = upscale_all(lr, device)
    ms = time_espcn(l1, torch.from_numpy(lr).permute(2, 0, 1)[None].float().div(255).to(device))

    full = hr if hr is not None else outputs["Bikübik"]
    if at is not None:
        y, x = at
    elif crop in ("gain", "error") and hr is not None:
        y, x = lpips_crop(outputs, hr, size, crop, device)
    else:
        y, x = textured_crop(full, hr_depth, size)
    panels = [("LR girdi", lr[y // 2:(y + size) // 2, x // 2:(x + size) // 2])]
    panels += [(label, img[y:y + size, x:x + size]) for label, img in outputs.items()]
    if hr is not None:
        panels.append(("Gerçek görüntü", hr[y:y + size, x:x + size]))

    fig = plt.figure(figsize=(16, 7.5))
    ax = fig.add_axes([0.01, 0.42, 0.3, 0.55])
    ax.imshow(full)
    ax.add_patch(plt.Rectangle((x, y), size, size, fill=False, edgecolor="#f2b705", linewidth=2.5))
    ax.set_title(name, fontsize=10)
    ax.axis("off")
    for k, (label, img) in enumerate(panels):
        ax = fig.add_axes([0.01 + k * 0.165, 0.02, 0.155, 0.36])
        ax.imshow(img, interpolation="nearest")
        ax.set_title(label, fontsize=12, fontweight="bold" if label in ("L1 + VGG", "Gerçek görüntü") else "normal")
        ax.axis("off")
    h, w = lr.shape[:2]
    where = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    fig.text(0.34, 0.8, f"ESPCN (L1, RGB): {ms:.2f} ms / kare · {1000 / ms:.0f} FPS\n"
                        f"{where}, {w}×{h} → {2 * w}×{2 * h}".replace(".", ","), fontsize=16)
    if out:
        fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lr", default=None, help="LR input image (PNG); instead of --frame")
    ap.add_argument("--hr", default=None, help="ground-truth HR image (optional, twice the LR size)")
    ap.add_argument("--frame", default="dynamic_town05_06_00000020", help="a Town05 frame id in the cache")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--at", type=int, nargs=2, metavar=("Y", "X"), default=None, help="top-left corner of the crop (HR px)")
    ap.add_argument("--crop", default="texture", choices=("texture", "gain", "error"),
                    help="without --at: most textured window, or (needs --hr) where L1 + VGG gains most "
                         "over Bicubic / is furthest from the ground truth, by LPIPS")
    ap.add_argument("--size", type=int, default=192, help="crop size in HR pixels")
    ap.add_argument("--out", default=None, help="also save the figure")
    a = ap.parse_args()
    demo(a.lr, a.hr, frame=a.frame, cache=a.cache, at=tuple(a.at) if a.at else None, crop=a.crop, size=a.size, out=a.out)
