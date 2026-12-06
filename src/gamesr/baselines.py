"""GPU implementations of Bicubic and Lanczos-3 + unsharp masking.

Owner: @Burakcanoztolan · Tracking issue: #5

All methods are plain PyTorch so they run on the same GPU as the networks (fair timing in
#6). They take a float batch ``(N, 3, h, w)`` in [0, 1] and return ``(N, 3, s*h, s*w)``
clipped to [0, 1]. Sampling follows ``align_corners=False``: output pixel ``i`` sits at input
coordinate ``(i + 0.5) / s - 0.5``.

Usage (Colab, after ``notebooks/colab_setup.ipynb``)::

    # 1. USM grid search on Town07 (validation); writes the whole grid to
    #    results/usm_grid_town07.csv and the selected parameters to configs/lanczos_usm.yaml
    python -m gamesr.baselines grid

    # 2. Predictions for val and test: outputs/<method>/0/<frame_id>.png
    python -m gamesr.baselines predict --methods bicubic lanczos_usm --splits val test

The selection criterion is fixed before looking at the grid: **lowest mean LPIPS on
Town07** (ties broken by higher mean PSNR). Town05 (test) is never used for selection.
"""

from __future__ import annotations

import argparse
import csv
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .utils import SCALE

REPO = Path(__file__).resolve().parents[2]
USM_CONFIG = REPO / "configs" / "lanczos_usm.yaml"
GRID_CSV = REPO / "results" / "usm_grid_town07.csv"

LANCZOS_A = 3
USM_SIGMAS = (0.5, 1.0, 1.5, 2.0)
USM_AMOUNTS = (0.25, 0.5, 1.0, 1.5)
SELECTION = "lowest mean LPIPS on Town07 (val); ties: highest mean PSNR"
METHODS = ("bicubic", "lanczos_usm")


# --------------------------------------------------------------------------- upsamplers


def bicubic(lr: torch.Tensor, scale: int = SCALE) -> torch.Tensor:
    """Bicubic upsampling (Keys, a = -0.75 as in PyTorch), ``align_corners=False``."""
    up = F.interpolate(lr, scale_factor=scale, mode="bicubic", align_corners=False)
    return up.clamp(0, 1)


def lanczos(x: torch.Tensor, a: int = LANCZOS_A) -> torch.Tensor:
    r"""Lanczos kernel :math:`L(x) = \mathrm{sinc}(x)\,\mathrm{sinc}(x/a)` for :math:`|x| < a`, else 0."""
    return torch.where(x.abs() < a, torch.sinc(x) * torch.sinc(x / a), torch.zeros_like(x))


@lru_cache(maxsize=None)
def lanczos_weights(scale: int, a: int = LANCZOS_A) -> torch.Tensor:
    """Polyphase Lanczos weights, shape ``(scale, 2a + 1)``, each row summing to 1.

    Output pixel ``i = scale * j + p`` sits at input position ``j + d_p`` with
    ``d_p = (p + 0.5) / scale - 0.5``; row ``p`` holds the weights of input pixels
    ``j - a, ..., j + a``.
    """
    taps = torch.arange(-a, a + 1, dtype=torch.float64)
    rows = []
    for p in range(scale):
        d = (p + 0.5) / scale - 0.5
        w = lanczos(d - taps, a)
        rows.append(w / w.sum())
    return torch.stack(rows)


def _upsample_1d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Polyphase upsampling of the last axis of ``(B, h, w)`` with weights ``(s, k)``."""
    s, k = w.shape
    b, h, n = x.shape
    xp = F.pad(x.reshape(b * h, 1, n), (k // 2, k // 2), mode="replicate")
    y = F.conv1d(xp, w.to(x).unsqueeze(1))  # (b*h, s, n): one channel per phase
    return y.transpose(1, 2).reshape(b, h, n * s)


def lanczos_upsample(lr: torch.Tensor, scale: int = SCALE, a: int = LANCZOS_A) -> torch.Tensor:
    """Separable Lanczos-``a`` upsampling (width, then height), replicate border, clipped."""
    n, c, h, w = lr.shape
    wts = lanczos_weights(scale, a)
    x = _upsample_1d(lr.reshape(n * c, h, w), wts)  # (nc, h, s*w)
    x = _upsample_1d(x.transpose(1, 2), wts).transpose(1, 2)  # (nc, s*h, s*w)
    return x.reshape(n, c, h * scale, w * scale).clamp(0, 1)


@lru_cache(maxsize=None)
def gaussian_kernel(sigma: float) -> torch.Tensor:
    """Normalised 1-D Gaussian with radius ``ceil(3 sigma)``."""
    r = max(1, math.ceil(3 * sigma))
    ax = torch.arange(-r, r + 1, dtype=torch.float64)
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur :math:`G_\\sigma * x` of ``(N, C, H, W)``, replicate border."""
    g = gaussian_kernel(sigma).to(x)
    r = g.numel() // 2
    n, c, h, w = x.shape
    y = x.reshape(n * c, 1, h, w)
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="replicate"), g.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), g.view(1, 1, -1, 1))
    return y.reshape(n, c, h, w)


def unsharp_mask(x: torch.Tensor, sigma: float, amount: float) -> torch.Tensor:
    r"""Unsharp masking :math:`y = \mathrm{clip}_{[0,1]}\big(x + a\,(x - G_\sigma * x)\big)`."""
    return (x + amount * (x - gaussian_blur(x, sigma))).clamp(0, 1)


def lanczos_usm(lr: torch.Tensor, sigma: float, amount: float, scale: int = SCALE) -> torch.Tensor:
    """Lanczos-3 upsampling followed by unsharp masking."""
    return unsharp_mask(lanczos_upsample(lr, scale), sigma, amount)


def load_usm_params(path: str | Path = USM_CONFIG) -> dict:
    """``{"sigma": float, "amount": float}`` selected by :func:`grid_search`."""
    import yaml

    cfg = yaml.safe_load(Path(path).read_text())
    return {"sigma": float(cfg["sigma"]), "amount": float(cfg["amount"])}


def get_method(name: str, scale: int = SCALE, usm_config: str | Path = USM_CONFIG):
    """Return ``fn(lr) -> sr`` for ``"bicubic"`` or ``"lanczos_usm"`` (parameters from config)."""
    if name == "bicubic":
        return lambda lr: bicubic(lr, scale)
    if name == "lanczos_usm":
        p = load_usm_params(usm_config)
        return lambda lr: lanczos_usm(lr, p["sigma"], p["amount"], scale)
    raise ValueError(f"unknown method {name!r}; choose from {METHODS}")


# --------------------------------------------------------------------------- running on the cache


def _device(name: str | None) -> torch.device:
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def to_uint8(sr: torch.Tensor) -> np.ndarray:
    """``(1, 3, H, W)`` in [0, 1] -> uint8 ``(H, W, 3)``, as written to PNG."""
    return (sr[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()


def _frames(cache_dir, split, limit=None):
    from .data import FrameDataset

    ds = FrameDataset(cache_dir, split)
    n = len(ds) if limit is None else min(limit, len(ds))
    for i in range(n):
        yield ds[i]


def grid_search(cache_dir=None, out_csv: str | Path = GRID_CSV, config: str | Path = USM_CONFIG,
                device: str | None = None, limit: int | None = None) -> dict:
    """Evaluate every (sigma, amount) of the USM grid on Town07 and select by :data:`SELECTION`.

    Writes one row per configuration with the mean and std over frames of every metric,
    plus reference rows for plain Bicubic and plain Lanczos-3 (``in_grid = 0``). Metrics are
    computed on the uint8-quantised output, exactly as the PNGs will be evaluated in #10.
    """
    from . import metrics as M

    dev = _device(device)
    configs = [("bicubic", None, None), ("lanczos", None, None)]
    configs += [("lanczos_usm", s, a) for s in USM_SIGMAS for a in USM_AMOUNTS]
    per_frame = {c: [] for c in configs}
    for item in _frames(cache_dir, "val", limit):
        lr = torch.from_numpy(item["lr"])[None].to(dev)
        hr = torch.from_numpy(item["hr"]).to(dev)
        up = lanczos_upsample(lr)
        for c in configs:
            method, s, a = c
            sr = bicubic(lr) if method == "bicubic" else up if method == "lanczos" else unsharp_mask(up, s, a)
            q = torch.from_numpy(to_uint8(sr)).to(dev).permute(2, 0, 1) / 255.0
            per_frame[c].append(M.compute_all(q, hr))
    if not per_frame[configs[0]]:
        raise RuntimeError("no validation frames found in the cache")

    keys = list(per_frame[configs[0]][0])
    rows = []
    for (method, s, a), vals in per_frame.items():
        row = {"method": method, "sigma": s, "amount": a, "in_grid": int(method == "lanczos_usm"),
               "n_frames": len(vals)}
        for k in keys:
            v = np.array([d[k] for d in vals], dtype=np.float64)
            row[f"{k}_mean"], row[f"{k}_std"] = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
        rows.append(row)

    grid = [r for r in rows if r["in_grid"]]
    best = min(grid, key=lambda r: (r["lpips_mean"], -r["psnr_mean"]))
    for r in rows:
        r["selected"] = int(r is best)

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    config = Path(config)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        "# Lanczos-3 + unsharp masking parameters, selected by `python -m gamesr.baselines grid`\n"
        f"# Selection criterion (fixed before the search): {SELECTION}\n"
        f"# Grid: sigma in {list(USM_SIGMAS)}, amount in {list(USM_AMOUNTS)}; full grid in "
        f"results/{out_csv.name}\n"
        f"sigma: {best['sigma']}\namount: {best['amount']}\n"
        f"val_lpips: {best['lpips_mean']:.6f}\nval_psnr: {best['psnr_mean']:.4f}\n"
        f"n_frames: {best['n_frames']}\n")
    return {"sigma": best["sigma"], "amount": best["amount"], "rows": rows}


def predict(methods=METHODS, splits=("val", "test"), cache_dir=None, out_dir: str | Path = "outputs",
            device: str | None = None, usm_config: str | Path = USM_CONFIG, limit: int | None = None) -> int:
    """Write ``<out_dir>/<method>/0/<frame_id>.png`` (1920x1440 RGB) for every frame.

    Classical methods are deterministic, so they only have seed ``0``. Returns the number of
    images written.
    """
    from PIL import Image

    dev = _device(device)
    fns = {m: get_method(m, usm_config=usm_config) for m in methods}
    written = 0
    for split in splits:
        for item in _frames(cache_dir, split, limit):
            lr = torch.from_numpy(item["lr"])[None].to(dev)
            for m, fn in fns.items():
                path = Path(out_dir) / m / "0" / f"{item['frame_id']}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                with torch.no_grad():
                    Image.fromarray(to_uint8(fn(lr))).save(path)
                written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default=None, help="cache directory (default: gamesr.data)")
    parser.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N frames (debug)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grid", help="USM grid search on Town07")
    g.add_argument("--out", default=str(GRID_CSV))
    g.add_argument("--config", default=str(USM_CONFIG))
    p = sub.add_parser("predict", help="write prediction PNGs")
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    p.add_argument("--out", default="outputs")
    p.add_argument("--config", default=str(USM_CONFIG))
    args = parser.parse_args()

    if args.cmd == "grid":
        res = grid_search(args.cache, args.out, args.config, args.device, args.limit)
        print(f"selected sigma={res['sigma']} amount={res['amount']} -> {args.config}")
    else:
        n = predict(args.methods, args.splits, args.cache, args.out, args.device, args.config, args.limit)
        print(f"wrote {n} images to {args.out}")


if __name__ == "__main__":
    main()
