"""Write ESPCN predictions from a checkpoint: ``outputs/<method>/<seed>/<frame_id>.png``.

Owner: @ishakturk · Tracking issue: #7, #12 (depth-usage ablation)

The checkpoints are committed (``checkpoints/<method>/seed<k>.pt``), so anyone can regenerate
the predictions of the interface contract (``CONTRIBUTING.md``) on their own runtime::

    python -m gamesr.predict --checkpoint checkpoints/espcn_l1_rgb/seed0.pt --split val
    python -m gamesr.predict --checkpoint checkpoints/*/seed*.pt --split val test --out outputs

PNGs are 1920x1440 8-bit RGB. Existing files are kept unless ``--overwrite`` is given.

Depth-usage ablation (#12): ``--depth zero shuffled`` runs RGB-D checkpoints with a zero depth
channel or with the depth of a frame from another sequence (``gamesr.data.FrameDataset``) and
writes them as methods of their own, ``outputs/<method>+depth_<mode>/<seed>/``, so the
evaluation (#10) scores them like any other method::

    python -m gamesr.predict --checkpoint "checkpoints/espcn_*rgbd*/seed*.pt" --split test \\
        --depth real zero shuffled

The evaluation scores the same modes without writing PNGs (``gamesr.evaluate run --depth``).
For an in-memory prediction (no files) use :func:`upscale_frame`.
"""

from __future__ import annotations

import argparse
import glob
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from . import data as D
from .models import load_model


def _to_uint8(y: torch.Tensor) -> np.ndarray:
    """(3, H, W) float in [0, 1] -> (H, W, 3) uint8."""
    return (y.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def upscale_frame(model, lr: np.ndarray, depth: np.ndarray | None = None, depth_norm: str = "log",
                  device: str | torch.device = "cpu") -> np.ndarray:
    """uint8 LR (H, W, 3) [+ depth in metres (H, W) for RGB-D models] -> uint8 HR (2H, 2W, 3)."""
    use_depth = model.in_channels == 4
    if use_depth and depth is None:
        raise ValueError("this model takes depth as a fourth input channel")
    x = torch.from_numpy(D.network_input(lr, depth if use_depth else None, depth_norm))[None]
    return _to_uint8(model(x.to(device))[0])


def method_name(method: str, depth_mode: str = "real") -> str:
    """Output folder name: ``espcn_l1_rgbd`` or, for the ablation, ``espcn_l1_rgbd+depth_zero``."""
    return method if depth_mode == "real" else f"{method}+depth_{depth_mode}"


def predict_split(checkpoint: str | Path, split: str, out_root: str | Path = "outputs",
                  cache_dir: str | Path | None = None, device: str | None = None,
                  limit: int | None = None, overwrite: bool = False, depth_mode: str = "real") -> Path:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, meta = load_model(checkpoint, device)
    ds = D.FrameDataset(cache_dir, split, use_depth=model.in_channels == 4,
                        depth_norm=meta["config"]["data"]["depth_norm"], depth_mode=depth_mode)
    out_dir = Path(out_root) / method_name(meta["method"], depth_mode) / str(meta["seed"])
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [i for i, f in enumerate(ds.frame_ids)
            if overwrite or not (out_dir / f"{f}.png").is_file()][:limit]
    loader = DataLoader(torch.utils.data.Subset(ds, todo), batch_size=1, num_workers=2,
                        pin_memory=device.type == "cuda")

    def write(path, img):
        if not cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"could not write {path}")

    pending = []  # PNG encoding runs in threads; at most 8 frames wait in memory
    with ThreadPoolExecutor(4) as pool, torch.no_grad():
        for batch in loader:
            img = _to_uint8(model(batch["lr"].to(device, non_blocking=True))[0])
            pending.append(pool.submit(write, out_dir / f"{batch['frame_id'][0]}.png", img))
            if len(pending) >= 8:
                pending.pop(0).result()
        for job in pending:
            job.result()
    print(f"{out_dir.parent.name} seed {meta['seed']} {split}: wrote {len(todo)} frames to {out_dir}", flush=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Write predictions of trained checkpoints.")
    parser.add_argument("--checkpoint", nargs="+", required=True, help="checkpoint files or globs")
    parser.add_argument("--split", nargs="+", default=["val"], choices=["val", "test"])
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--cache", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=None, help="only the first N frames (quick checks)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--depth", nargs="+", default=["real"], choices=D.DEPTH_MODES,
                        help="test-time depth of RGB-D checkpoints (#12); RGB checkpoints take only 'real'")
    args = parser.parse_args()
    paths = sorted({p for pattern in args.checkpoint for p in (glob.glob(pattern) or [pattern])})
    for path in paths:
        for split in args.split:
            for mode in args.depth:
                if mode != "real" and load_model(path)[0].in_channels != 4:
                    continue  # the depth ablation applies to RGB-D checkpoints only
                predict_split(path, split, args.out, args.cache, args.device, args.limit,
                              args.overwrite, mode)


if __name__ == "__main__":
    main()
