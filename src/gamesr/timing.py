"""GPU inference timing (ms/FPS), parameter count and FLOPs.

Owner: @Burakcanoztolan · Tracking issue: #6

Every method is timed the same way (:func:`time_method`): one LR frame (batch size 1,
720x960) already on the GPU, 50 warm-up runs, then 500 timed runs, each bracketed by CUDA
events. We report the median and mean ± std in ms and FPS = 1000 / median. Host-to-device
copies and PNG encoding are outside the timed region; for RGB-D the **log depth
normalisation is inside it** (raw depth in metres goes in, the network input is built on the
GPU), because a game would have to do that every frame.

Usage (Colab, one NVIDIA L4 session with nothing else on the GPU)::

    python -m gamesr.timing                       # results/timing.csv
    python -m gamesr.timing --fp16                # optional FP16 rows (P1)

Complexity (multiply-accumulates for one 720x960 -> 1440x1920 frame, :func:`analytic_macs`):

- ESPCN: :math:`\\sum_l H W k_l^2 C_{in,l} C_{out,l}` at LR resolution, i.e.
  :math:`O(H W)` with a constant of 26,688 MACs per LR pixel (RGB) or 28,288 (RGB-D).
- Bicubic: 16 taps per output value; Lanczos-3: two separable 7-tap passes; unsharp masking:
  two separable Gaussian passes plus one multiply-add. All :math:`O(H W)`.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

import torch
from torch import nn

from .utils import SCALE

REPO = Path(__file__).resolve().parents[2]
TIMING_CSV = REPO / "results" / "timing.csv"
LR_SHAPE = (720, 960)
DEPTH_FAR_M = 1000.0  # same global d_max as gamesr.data.normalize_depth
METHODS = ("bicubic", "lanczos_usm", "espcn_rgb", "espcn_rgbd")
CHECKPOINTS = {"espcn_rgb": "checkpoints/espcn_l1_rgb/seed0.pt",
               "espcn_rgbd": "checkpoints/espcn_l1_rgbd/seed0.pt"}


# --------------------------------------------------------------------------- timing


def time_method(fn, *inputs, warmup: int = 50, runs: int = 500) -> dict:
    """Time ``fn(*inputs)``: ``warmup`` untimed calls, then ``runs`` timed calls.

    On CUDA each call is bracketed by CUDA events and all events are read after one final
    ``torch.cuda.synchronize()``, so the measurement adds no host round-trip per call. On the
    CPU (unit tests) ``time.perf_counter`` is used. Returns times in milliseconds.
    """
    cuda = any(isinstance(x, torch.Tensor) and x.is_cuda for x in inputs)
    with torch.inference_mode():
        for _ in range(warmup):
            fn(*inputs)
        if cuda:
            torch.cuda.synchronize()
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(runs)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(runs)]
            for s, e in zip(starts, ends):
                s.record()
                fn(*inputs)
                e.record()
            torch.cuda.synchronize()
            ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
        else:
            ms = []
            for _ in range(runs):
                t0 = time.perf_counter()
                fn(*inputs)
                ms.append((time.perf_counter() - t0) * 1000.0)
    median = statistics.median(ms)
    return {"median_ms": median, "mean_ms": statistics.fmean(ms),
            "std_ms": statistics.stdev(ms) if len(ms) > 1 else 0.0,
            "fps": 1000.0 / median if median > 0 else math.inf, "runs": runs, "warmup": warmup}


# --------------------------------------------------------------------------- methods


def normalize_depth_torch(depth_m: torch.Tensor, d_max: float = DEPTH_FAR_M) -> torch.Tensor:
    """GPU version of ``gamesr.data.normalize_depth(mode="log")``: log(1 + d) / log(1 + d_max)."""
    return torch.log1p(depth_m.clamp(0.0, d_max)) / math.log1p(d_max)


def build_methods(names=METHODS, device="cuda", dtype=torch.float32, random_weights: bool = False,
                  usm_config=None) -> dict:
    """``{name: (fn, inputs, model_or_None)}`` ready for :func:`time_method`.

    ESPCN weights come from the committed seed-0 L1 checkpoints (timing does not depend on the
    weights; ``random_weights=True`` builds an untrained model, e.g. for tests).
    """
    from . import baselines as B
    from .models import build_espcn, load_model

    h, w = LR_SHAPE
    gen = torch.Generator().manual_seed(0)
    rgb = torch.rand(1, 3, h, w, generator=gen).to(device=device, dtype=dtype)
    depth = (torch.rand(1, 1, h, w, generator=gen) * DEPTH_FAR_M).to(device=device, dtype=dtype)
    out = {}
    for name in names:
        if name == "bicubic":
            out[name] = (lambda x: B.bicubic(x), (rgb,), None)
        elif name == "lanczos_usm":
            p = B.load_usm_params(usm_config or B.USM_CONFIG)
            out[name] = (lambda x, p=p: B.lanczos_usm(x, p["sigma"], p["amount"]), (rgb,), None)
        elif name in ("espcn_rgb", "espcn_rgbd"):
            inputs = name.split("_")[1]
            if random_weights:
                model = build_espcn(inputs).eval()
            else:
                model, _ = load_model(REPO / CHECKPOINTS[name], "cpu")
            model = model.to(device=device, dtype=dtype)
            if inputs == "rgb":
                out[name] = (lambda x, m=model: m.upscale(x), (rgb,), model)
            else:
                def rgbd(x, d, m=model):
                    return m.upscale(torch.cat([x, normalize_depth_torch(d)], dim=1))
                out[name] = (rgbd, (rgb, depth), model)
        else:
            raise ValueError(f"unknown method {name!r}; choose from {METHODS}")
    return out


# --------------------------------------------------------------------------- complexity


def count_parameters(model: nn.Module | None) -> int:
    return 0 if model is None else sum(p.numel() for p in model.parameters())


def espcn_macs(in_channels: int, h: int = LR_SHAPE[0], w: int = LR_SHAPE[1], scale: int = SCALE,
               features=(64, 32), kernels=(5, 3, 3), out_channels: int = 3) -> int:
    """Analytic ESPCN MACs: :math:`\\sum_l H W k_l^2 C_{in,l} C_{out,l}` (convolutions at LR size;
    biases, activations and PixelShuffle are not MACs)."""
    widths = (in_channels, *features, out_channels * scale ** 2)
    return sum(h * w * k * k * widths[i] * widths[i + 1] for i, k in enumerate(kernels))


def analytic_macs(name: str, h: int = LR_SHAPE[0], w: int = LR_SHAPE[1], scale: int = SCALE,
                  usm_sigma: float | None = None) -> int:
    """Multiply-accumulates of one frame for every method (see the module docstring)."""
    from . import baselines as B

    H, W, c = h * scale, w * scale, 3
    if name == "bicubic":
        return 16 * c * H * W
    if name in ("lanczos", "lanczos_usm"):
        taps = 2 * B.LANCZOS_A + 1
        macs = c * taps * (h * W + H * W)  # width pass at (h, W), height pass at (H, W)
        if name == "lanczos_usm":
            sigma = usm_sigma if usm_sigma is not None else B.load_usm_params()["sigma"]
            g = B.gaussian_kernel(sigma).numel()
            macs += c * H * W * (2 * g + 1)  # separable blur + x + a (x - blur)
        return macs
    if name == "espcn_rgb":
        return espcn_macs(3, h, w, scale)
    if name == "espcn_rgbd":
        return espcn_macs(4, h, w, scale)
    raise ValueError(f"unknown method {name!r}")


def counted_macs(model: nn.Module, *inputs) -> int:
    """MACs of every ``nn.Conv2d`` in one forward pass, counted with forward hooks
    (cross-check of :func:`espcn_macs`): output elements x (C_in / groups) x k_h x k_w."""
    total = 0

    def hook(m, _inp, out):
        nonlocal total
        total += out.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, nn.Conv2d)]
    try:
        with torch.no_grad():
            model(*inputs)
    finally:
        for h in handles:
            h.remove()
    return total


# --------------------------------------------------------------------------- environment


def environment(device) -> dict:
    """GPU name, driver, CUDA and torch versions, and other processes using the GPU."""
    env = {"torch": torch.__version__, "cuda": torch.version.cuda or "", "python": platform.python_version(),
           "gpu": "cpu", "driver": "", "other_gpu_processes": ""}
    if torch.device(device).type == "cuda":
        env["gpu"] = torch.cuda.get_device_name(device)
        env["cudnn"] = torch.backends.cudnn.version()

        def smi(*args):
            try:
                return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True,
                                      timeout=10).stdout.strip()
            except (OSError, subprocess.SubprocessError):
                return ""

        env["driver"] = next(iter(smi("--query-gpu=driver_version", "--format=csv,noheader").splitlines()), "")
        pids = [p for p in smi("--query-compute-apps=pid", "--format=csv,noheader").split() if p.isdigit()]
        env["other_gpu_processes"] = len([p for p in pids if int(p) != os.getpid()])
    return env


# --------------------------------------------------------------------------- main


def run(names=METHODS, device=None, fp16: bool = False, warmup: int = 50, runs: int = 500,
        out_csv=TIMING_CSV, random_weights: bool = False) -> list[dict]:
    """Time every method in FP32 (and FP16 with ``fp16``), add parameter/MAC counts, write CSV."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # fastest conv algorithm, as a deployed model would
    env = environment(device)
    if env.get("other_gpu_processes"):
        print(f"WARNING: {env['other_gpu_processes']} other process(es) are using the GPU; "
              "final numbers need a GPU with nothing else running", flush=True)
    precisions = [torch.float32] + ([torch.float16] if fp16 else [])
    rows = []
    for dtype in precisions:
        for name, (fn, inputs, model) in build_methods(names, device, dtype, random_weights).items():
            t = time_method(fn, *inputs, warmup=warmup, runs=runs)
            row = {"method": name, "precision": "fp16" if dtype == torch.float16 else "fp32",
                   "input": "x".join(map(str, inputs[0].shape)), **t,
                   "params": count_parameters(model), "gmacs": analytic_macs(name) / 1e9,
                   "cudnn_benchmark": torch.backends.cudnn.benchmark, **env}
            rows.append(row)
            print(f"{name:12s} {row['precision']}  median {t['median_ms']:.3f} ms  "
                  f"mean {t['mean_ms']:.3f} ± {t['std_ms']:.3f} ms  {t['fps']:.1f} FPS  "
                  f"{row['gmacs']:.2f} GMAC  {row['params']} params", flush=True)
    if out_csv:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {out_csv}", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--device", default=None)
    parser.add_argument("--fp16", action="store_true", help="also time every method in FP16")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--runs", type=int, default=500)
    parser.add_argument("--out", default=str(TIMING_CSV))
    args = parser.parse_args()
    run(args.methods, args.device, args.fp16, args.warmup, args.runs, args.out)


if __name__ == "__main__":
    main()
