"""Evaluate outputs/<method>/<seed>/*.png against ground truth; aggregate mean +- std.

Owner: @Burakcanoztolan · Tracking issue: #10, #12 (test-time depth modes)

Two ways to get per-image metrics, with identical results (predictions are quantised to
8 bits exactly like the PNGs of the interface contract):

- **on the fly** (default): run every method / checkpoint on the cache frames and score the
  uint8 prediction directly, so no PNGs have to be written or kept on disk;
- **from PNGs** (``--from-png outputs``): read ``outputs/<method>/<seed>/<frame_id>.png``.

Usage (Colab)::

    python -m gamesr.evaluate run --split val          # -> results/val/per_image.csv (resumable)
    python -m gamesr.evaluate summarize --split val    # -> results/val/main.csv, main.md
    python -m gamesr.figures --split val --lang en tr  # -> results/val/figures/

**Town05 (test) is evaluated once, after the experiment freeze**: ``run --split test`` needs
``--freeze``, which records the date, commit and methods in ``results/test/FREEZE.md``.

Depth ablation (#12): ``--depth real zero shuffled`` also runs every RGB-D checkpoint with a
zero depth channel and with the depth of a frame from another sequence
(``gamesr.data.FrameDataset``), as methods of their own, ``<method>+depth_<mode>`` (the
folder names of ``gamesr.predict``). The ablation goes to its own results folder, so the main
table keeps the six methods::

    python -m gamesr.evaluate run --split test --freeze --out results/ablation \\
        --checkpoints "checkpoints/espcn_*rgbd*/seed*.pt" --depth real zero shuffled
    python -m gamesr.ablation depth-table --split test   # -> results/ablation/depth_test.{csv,md}

Aggregation (:func:`summarize`): every metric is averaged over the images of one (method,
seed); learned methods then report mean ± std **over seeds** (0, 1, 2). Classical methods are
deterministic (one seed, seed std = 0), so the table also gives the std **over images**
(the mean over seeds of the per-seed image std) for every method, and says which is which.
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import metrics as M

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
METRICS = ("psnr", "ssim", "lpips", "sobel", "rho")
CLASSICAL = ("bicubic", "lanczos_usm")
LEARNED = ("espcn_l1_rgb", "espcn_l1_rgbd", "espcn_vgg_rgb", "espcn_vgg_rgbd",
           "espcn_gan_rgb", "espcn_gan_rgbd")
METHOD_ORDER = CLASSICAL + LEARNED
SEEDS = (0, 1, 2)
PER_IMAGE_COLUMNS = ("split", "method", "seed", "frame_id", *METRICS)


def results_dir(split: str, root: str | Path = RESULTS) -> Path:
    return Path(root) / split


# --------------------------------------------------------------------------- sources


def default_sources(methods=METHOD_ORDER, repo: str | Path = REPO) -> list[tuple[str, int, object]]:
    """``(method, seed, source)`` to evaluate: classical methods (seed 0) by name, learned
    methods by their committed checkpoints ``checkpoints/<method>/seed<k>.pt``. Missing
    checkpoints are skipped with a message (e.g. a training PR not merged yet)."""
    out = []
    for m in methods:
        if m in CLASSICAL:
            out.append((m, 0, m))
            continue
        for s in SEEDS:
            path = Path(repo) / "checkpoints" / m / f"seed{s}.pt"
            if path.is_file():
                out.append((m, s, path))
            else:
                print(f"skip {m} seed {s}: {path.relative_to(repo).as_posix()} not found", flush=True)
    return out


def checkpoint_sources(paths) -> list[tuple[str, int, Path]]:
    """Sources for arbitrary checkpoints (e.g. the λ sweeps for #12); method and seed come
    from the checkpoint itself."""
    out = []
    for p in paths:
        meta = torch.load(p, map_location="cpu", weights_only=True)
        out.append((meta["method"], int(meta["seed"]), Path(p)))
    return out


def with_depth_modes(sources, modes=("real",)) -> list[tuple[str, int, object]]:
    """One source per test-time depth mode (#12). ``real`` keeps every source as it is; for
    ``zero`` and ``shuffled`` each RGB-D checkpoint becomes ``(<method>+depth_<mode>, seed,
    (path, mode))``. Classical methods and RGB checkpoints take only ``real``."""
    from .data import DEPTH_MODES
    from .predict import method_name

    unknown = set(modes) - set(DEPTH_MODES)
    if unknown:
        raise ValueError(f"unknown depth mode(s) {sorted(unknown)}; choose from {DEPTH_MODES}")
    out = []
    for method, seed, source in sources:
        rgbd = not isinstance(source, str) and _checkpoint_inputs(source) == "rgbd"
        for mode in modes:
            if mode == "real":
                out.append((method, seed, source))
            elif rgbd:
                out.append((method_name(method, mode), seed, (Path(source), mode)))
    return out


def _checkpoint_inputs(path) -> str:
    meta = torch.load(path, map_location="cpu", weights_only=True)
    return meta["config"]["model"].get("inputs", "rgb")


def _predictor(source, device):
    """``(use_depth, depth_norm, fn)`` with ``fn(lr (1,C,h,w)) -> sr (1,3,H,W)`` in [0, 1].
    ``source`` is a classical method name, a checkpoint path, or ``(path, depth_mode)``
    (:func:`with_depth_modes`; the mode is read with :func:`_depth_mode`)."""
    if isinstance(source, str):
        from .baselines import get_method

        return False, "log", get_method(source)
    from .models import load_model

    model, meta = load_model(source[0] if isinstance(source, tuple) else source, device)
    return model.in_channels == 4, meta["config"]["data"]["depth_norm"], model.upscale


def _depth_mode(source) -> str:
    """Test-time depth mode of a source: ``real`` unless it is ``(path, mode)``."""
    return source[1] if isinstance(source, tuple) else "real"


def _quantise(sr: torch.Tensor) -> torch.Tensor:
    """(1, 3, H, W) float -> (3, H, W) float on the 8-bit grid, as written to PNG."""
    return (sr[0].clamp(0, 1) * 255).round() / 255


# --------------------------------------------------------------------------- per-image metrics


def _frames(split, cache_dir, use_depth=False, depth_norm="log", limit=None, depth_mode="real"):
    from .data import FrameDataset

    ds = FrameDataset(cache_dir, split, use_depth=use_depth, depth_norm=depth_norm, depth_mode=depth_mode)
    n = len(ds) if limit is None else min(limit, len(ds))
    return ds, n


def score_source(method, seed, source, split, cache_dir=None, device=None, limit=None,
                 with_lpips=True) -> list[dict]:
    """Per-image metrics of one (method, seed), computed on the fly."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_depth, depth_norm, fn = _predictor(source, device)
    ds, n = _frames(split, cache_dir, use_depth, depth_norm, limit, _depth_mode(source))
    rows = []
    with torch.inference_mode():
        for i in range(n):
            item = ds[i]
            lr = torch.from_numpy(item["lr"])[None].to(device)
            hr = torch.from_numpy(item["hr"]).to(device)
            vals = M.compute_all(_quantise(fn(lr)), hr, with_lpips=with_lpips)
            rows.append({"split": split, "method": method, "seed": seed, "frame_id": item["frame_id"], **vals})
    return rows


def score_pngs(method, seed, split, png_root, cache_dir=None, device=None, limit=None,
               with_lpips=True) -> list[dict]:
    """Per-image metrics of ``<png_root>/<method>/<seed>/<frame_id>.png``."""
    from PIL import Image

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ds, n = _frames(split, cache_dir, limit=limit)
    folder = Path(png_root) / method / str(seed)
    rows = []
    for i in range(n):
        item = ds[i]
        path = folder / f"{item['frame_id']}.png"
        img = np.array(Image.open(path).convert("RGB"))
        pred = torch.from_numpy(img).to(device).permute(2, 0, 1).float() / 255
        hr = torch.from_numpy(item["hr"]).to(device)
        vals = M.compute_all(pred, hr, with_lpips=with_lpips)
        rows.append({"split": split, "method": method, "seed": seed, "frame_id": item["frame_id"], **vals})
    return rows


def _read_per_image(path: Path) -> pd.DataFrame:
    if path.is_file():
        return pd.read_csv(path)
    return pd.DataFrame(columns=list(PER_IMAGE_COLUMNS))


def run(split="val", sources=None, cache_dir=None, device=None, out_root=RESULTS, png_root=None,
        limit=None, freeze=False, with_lpips=True) -> Path:
    """Score every source and append to ``results/<split>/per_image.csv``.

    Resumable: a (method, seed) with all frames already in the CSV is skipped; a partial one
    is recomputed. Returns the CSV path.
    """
    if split == "test":
        _check_freeze(out_root, freeze, sources)
    sources = default_sources() if sources is None else sources
    out = results_dir(split, out_root) / "per_image.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = _read_per_image(out)
    _, n_frames = _frames(split, cache_dir, limit=limit)
    for method, seed, source in sources:
        done = df[(df["method"] == method) & (df["seed"] == seed)]
        if len(done) >= n_frames:
            print(f"{method} seed {seed}: already evaluated ({len(done)} frames)", flush=True)
            continue
        df = df[~((df["method"] == method) & (df["seed"] == seed))]
        if png_root is not None:
            rows = score_pngs(method, seed, split, png_root, cache_dir, device, limit, with_lpips)
        else:
            rows = score_source(method, seed, source, split, cache_dir, device, limit, with_lpips)
        new = pd.DataFrame(rows)
        df = new if df.empty else pd.concat([df, new], ignore_index=True)
        df.to_csv(out, index=False)  # after every (method, seed): a disconnect loses little
        means = new[[m for m in METRICS if m in new]].mean()
        print(f"{method} seed {seed}: " + "  ".join(f"{k} {v:.4f}" for k, v in means.items()), flush=True)
    return out


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _check_freeze(out_root, freeze: bool, sources) -> None:
    note = results_dir("test", out_root) / "FREEZE.md"
    if note.is_file():
        return  # frozen earlier: a resumed run continues the single test evaluation
    if not freeze:
        raise SystemExit("Town05 (test) is evaluated once, after the experiment freeze. "
                         "Re-run with --freeze once all methods and checkpoints are final.")
    note.parent.mkdir(parents=True, exist_ok=True)
    methods = sorted({m for m, _, _ in (sources or default_sources())})
    note.write_text(
        "# Experiment freeze: Town05 (test) evaluation\n\n"
        f"- Date: {dt.date.today().isoformat()}\n"
        f"- Commit: `{_git_commit()}`\n"
        f"- Methods: {', '.join(methods)}\n\n"
        "Town05 is evaluated once, with the methods, configurations and checkpoints of this "
        "commit. Nothing was tuned on Town05.\n", encoding="utf-8")


# --------------------------------------------------------------------------- aggregation


def summarize(per_image: pd.DataFrame, timing_csv: str | Path | None = RESULTS / "timing.csv") -> pd.DataFrame:
    """One row per method: ``<metric>_mean``, ``<metric>_std_seeds`` (learned methods; NaN for
    one seed), ``<metric>_std_images``, ``n_seeds``, ``n_images`` and, if ``timing_csv`` exists,
    FP32 median ``ms`` and ``fps`` of the method's architecture."""
    metrics = [m for m in METRICS if m in per_image]
    per_seed = per_image.groupby(["method", "seed"])[metrics].agg(["mean", "std"])
    rows = []
    for method, g in per_seed.groupby(level="method"):
        row = {"method": method, "n_seeds": len(g),
               "n_images": int(per_image[per_image["method"] == method].groupby("seed").size().iloc[0])}
        for m in metrics:
            seed_means = g[(m, "mean")]
            row[f"{m}_mean"] = float(seed_means.mean())
            row[f"{m}_std_seeds"] = float(seed_means.std(ddof=1)) if len(g) > 1 else math.nan
            row[f"{m}_std_images"] = float(g[(m, "std")].mean())
        rows.append(row)
    out = pd.DataFrame(rows)
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    out = out.sort_values("method", key=lambda s: s.map(lambda m: order.get(m, len(order)))).reset_index(drop=True)
    timing = _timing(timing_csv)
    out["ms"] = out["method"].map(lambda m: timing.get(architecture(m), {}).get("median_ms", math.nan))
    out["fps"] = out["method"].map(lambda m: timing.get(architecture(m), {}).get("fps", math.nan))
    return out


def architecture(method: str) -> str:
    """Timing row of a method: ESPCN variants share one architecture per input type, the
    ablations included (``espcn_l1_rgbd_lindepth``, ``espcn_gan_rgbd+depth_zero``)."""
    base = method.split("+", 1)[0]
    if base in CLASSICAL:
        return base
    return "espcn_rgbd" if "rgbd" in base.split("_") else "espcn_rgb"


def _timing(path) -> dict:
    if not path or not Path(path).is_file():
        return {}
    t = pd.read_csv(path)
    t = t[t["precision"] == "fp32"] if "precision" in t else t
    return {r["method"]: r for r in t.to_dict("records")}


def _fmt(mean, std, digits):
    if math.isnan(mean):
        return "–"
    if math.isnan(std):
        return f"{mean:.{digits}f}"
    if 0 < std < 10 ** -digits:  # show at least one significant digit of a small std
        digits = min(6, math.ceil(-math.log10(std)))
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


DIGITS = {"psnr": 2, "ssim": 4, "lpips": 4, "sobel": 4, "rho": 3}
HEADERS = {"psnr": "PSNR (dB) ↑", "ssim": "SSIM ↑", "lpips": "LPIPS ↓", "sobel": "Sobel error ↓",
           "rho": "ρ (→ 1)"}


def markdown_table(main: pd.DataFrame, split: str) -> str:
    """Main results table. Learned methods: mean ± std over 3 seeds; classical methods (one
    deterministic seed): mean ± std over images, marked with †."""
    metrics = [m for m in METRICS if f"{m}_mean" in main]
    head = ["Method", *(HEADERS[m] for m in metrics), "ms (L4) ↓", "FPS ↑"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in main.to_dict("records"):
        classical = r["n_seeds"] == 1
        cells = [r["method"] + (" †" if classical else "")]
        for m in metrics:
            std = r[f"{m}_std_images"] if classical else r[f"{m}_std_seeds"]
            cells.append(_fmt(r[f"{m}_mean"], std, DIGITS[m]))
        cells += [_fmt(r["ms"], math.nan, 2), _fmt(r["fps"], math.nan, 0)]
        lines.append("| " + " | ".join(cells) + " |")
    town = {"val": "Town07 (validation)", "test": "Town05 (test)"}.get(split, split)
    n_img = int(main["n_images"].max()) if len(main) else 0
    lines += ["", f"{town}, {n_img} frames, ×2 (960×720 → 1920×1440). Learned methods: mean ± std "
              "over seeds 0, 1, 2 of the per-seed mean over images. † Classical methods are "
              "deterministic (one seed): ± is the std over images. ρ is the high-frequency energy "
              "ratio (1 = as much detail energy as the ground truth). Time: FP32 median on one "
              "NVIDIA L4, batch size 1, from `results/timing.csv`."]
    return "\n".join(lines) + "\n"


def write_summary(split="val", out_root=RESULTS, timing_csv=RESULTS / "timing.csv") -> pd.DataFrame:
    folder = results_dir(split, out_root)
    main = summarize(pd.read_csv(folder / "per_image.csv"), timing_csv)
    main.to_csv(folder / "main.csv", index=False)
    (folder / "main.md").write_text(markdown_table(main, split), encoding="utf-8")
    print((folder / "main.md").read_text(encoding="utf-8"), flush=True)
    return main


def main() -> None:
    from .data import DEPTH_MODES

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="per-image metrics -> results/<split>/per_image.csv")
    r.add_argument("--split", default="val", choices=["val", "test"])
    r.add_argument("--methods", nargs="+", default=list(METHOD_ORDER))
    r.add_argument("--checkpoints", nargs="+", default=None,
                   help="evaluate these checkpoint files instead (e.g. sweeps for #12)")
    r.add_argument("--from-png", default=None, help="read <dir>/<method>/<seed>/*.png instead")
    r.add_argument("--cache", default=None)
    r.add_argument("--device", default=None)
    r.add_argument("--limit", type=int, default=None, help="first N frames only (debug)")
    r.add_argument("--out", default=str(RESULTS))
    r.add_argument("--freeze", action="store_true", help="required once for --split test")
    r.add_argument("--depth", nargs="+", default=["real"], choices=DEPTH_MODES,
                   help="test-time depth of RGB-D checkpoints (#12): zero / shuffled are methods of their own")
    s = sub.add_parser("summarize", help="results/<split>/main.csv and main.md")
    s.add_argument("--split", default="val", choices=["val", "test"])
    s.add_argument("--out", default=str(RESULTS))
    s.add_argument("--timing", default=str(RESULTS / "timing.csv"))
    args = parser.parse_args()
    if args.cmd == "run":
        if args.checkpoints:
            import glob

            paths = sorted({p for pat in args.checkpoints for p in (glob.glob(pat) or [pat])})
            sources = checkpoint_sources(paths)
        else:
            sources = default_sources(args.methods)
        sources = with_depth_modes(sources, args.depth)
        run(args.split, sources, args.cache, args.device, args.out, args.from_png, args.limit, args.freeze)
    else:
        write_summary(args.split, args.out, args.timing)


if __name__ == "__main__":
    main()
