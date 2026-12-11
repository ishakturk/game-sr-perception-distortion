"""Mask-based failure analysis: thin structures, distant regions, worst cases.

Owner: @Burakcanoztolan · Tracking issue: #11

Regions (HR pixels, from the cached HR segmentation and HR depth of val/test frames):

- ``all``: every pixel (the numbers of the main table, without LPIPS).
- ``sky``: segmentation class *sky* or depth at the far plane. ``non_sky``: the rest.
- ``thin``: thin structures, i.e. *pole*, *traffic light* and *traffic sign* pixels that a
  morphological opening with a ``THIN_OPEN_PX`` square removes (parts narrower than that; the
  pole class also covers thick girders and pillars, see ``docs/data.md``), dilated by
  ``THIN_DILATE_PX`` so that the edges around them, where the errors are, are included.
- ``distant``: non-sky pixels at or beyond the ``DISTANT_QUANTILE`` depth quantile of the frame.
- ``depth_<a>-<b>m``: non-sky pixels in fixed depth bins (``DEPTH_BINS``).

Per-region PSNR (Y), Sobel error and rho come from :func:`gamesr.metrics.region_metrics`.
Over frames, PSNR and Sobel are averaged per frame (frames without pixels in a region are
skipped); rho is pooled, ``sum E_pred / sum E_gt`` over the frames, because small regions
give unstable per-frame ratios. Then mean +- std over seeds, as in the main table.

Outputs in ``results/failure/<split>/``: ``regions_per_image.csv`` (resumable),
``regions.csv`` / ``regions.md``, ``depth_bins_<lang>.png`` and the worst-frame figures
``worst_<method>_<criterion>_<lang>.jpg``.

    python -m gamesr.analysis regions --split val
    python -m gamesr.analysis summarize --split val --lang en tr
    python -m gamesr.analysis worst --split val --lang en tr
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import evaluate as E
from . import metrics as M
from .data import DEPTH_FAR_M, SKY_ID, THIN_CLASS_IDS

THIN_OPEN_PX = 7
THIN_DILATE_PX = 2
DISTANT_QUANTILE = 0.9
DEPTH_BINS = (0, 5, 10, 20, 40, 80, 160, 999)  # metres; the sky is at 1000
SKY_DEPTH_M = DEPTH_FAR_M - 1
MAIN_REGIONS = ("all", "non_sky", "thin", "distant", "sky")
KEY_METHODS = ("espcn_l1_rgb", "espcn_vgg_rgb", "espcn_gan_rgb")
SHOW_METHODS = ("bicubic", "espcn_l1_rgb", "espcn_vgg_rgb", "espcn_gan_rgb")
CRITERIA = ("lpips", "logrho")
TEXT_DARK = "#191919"
SUMS = ("n", "sse", "sobel_sum", "e_pred", "e_gt")
REGION_COLUMNS = ("split", "method", "seed", "frame_id", "region", "psnr", "sobel", "rho", *SUMS)


def failure_dir(split: str, root: str | Path = E.RESULTS) -> Path:
    return Path(root) / "failure" / split


def bin_names(edges=DEPTH_BINS) -> list[str]:
    return [f"depth_{a:03d}-{b:03d}m" for a, b in zip(edges[:-1], edges[1:])]


# --------------------------------------------------------------------------- masks


def _dilate(m: torch.Tensor, r: int) -> torch.Tensor:
    if r <= 0:
        return m
    return F.max_pool2d(m[None, None].float(), 2 * r + 1, stride=1, padding=r)[0, 0] > 0.5


def _erode(m: torch.Tensor, r: int) -> torch.Tensor:
    return ~_dilate(~m, r)


def _tensor(x, dtype, device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(np.array(x), device=device).to(dtype)


def thin_mask(seg, open_px: int = THIN_OPEN_PX, dilate_px: int = THIN_DILATE_PX, device=None) -> torch.Tensor:
    """Pole / traffic light / traffic sign pixels narrower than ``open_px``, dilated."""
    seg = _tensor(seg, torch.uint8, device)
    m = torch.isin(seg, torch.tensor(sorted(THIN_CLASS_IDS.values()), dtype=seg.dtype, device=seg.device))
    r = open_px // 2
    thick = _dilate(_erode(m, r), r)  # opening: what a (2r+1) square fits into
    return _dilate(m & ~thick, dilate_px)


def sky_mask(seg, depth, device=None) -> torch.Tensor:
    seg, depth = _tensor(seg, torch.uint8, device), _tensor(depth, torch.float32, device)
    return (seg == SKY_ID) | (depth >= SKY_DEPTH_M)


# Every pixel gets one region code: bits 0-2 the depth bin (7 = sky), bit 3 thin, bit 4 distant.
N_CODES = 32
_SKY_CODE, _THIN_BIT, _DISTANT_BIT = 7, 8, 16


def region_codes(seg, depth, edges=DEPTH_BINS, quantile: float = DISTANT_QUANTILE, device=None) -> torch.Tensor:
    """Region code map ``(H, W)`` uint8 of one frame (see :data:`REGIONS`)."""
    assert len(edges) - 1 <= _SKY_CODE, "at most 7 depth bins"
    depth = _tensor(depth, torch.float32, device)
    sky = sky_mask(seg, depth, depth.device)
    ground = ~sky
    code = torch.full(depth.shape, _SKY_CODE, dtype=torch.uint8, device=depth.device)
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        code[ground & (depth >= a) & (depth < b)] = k
    code[thin_mask(seg, device=depth.device)] += _THIN_BIT
    if ground.any():
        far = torch.quantile(depth[ground][:: max(1, int(ground.sum()) // 1_000_000)], quantile)
        code[ground & (depth >= far)] += _DISTANT_BIT
    return code


def _regions(edges=DEPTH_BINS) -> dict[str, np.ndarray]:
    """``{region: bool vector over the codes}``."""
    c = np.arange(N_CODES)
    b = c & 7
    out = {"all": np.ones(N_CODES, bool), "non_sky": b != _SKY_CODE, "sky": b == _SKY_CODE,
           "thin": (c & _THIN_BIT) > 0, "distant": (c & _DISTANT_BIT) > 0}
    out.update({name: b == k for k, name in enumerate(bin_names(edges))})
    return out


REGIONS = _regions()


def region_masks(seg, depth, edges=DEPTH_BINS, quantile: float = DISTANT_QUANTILE) -> dict:
    """All regions of one frame: ``{name: bool tensor (H, W) or None}`` (``None`` = all)."""
    code = region_codes(seg, depth, edges, quantile).long()
    return {name: None if name == "all" else torch.as_tensor(sel)[code] for name, sel in _regions(edges).items()}


# --------------------------------------------------------------------------- per-region metrics

_CODE_CACHE: dict = {}


def _frame_codes(ds, n, device) -> list[torch.Tensor]:
    """Region codes of the first ``n`` frames, computed once per process (CPU uint8)."""
    key = (str(ds.cache_dir), ds.split, n)
    if key not in _CODE_CACHE:
        a = ds.arrays
        if "hr_seg" not in a or "hr_depth" not in a:
            raise SystemExit(f"the {ds.split} cache has no HR segmentation / depth (only val and test do)")
        _CODE_CACHE.clear()
        _CODE_CACHE[key] = [region_codes(a["hr_seg"][i], a["hr_depth"][i], device=device).cpu() for i in range(n)]
    return _CODE_CACHE[key]


def score_regions(method, seed, source, split="val", cache_dir=None, device=None, limit=None) -> list[dict]:
    """Per-frame, per-region metrics of one (method, seed), computed on the fly."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_depth, depth_norm, fn = E._predictor(source, device)
    ds, n = E._frames(split, cache_dir, use_depth, depth_norm, limit)
    codes = _frame_codes(ds, n, device)
    sel = {name: torch.as_tensor(v, dtype=torch.float64) for name, v in REGIONS.items()}
    rows = []
    with torch.inference_mode():
        for i in range(n):
            item = ds[i]
            lr = torch.from_numpy(item["lr"])[None].to(device)
            hr = torch.from_numpy(item["hr"]).to(device)
            sums = M.region_sums(E._quantise(fn(lr)), hr, codes[i].to(device), N_CODES)
            for region, s in sel.items():
                vals = M.metrics_from_sums(*(sums @ s).tolist())
                rows.append({"split": split, "method": method, "seed": seed,
                             "frame_id": item["frame_id"], "region": region, **vals})
    return rows


def run_regions(split="val", sources=None, cache_dir=None, device=None, out_root=E.RESULTS,
                limit=None, freeze=False) -> Path:
    """Append per-region metrics to ``regions_per_image.csv``; resumable per (method, seed)."""
    if split == "test":
        E._check_freeze(out_root, freeze, sources)
    sources = E.default_sources() if sources is None else sources
    out = failure_dir(split, out_root) / "regions_per_image.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(out) if out.is_file() else pd.DataFrame(columns=REGION_COLUMNS)
    _, n_frames = E._frames(split, cache_dir, limit=limit)
    for method, seed, source in sources:
        sel = (df["method"] == method) & (df["seed"] == seed)
        if df.loc[sel, "frame_id"].nunique() >= n_frames:
            print(f"{method} seed {seed}: already analysed", flush=True)
            continue
        new = pd.DataFrame(score_regions(method, seed, source, split, cache_dir, device, limit))
        df = new if df.empty else pd.concat([df[~sel], new], ignore_index=True)
        df.to_csv(out, index=False, float_format="%.7g")
        s = summarize_regions(new).set_index("region")
        print(f"{method} seed {seed}: " + "  ".join(
            f"{r} psnr {s.loc[r, 'psnr_mean']:.2f} rho {s.loc[r, 'rho_mean']:.3f}"
            for r in ("all", "thin", "distant") if r in s.index), flush=True)
    return out


def summarize_regions(per_image: pd.DataFrame) -> pd.DataFrame:
    """Mean +- std over seeds per (method, region); see the module docstring."""
    d = per_image.copy()
    d = d[d["n"] > 0]
    per_seed = d.groupby(["method", "region", "seed"]).agg(
        psnr=("psnr", "mean"), sobel=("sobel", "mean"), e_pred=("e_pred", "sum"), e_gt=("e_gt", "sum"),
        n=("n", "sum"), n_frames=("frame_id", "nunique")).reset_index()
    per_seed["rho"] = per_seed["e_pred"] / per_seed["e_gt"]
    total = d[d["region"] == "all"].groupby(["method", "seed"])["n"].sum().rename("n_all")
    per_seed = per_seed.join(total, on=["method", "seed"])
    per_seed["px_share"] = per_seed["n"] / per_seed["n_all"]
    g = per_seed.groupby(["method", "region"])
    out = g[["psnr", "sobel", "rho"]].mean().add_suffix("_mean")
    std = g[["psnr", "sobel", "rho"]].std(ddof=1).add_suffix("_std_seeds")
    out = out.join(std).join(g[["px_share", "n_frames"]].mean()).join(g["seed"].nunique().rename("n_seeds"))
    out = out.reset_index()
    order = {m: i for i, m in enumerate(E.METHOD_ORDER)}
    regions = list(MAIN_REGIONS) + bin_names()
    out["_m"] = out["method"].map(lambda m: order.get(m, len(order)))
    out["_r"] = out["region"].map(lambda r: regions.index(r) if r in regions else len(regions))
    return out.sort_values(["_m", "_r"]).drop(columns=["_m", "_r"]).reset_index(drop=True)


def markdown_regions(summary: pd.DataFrame, split: str) -> str:
    regions = [r for r in MAIN_REGIONS if r in set(summary["region"])]
    share = summary[summary["region"].isin(regions)].groupby("region")["px_share"].mean()
    lines = []
    for metric, title, digits in (("psnr", "PSNR-Y (dB) ↑", 2), ("sobel", "Sobel error ↓", 4),
                                  ("rho", "ρ (→ 1), pooled over frames", 3)):
        lines += [f"**{title}**", "",
                  "| Method | " + " | ".join(f"{r} ({100 * share[r]:.1f} % px)" for r in regions) + " |",
                  "|---" * (len(regions) + 1) + "|"]
        for m, grp in summary.groupby("method", sort=False):
            g = grp.set_index("region")
            cells = []
            for r in regions:
                if r not in g.index:
                    cells.append("–")
                    continue
                mean, std = g.loc[r, f"{metric}_mean"], g.loc[r, f"{metric}_std_seeds"]
                cells.append(E._fmt(mean, std, digits))
            lines.append(f"| {m}{' †' if m in E.CLASSICAL else ''} | " + " | ".join(cells) + " |")
        lines.append("")
    town = {"val": "Town07 (validation)", "test": "Town05 (test)"}.get(split, split)
    lines.append(f"{town}. Learned methods: mean ± std over seeds 0, 1, 2. † one deterministic seed. "
                 f"thin: pole / traffic light / traffic sign parts narrower than {THIN_OPEN_PX} HR px, "
                 f"dilated by {THIN_DILATE_PX} px; distant: non-sky pixels beyond the "
                 f"{int(100 * DISTANT_QUANTILE)}th depth percentile of each frame; % px: share of the "
                 "frame's pixels.")
    return "\n".join(lines) + "\n"


def write_summary(split="val", out_root=E.RESULTS, langs=("en", "tr")) -> pd.DataFrame:
    folder = failure_dir(split, out_root)
    summary = summarize_regions(pd.read_csv(folder / "regions_per_image.csv"))
    summary.to_csv(folder / "regions.csv", index=False, float_format="%.6g")
    md = markdown_regions(summary, split)
    (folder / "regions.md").write_text(md, encoding="utf-8")
    print(md)
    for lang in langs:
        print("wrote", depth_plot(summary, split, lang, folder))
    return summary


# --------------------------------------------------------------------------- figures

TXT = {
    "en": {"depth": "Depth (m, sky excluded)", "psnr": "PSNR-Y (dB)", "rho": "ρ (log scale)",
           "sobel": "Sobel error", "t_depth": "Error vs. depth", "input": "LR input", "gt": "Ground truth",
           "frame": "Frame (crop marked)", "rhomap": "local log₂ ρ",
           "crit": {"lpips": "highest LPIPS", "logrho": "largest |log ρ|"}, "worst": "Worst frames"},
    "tr": {"depth": "Derinlik (m, gökyüzü hariç)", "psnr": "PSNR-Y (dB)", "rho": "ρ (log ölçek)",
           "sobel": "Sobel hatası", "t_depth": "Derinliğe göre hata", "input": "LR girdi", "gt": "Gerçek görüntü",
           "frame": "Kare (kırpma işaretli)", "rhomap": "yerel log₂ ρ",
           "crit": {"lpips": "en yüksek LPIPS", "logrho": "en büyük |log ρ|"}, "worst": "En kötü kareler"},
}


def depth_plot(summary: pd.DataFrame, split: str, lang: str, folder: Path) -> Path:
    """PSNR, Sobel error and rho per depth bin, one line per method."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import figures as Fg

    T, L = TXT[lang], Fg.LABELS[lang]
    bins = bin_names()
    d = summary[summary["region"].isin(bins)]
    ticks = [f"{a}–{b}" if b < 999 else f"{a}+" for a, b in zip(DEPTH_BINS[:-1], DEPTH_BINS[1:])]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, metric in zip(axes, ("psnr", "sobel", "rho")):
        for m, grp in d.groupby("method", sort=False):
            g = grp.set_index("region").reindex(bins)
            x = np.arange(len(bins))
            ax.plot(x, g[f"{metric}_mean"], color=Fg.COLORS[Fg.family(m)], marker=Fg.marker(m), markersize=5,
                    linestyle="--" if Fg.input_of(m) == "rgbd" else "-", linewidth=1.6, label=Fg.label(m, lang))
        if metric == "rho":
            ax.set_yscale("log")
            ax.axhline(1, color=TEXT_DARK, linewidth=1, linestyle=":")
        ax.set_xticks(np.arange(len(bins)), ticks, fontsize=8)
        ax.set_xlabel(T["depth"], color=Fg.TEXT)
        ax.set_title(T[metric], loc="left", color=Fg.TEXT, fontsize=11)
        Fg._style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(f"{T['t_depth']} · {L['town'].get(split, split)}", x=0.01, ha="left", color=Fg.TEXT)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9,
               labelcolor=Fg.TEXT)
    return Fg._save(fig, folder, "depth_bins", lang)



def worst_frames(per_image: pd.DataFrame, method: str, criterion: str, k: int = 5) -> list[str]:
    """Frame ids with the highest LPIPS or the largest |log rho| (mean over seeds)."""
    d = per_image[per_image["method"] == method].groupby("frame_id")[["lpips", "rho"]].mean()
    score = d["lpips"] if criterion == "lpips" else np.log(d["rho"]).abs()
    return list(score.sort_values(ascending=False).index[:k])


def _box(x: torch.Tensor, r: int) -> torch.Tensor:
    return F.avg_pool2d(x[None, None], 2 * r + 1, stride=1, padding=r, count_include_pad=False)[0, 0]


def crop_centre(pred, gt, sky, criterion: str, size: int) -> tuple[int, int]:
    """Top-left corner of the ``size`` square where ``pred`` is worst (outside the sky)."""
    p, g, _ = M._prepare(pred, gt, None)
    if criterion == "lpips":
        err = (M.rgb_to_y(p) - M.rgb_to_y(g))[0, 0] ** 2
        score = _box(err, size // 2)
    else:
        lp, lg = M.highpass(M.rgb_to_luma(p))[0, 0] ** 2, M.highpass(M.rgb_to_luma(g))[0, 0] ** 2
        ep, eg = _box(lp, size // 2), _box(lg, size // 2)
        score = (torch.log2((ep + 1e-8) / (eg + 1e-8))).abs() * (eg > eg.median())
    score = score.masked_fill(_dilate(sky.to(score.device), size // 2), -1)
    h, w = score.shape
    score[: size // 2], score[h - size // 2:], score[:, : size // 2], score[:, w - size // 2:] = -1, -1, -1, -1
    cy, cx = divmod(int(score.argmax()), w)
    return cy - size // 2, cx - size // 2


def worst_figure(split, method, criterion, frames, cache_dir=None, device=None, langs=("en", "tr"),
                 out_root=E.RESULTS, repo=E.REPO, size: int = 160) -> list[Path]:
    """One row per frame: frame overview | LR input | GT | methods (crops) | local log2 rho."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from . import figures as Fg
    from .data import FrameDataset

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    show = list(dict.fromkeys([*SHOW_METHODS, method]))
    srcs = {m: s for m, s_, s in E.default_sources(show, repo) if s_ == 0}
    preds = {m: E._predictor(srcs[m], device) for m in show}
    rgb = FrameDataset(cache_dir, split)
    rgbd = FrameDataset(cache_dir, split, use_depth=True)
    index = {f: i for i, f in enumerate(rgb.frame_ids)}
    rows = []
    with torch.inference_mode():
        for f in frames:
            i = index[f]
            hr = torch.from_numpy(rgb[i]["hr"]).to(device)
            out = {}
            for m, (use_depth, _, fn) in preds.items():
                lr = torch.from_numpy((rgbd if use_depth else rgb)[i]["lr"][: 4 if use_depth else 3])[None]
                out[m] = E._quantise(fn(lr.to(device)))
            sky = sky_mask(rgb.arrays["hr_seg"][i], rgb.arrays["hr_depth"][i], device)
            y, x = crop_centre(out[method], hr, sky, criterion, size)
            rmap = np.log2(M.hf_ratio_map(out[method], hr))
            lr_np = rgb[i]["lr"][:3].transpose(1, 2, 0)
            rows.append({"frame": f, "y": y, "x": x, "hr": hr.permute(1, 2, 0).cpu().numpy(),
                         "lr": lr_np, "out": {m: t.permute(1, 2, 0).float().cpu().numpy() for m, t in out.items()},
                         "rmap": rmap})
    paths = []
    for lang in langs:
        T = TXT[lang]
        cols = 3 + len(show) + 1
        fig, axes = plt.subplots(len(rows), cols, figsize=(1.9 * cols, 1.95 * len(rows) + 0.6), squeeze=False)
        for r, row in enumerate(rows):
            y, x, s = row["y"], row["x"], size
            panels = [("frame", row["hr"]), ("input", row["lr"][y // 2:(y + s) // 2, x // 2:(x + s) // 2]),
                      ("gt", row["hr"][y:y + s, x:x + s])]
            panels += [(m, row["out"][m][y:y + s, x:x + s]) for m in show]
            for c, (name, img) in enumerate(panels):
                ax = axes[r, c]
                ax.imshow(np.clip(img, 0, 1), interpolation="nearest")
                if name == "frame":
                    ax.add_patch(Rectangle((x, y), s, s, fill=False, edgecolor="#ffd400", linewidth=1.5))
                    ax.set_ylabel(row["frame"].replace("_town07", "").replace("_town05", ""), fontsize=6,
                                  color=Fg.TEXT)
                if r == 0:
                    title = T.get(name) if name in ("frame", "input", "gt") else Fg.label(name, lang)
                    ax.set_title(title, fontsize=8, color=Fg.TEXT, fontweight="bold" if name == method else None)
            ax = axes[r, cols - 1]
            im = ax.imshow(row["rmap"][y:y + s, x:x + s], cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest")
            if r == 0:
                ax.set_title(T["rhomap"], fontsize=8, color=Fg.TEXT)
            for ax in axes[r]:
                ax.set_xticks([]), ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
        cax = axes[-1, cols - 1].inset_axes([0.05, -0.16, 0.9, 0.06])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-3, 0, 3])
        cb.ax.set_xticklabels(["−3 blur" if lang == "en" else "−3 bulanık", "0",
                               "+3 extra" if lang == "en" else "+3 fazla"])
        cb.ax.tick_params(labelsize=6, length=2)
        cb.outline.set_visible(False)
        fig.suptitle(f"{T['worst']} · {Fg.label(method, lang)} · {T['crit'][criterion]} · "
                     f"{Fg.LABELS[lang]['town'].get(split, split)}", x=0.01, ha="left", fontsize=10, color=Fg.TEXT)
        folder = failure_dir(split, out_root)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"worst_{method}_{criterion}_{lang}.jpg"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white", pil_kwargs={"quality": 88})
        plt.close(fig)
        paths.append(path)
    return paths


def make_worst(split="val", methods=KEY_METHODS, criteria=CRITERIA, k=5, cache_dir=None, device=None,
               langs=("en", "tr"), out_root=E.RESULTS) -> list[Path]:
    per_image = pd.read_csv(E.results_dir(split, out_root) / "per_image.csv")
    paths, chosen = [], []
    for m in methods:
        for c in criteria:
            frames = worst_frames(per_image, m, c, k)
            chosen += [{"method": m, "criterion": c, "rank": i + 1, "frame_id": f} for i, f in enumerate(frames)]
            paths += worst_figure(split, m, c, frames, cache_dir, device, langs, out_root)
            print(f"{m} / {c}: " + ", ".join(frames), flush=True)
    pd.DataFrame(chosen).to_csv(failure_dir(split, out_root) / "worst_frames.csv", index=False)
    return paths


# --------------------------------------------------------------------------- CLI


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("regions", help="per-region metrics of every method -> regions_per_image.csv")
    r.add_argument("--methods", nargs="+", default=list(E.METHOD_ORDER))
    for p in (r,):
        p.add_argument("--split", default="val", choices=("val", "test"))
        p.add_argument("--cache", default=None)
        p.add_argument("--device", default=None)
        p.add_argument("--limit", type=int, default=None)
        p.add_argument("--freeze", action="store_true")
    s = sub.add_parser("summarize", help="regions.csv / regions.md and the depth-bin figure")
    s.add_argument("--split", default="val", choices=("val", "test"))
    s.add_argument("--lang", nargs="+", default=["en", "tr"])
    w = sub.add_parser("worst", help="worst-frame figures of the key methods")
    w.add_argument("--split", default="val", choices=("val", "test"))
    w.add_argument("--methods", nargs="+", default=list(KEY_METHODS))
    w.add_argument("--k", type=int, default=5)
    w.add_argument("--lang", nargs="+", default=["en", "tr"])
    w.add_argument("--cache", default=None)
    w.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.cmd == "regions":
        run_regions(a.split, E.default_sources(a.methods), a.cache, a.device, limit=a.limit, freeze=a.freeze)
    elif a.cmd == "summarize":
        write_summary(a.split, langs=a.lang)
    else:
        for p in make_worst(a.split, a.methods, k=a.k, cache_dir=a.cache, device=a.device, langs=a.lang):
            print("wrote", p)


if __name__ == "__main__":
    main()
