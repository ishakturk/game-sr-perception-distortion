"""Figures of the main results (issue #10), in English for the repo and Turkish for the report.

Owner: @Burakcanoztolan · Tracking issue: #10

Usage::

    python -m gamesr.figures --split val --lang en tr

Writes ``results/<split>/figures/<name>_<lang>.png``:

- ``pd_plane``        perception-distortion plane: PSNR vs LPIPS (one point per method,
                      seed std as error bars; colour = loss, marker = input)
- ``rho``             high-frequency energy ratio ρ per method with the ρ = 1 line
- ``speed_quality``   FP32 time per frame on the L4 vs LPIPS (needs ``results/timing.csv``)
- ``learning_curves`` Town07 validation PSNR-Y and LPIPS during training, from the committed
                      ``results/train/<method>/seed*/history.json`` (mean over seeds, min-max band)

Colour encodes the training loss (identity, fixed order: L1, L1 + VGG, L1 → GAN; classical
methods in neutral grey), marker / line style encodes the input (RGB vs RGB-D), so no
distinction relies on colour alone, and every point is also labelled directly.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import METHOD_ORDER, RESULTS, results_dir

# Reference categorical palette (light mode, slots 1-3 validate all pairs for scatter plots)
COLORS = {"classical": "#666666", "l1": "#257de0", "vgg": "#f47230", "gan": "#00b894"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
MARKERS = {"bicubic": "s", "lanczos_usm": "D", "rgb": "o", "rgbd": "^"}

LABELS = {
    "en": {
        "family": {"classical": "Classical", "l1": "L1", "vgg": "L1 + VGG", "gan": "L1 → GAN"},
        "input": {"rgb": "RGB input", "rgbd": "RGB-D input"},
        "method": {"bicubic": "Bicubic", "lanczos_usm": "Lanczos-3 + USM"},
        "psnr": "PSNR (dB), higher is better", "lpips": "LPIPS, lower is better",
        "rho": "High-frequency energy ratio ρ", "rho_line": "ρ = 1 (as much detail as the ground truth)",
        "ms": "Time per frame on NVIDIA L4, FP32 (ms, log scale)",
        "iteration": "Training iteration", "val_psnr": "Town07 PSNR-Y (dB)", "val_lpips": "Town07 LPIPS",
        "not_logged": "not logged\nduring this training", "better": "better",
        "town": {"val": "Town07 (validation)", "test": "Town05 (test)"},
        "t_pd": "Perception-distortion plane", "t_rho": "Detail energy above the LR Nyquist frequency",
        "t_speed": "Speed vs. perceptual quality", "t_lc": "Validation during training",
    },
    "tr": {
        "family": {"classical": "Klasik", "l1": "L1", "vgg": "L1 + VGG", "gan": "L1 → GAN"},
        "input": {"rgb": "RGB girdi", "rgbd": "RGB-D girdi"},
        "method": {"bicubic": "Bikübik", "lanczos_usm": "Lanczos-3 + USM"},
        "psnr": "PSNR (dB), yüksek daha iyi", "lpips": "LPIPS, düşük daha iyi",
        "rho": "Yüksek frekans enerji oranı ρ", "rho_line": "ρ = 1 (gerçek görüntü kadar detay)",
        "ms": "NVIDIA L4'te kare başına süre, FP32 (ms, log ölçek)",
        "iteration": "Eğitim iterasyonu", "val_psnr": "Town07 PSNR-Y (dB)", "val_lpips": "Town07 LPIPS",
        "not_logged": "bu eğitimde\nkaydedilmedi", "better": "daha iyi",
        "town": {"val": "Town07 (doğrulama)", "test": "Town05 (test)"},
        "t_pd": "Algı-bozulma düzlemi", "t_rho": "LR Nyquist frekansının üstündeki detay enerjisi",
        "t_speed": "Hız ve algısal kalite", "t_lc": "Eğitim sırasında doğrulama",
    },
}


def family(method: str) -> str:
    if not method.startswith("espcn_"):
        return "classical"
    return method.split("_")[1]


def input_of(method: str) -> str | None:
    return None if family(method) == "classical" else method.rsplit("_", 1)[1]


def marker(method: str) -> str:
    return MARKERS.get(method) or MARKERS[input_of(method)]


def label(method: str, lang: str) -> str:
    L = LABELS[lang]
    if family(method) == "classical":
        return L["method"].get(method, method)
    return f"{L['family'][family(method)]} ({'RGB-D' if input_of(method) == 'rgbd' else 'RGB'})"


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT)


def _legend(ax, lang, methods, loc="best"):
    from matplotlib.lines import Line2D

    L = LABELS[lang]
    fams = [f for f in ("classical", "l1", "vgg", "gan") if any(family(m) == f for m in methods)]
    handles = [Line2D([], [], color=COLORS[f], marker="o" if f != "classical" else "s", linestyle="",
                      markersize=8, label=L["family"][f]) for f in fams]
    for inp in ("rgb", "rgbd"):
        if any(input_of(m) == inp for m in methods):
            handles.append(Line2D([], [], color=TEXT_2, marker=MARKERS[inp], linestyle="", markersize=8,
                                  markerfacecolor="white", label=L["input"][inp]))
    ax.legend(handles=handles, loc=loc, frameon=False, fontsize=9, labelcolor=TEXT)


def _err(row, col):
    """Seed std of a ``<metric>_mean`` column (0 for one-seed methods and for ``ms``)."""
    v = row.get(col.replace("_mean", "_std_seeds"), math.nan) if col.endswith("_mean") else math.nan
    return 0.0 if v is None or (isinstance(v, float) and math.isnan(v)) else v


def _scatter(ax, main, x, y, lang, xerr=True, split_sides=False):
    """``split_sides``: RGB labels left of the point, RGB-D right (methods sharing one x)."""
    for r in main.to_dict("records"):
        m = r["method"]
        ax.errorbar(r[x], r[y], xerr=_err(r, x) if xerr else None, yerr=_err(r, y), fmt="none",
                    ecolor=COLORS[family(m)], elinewidth=1, capsize=0, zorder=2)
        ax.scatter(r[x], r[y], s=70, marker=marker(m), color=COLORS[family(m)], edgecolors="white",
                   linewidths=2, zorder=3)
        # RGB-D labels below their point, others above: RGB / RGB-D pairs often nearly coincide
        rgbd = input_of(m) == "rgbd"
        if split_sides and input_of(m) == "rgb":
            ax.annotate(label(m, lang), (r[x], r[y]), xytext=(-9, -3), textcoords="offset points",
                        fontsize=8, color=TEXT, ha="right")
        else:
            ax.annotate(label(m, lang), (r[x], r[y]), xytext=(7, -13 if rgbd and not split_sides else 5 if not
                        split_sides else -3), textcoords="offset points", fontsize=8, color=TEXT)


def _save(fig, folder: Path, name: str, lang: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}_{lang}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def pd_plane(main, split, lang, folder):
    import matplotlib.pyplot as plt

    L = LABELS[lang]
    fig, ax = plt.subplots(figsize=(7, 5))
    _style(ax)
    _scatter(ax, main, "psnr_mean", "lpips_mean", lang)
    ax.set_xlabel(L["psnr"], color=TEXT)
    ax.set_ylabel(L["lpips"], color=TEXT)
    ax.set_title(f"{L['t_pd']} · {L['town'].get(split, split)}", color=TEXT, loc="left", fontsize=11)
    ax.annotate(L["better"], xy=(0.97, 0.04), xytext=(0.82, 0.16), xycoords="axes fraction",
                textcoords="axes fraction", color=TEXT_2, fontsize=9,
                arrowprops={"arrowstyle": "->", "color": TEXT_2})
    _legend(ax, lang, main["method"], loc="upper left")
    return _save(fig, folder, "pd_plane", lang)


def rho_bars(main, split, lang, folder):
    import matplotlib.pyplot as plt

    L = LABELS[lang]
    rows = main.to_dict("records")[::-1]  # first method on top
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(rows) + 1.4))
    _style(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(rows))
    for i, r in enumerate(rows):
        m = r["method"]
        ax.barh(i, r["rho_mean"], height=0.62, color=COLORS[family(m)], edgecolor="white", linewidth=2,
                hatch="//" if input_of(m) == "rgbd" else None, xerr=_err(r, "rho_mean"),
                error_kw={"ecolor": TEXT_2, "elinewidth": 1})
        end = r["rho_mean"] + _err(r, "rho_mean")
        ax.text(end + 0.015, i, f"{r['rho_mean']:.3f}", va="center", fontsize=8, color=TEXT)
    ax.axvline(1.0, color=TEXT, linestyle="--", linewidth=1)
    ax.text(0.985, -0.55, L["rho_line"], fontsize=8, color=TEXT, va="center", ha="right")
    ax.set_yticks(y, [label(r["method"], lang) for r in rows], color=TEXT, fontsize=9)
    ax.set_xlim(0, max(1.1, main["rho_mean"].max() * 1.15))
    ax.set_ylim(-1, len(rows) - 0.5)
    ax.set_xlabel(L["rho"], color=TEXT)
    ax.set_title(f"{L['t_rho']} · {L['town'].get(split, split)}", color=TEXT, loc="left", fontsize=11)
    return _save(fig, folder, "rho", lang)


def speed_quality(main, split, lang, folder):
    import matplotlib.pyplot as plt

    if "ms" not in main or main["ms"].isna().all():
        print("skip speed_quality: no results/timing.csv yet (#6)", flush=True)
        return None
    L = LABELS[lang]
    d = main.dropna(subset=["ms"])
    fig, ax = plt.subplots(figsize=(7, 5))
    _style(ax)
    _scatter(ax, d, "ms", "lpips_mean", lang, xerr=False, split_sides=True)
    ax.set_xscale("log")
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(L["ms"], color=TEXT)
    ax.set_ylabel(L["lpips"], color=TEXT)
    ax.set_title(f"{L['t_speed']} · {L['town'].get(split, split)}", color=TEXT, loc="left", fontsize=11)
    _legend(ax, lang, d["method"], loc="lower left")
    return _save(fig, folder, "speed_quality", lang)


def load_histories(root=RESULTS / "train", methods=METHOD_ORDER) -> dict[str, list[pd.DataFrame]]:
    """``{method: [val history per seed]}`` from the committed ``history.json`` files."""
    out = {}
    for m in methods:
        dfs = []
        for p in sorted((Path(root) / m).glob("seed*/history.json")):
            val = pd.DataFrame(json.loads(p.read_text(encoding="utf-8"))["val"])
            if not val.empty:
                dfs.append(val.set_index("iteration"))
        if dfs:
            out[m] = dfs
    return out


def learning_curves(histories, lang, folder):
    import matplotlib.pyplot as plt

    L = LABELS[lang]
    fams = [f for f in ("l1", "vgg", "gan") if any(family(m) == f for m in histories)]
    if not fams:
        print("skip learning_curves: no history.json found", flush=True)
        return None
    keys = [("val_psnr_y", "val_psnr")]
    if any(all("val_lpips" in d for d in dfs) for dfs in histories.values()):
        keys.append(("val_lpips", "val_lpips"))
    fig, axes = plt.subplots(len(keys), len(fams), figsize=(4.2 * len(fams), 3.1 * len(keys) + 0.4), squeeze=False)
    for j, f in enumerate(fams):
        for i, (key, ylabel) in enumerate(keys):
            ax = axes[i, j]
            _style(ax)
            drawn = False
            for m, dfs in histories.items():
                if family(m) != f or not all(key in d for d in dfs):
                    continue
                stack = pd.concat([d[key] for d in dfs], axis=1)
                style = "--" if input_of(m) == "rgbd" else "-"
                ax.fill_between(stack.index, stack.min(axis=1), stack.max(axis=1), color=COLORS[f], alpha=0.15,
                                linewidth=0)
                ax.plot(stack.index, stack.mean(axis=1), style, color=COLORS[f], linewidth=2,
                        label=L["input"][input_of(m)])
                drawn = True
            if not drawn:
                ax.text(0.5, 0.5, L["not_logged"], ha="center", va="center", transform=ax.transAxes,
                        color=TEXT_2, fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
            if i == 0:
                ax.set_title(L["family"][f], color=TEXT, fontsize=11, loc="left")
                if drawn:
                    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
            if j == 0:
                ax.set_ylabel(L[ylabel], color=TEXT)
            if i == len(keys) - 1:
                ax.set_xlabel(L["iteration"], color=TEXT)
    fig.suptitle(L["t_lc"], color=TEXT, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    return _save(fig, folder, "learning_curves", lang)


def make_all(split="val", langs=("en", "tr"), out_root=RESULTS, train_root=RESULTS / "train") -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    folder = results_dir(split, out_root)
    main = pd.read_csv(folder / "main.csv")
    histories = load_histories(train_root) if split == "val" else {}
    paths = []
    for lang in langs:
        paths += [pd_plane(main, split, lang, folder / "figures"), rho_bars(main, split, lang, folder / "figures"),
                  speed_quality(main, split, lang, folder / "figures")]
        if histories:
            paths.append(learning_curves(histories, lang, folder / "figures"))
    paths = [p for p in paths if p is not None]
    for p in paths:
        print("wrote", p, flush=True)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--lang", nargs="+", default=["en", "tr"], choices=sorted(LABELS))
    parser.add_argument("--out", default=str(RESULTS))
    args = parser.parse_args()
    make_all(args.split, args.lang, args.out)


if __name__ == "__main__":
    main()
