"""Ablation figures and tables (#12).

Owner: @ishakturk · Tracking issue: #12

``lambda-curve`` draws the λ sweeps of the perceptual (#8) and the adversarial (#9) loss in the
perception-distortion plane, PSNR-Y against LPIPS, from the committed sweep results
(``results/sweep/{vgg,gan}_lambda.csv``: Town07, RGB, seed 0, LPIPS-selected checkpoints)::

    python -m gamesr.ablation lambda-curve --lang en tr

writes ``results/ablation/lambda_curve.png`` (English, repository) and
``results/ablation/lambda_curve_tr.png`` (Turkish, report and slides).

``depth-table`` summarises the depth ablation scored by the evaluation (#10) with
``--depth real zero shuffled --out results/ablation`` (``gamesr.evaluate``): for every RGB-D
method the ``real`` scores (mean ± std over seeds) and, for ``zero`` and ``shuffled``, the
change against ``real`` (mean ± std over seeds of the per-seed differences), plus linear
against log depth normalisation::

    python -m gamesr.ablation depth-table --split test

writes ``results/ablation/depth_test.csv`` and ``depth_test.md``.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SWEEP = REPO / "results" / "sweep"
OUT = REPO / "results" / "ablation"

# The loss colours of the main figures (gamesr.figures.COLORS), so a loss has one colour in the
# whole report. Text stays in text inks, never in series colours.
COLOURS = {"l1": "#257de0", "vgg": "#f47230", "gan": "#00b894"}
INK, INK_2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"

TEXT = {
    "en": {"title": "λ sweeps in the perception-distortion plane",
           "subtitle": "Town07 (validation), RGB, seed 0, LPIPS-selected checkpoints",
           "x": "LPIPS (lower is better)", "y": "PSNR-Y, dB (higher is better)",
           "vgg": "L1 + λ·VGG", "gan": "L1 → GAN, λ_adv", "l1": "L1 (λ = 0)", "decimal": "."},
    "tr": {"title": "Algı-bozulma düzleminde λ taraması",
           "subtitle": "Town07 (doğrulama), RGB, tohum 0, LPIPS ile seçilen kontrol noktaları",
           "x": "LPIPS (düşük daha iyi)", "y": "PSNR-Y, dB (yüksek daha iyi)",
           "vgg": "L1 + λ·VGG", "gan": "L1 → GAN, λ_adv", "l1": "L1 (λ = 0)", "decimal": ","},
}
# Offset (points) and alignment of the λ labels; the GAN points with λ_adv ≤ 0.01 sit next to L1.
LABEL_OFFSET = {("vgg", 0.01): (-9, 4, "right"), ("vgg", 0.1): (-9, 0, "right"), ("vgg", 1.0): (9, 0, "left"),
                ("gan", 0.001): (9, -12, "left"), ("gan", 0.01): (9, 4, "left"), ("gan", 0.1): (-9, -8, "right")}
# Direct series labels (data coordinates), next to the middle of each curve.
SERIES_LABEL = {"vgg": (0.1185, 30.245, "left"), "gan": (0.1318, 30.08, "left")}


def load_sweeps(sweep_dir: Path = SWEEP) -> dict[str, pd.DataFrame]:
    return {k: pd.read_csv(sweep_dir / f"{k}_lambda.csv").sort_values("lambda") for k in ("vgg", "gan")}


def _number(x: float, decimal: str) -> str:
    return f"{x:g}".replace(".", decimal)


def lambda_curve(lang: str = "en", sweep_dir: Path = SWEEP, out_dir: Path = OUT) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    t = TEXT[lang]
    sweeps = load_sweeps(sweep_dir)
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=200)
    for key in ("vgg", "gan"):
        df = sweeps[key]
        ax.plot(df["val_lpips"], df["val_psnr_y"], color=COLOURS[key], lw=2, zorder=2,
                marker="o" if key == "vgg" else "s", ms=7, mec="white", mew=1.5,
                ls="-" if key == "vgg" else "--", label=t[key])
        for lam, x, y in zip(df["lambda"], df["val_lpips"], df["val_psnr_y"]):
            if lam == 0:
                continue
            dx, dy, ha = LABEL_OFFSET.get((key, lam), (9, 0, "left"))
            ax.annotate(f"λ = {_number(lam, t['decimal'])}", (x, y), xytext=(dx, dy), textcoords="offset points",
                        fontsize=8, color=INK_2, va="center", ha=ha)
        x, y, ha = SERIES_LABEL[key]
        ax.text(x, y, t[key], fontsize=9, color=INK, ha=ha, va="center")
    l1 = sweeps["vgg"].query("`lambda` == 0").iloc[0]
    ax.plot(l1["val_lpips"], l1["val_psnr_y"], "D", color=COLOURS["l1"], ms=8, mec="white", mew=1.5,
            zorder=3, label=t["l1"])
    ax.annotate(t["l1"], (l1["val_lpips"], l1["val_psnr_y"]), xytext=(-10, 8), textcoords="offset points",
                fontsize=8, color=INK, ha="right")

    fmt = FuncFormatter(lambda v, _: f"{v:.3f}".replace(".", t["decimal"]))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", t["decimal"])))
    ax.set_xlabel(t["x"], color=INK)
    ax.set_ylabel(t["y"], color=INK)
    ax.set_title(f"{t['title']}\n", color=INK, fontsize=11, loc="left")
    ax.text(0, 1.02, t["subtitle"], transform=ax.transAxes, fontsize=8, color=INK_2)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.margins(x=0.2, y=0.08)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / ("lambda_curve.png" if lang == "en" else f"lambda_curve_{lang}.png")
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- depth ablation

METRICS = ("psnr", "ssim", "lpips", "sobel", "rho")
DIGITS = {"psnr": 3, "ssim": 4, "lpips": 4, "sobel": 5, "rho": 3}
HEADERS = {"psnr": "PSNR (dB)", "ssim": "SSIM", "lpips": "LPIPS", "sobel": "Sobel error", "rho": "ρ"}
DEPTH_ORDER = ("espcn_l1_rgbd", "espcn_l1_rgbd_lindepth", "espcn_vgg_rgbd", "espcn_gan_rgbd")
MODES = ("real", "zero", "shuffled")


def split_method(name: str) -> tuple[str, str]:
    """``espcn_gan_rgbd+depth_zero`` -> ``("espcn_gan_rgbd", "zero")``; no suffix is ``real``."""
    base, _, mode = name.partition("+depth_")
    return base, mode or "real"


def depth_table(per_image: pd.DataFrame) -> pd.DataFrame:
    """One row per (RGB-D method, depth mode): ``<metric>_mean`` / ``_std`` over seeds of the
    per-seed image means and, for ``zero`` / ``shuffled``, ``<metric>_delta`` / ``_delta_std``:
    the mode minus ``real`` of the same seed, mean and std over seeds."""
    metrics = [m for m in METRICS if m in per_image]
    seeds = per_image.groupby(["method", "seed"])[metrics].mean().reset_index()
    seeds["base"], seeds["mode"] = zip(*seeds["method"].map(split_method))
    rows = []
    for base, g in seeds.groupby("base", sort=False):
        real = g[g["mode"] == "real"].set_index("seed")[metrics]
        for mode in MODES:
            m = g[g["mode"] == mode].set_index("seed")[metrics]
            if m.empty:
                continue
            row = {"method": base, "mode": mode, "n_seeds": len(m)}
            for k in metrics:
                row[f"{k}_mean"] = float(m[k].mean())
                row[f"{k}_std"] = float(m[k].std(ddof=1)) if len(m) > 1 else math.nan
                if mode != "real":
                    d = (m[k] - real[k]).dropna() if not real.empty else pd.Series(dtype=float)
                    row[f"{k}_delta"] = float(d.mean()) if len(d) else math.nan
                    row[f"{k}_delta_std"] = float(d.std(ddof=1)) if len(d) > 1 else math.nan
            rows.append(row)
    out = pd.DataFrame(rows)
    key = {m: i for i, m in enumerate(DEPTH_ORDER)}
    out["_m"] = out["method"].map(lambda m: key.get(m, len(key)))
    out["_d"] = out["mode"].map(MODES.index)
    return out.sort_values(["_m", "method", "_d"]).drop(columns=["_m", "_d"]).reset_index(drop=True)


def _pm(mean, std, digits, signed=False):
    if mean is None or math.isnan(mean):
        return "–"
    s = f"{mean:+.{digits}f}" if signed else f"{mean:.{digits}f}"
    return s if std is None or math.isnan(std) else f"{s} ± {std:.{digits}f}"


def depth_markdown(table: pd.DataFrame, split: str) -> str:
    metrics = [m for m in METRICS if f"{m}_mean" in table]
    town = {"val": "Town07 (validation)", "test": "Town05 (test)"}.get(split, split)
    head = ["Method", "Depth", *(HEADERS[m] for m in metrics)]
    lines = [f"### Does the network use depth? {town}", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in table.to_dict("records"):
        if r["mode"] == "real":
            cells = [_pm(r[f"{m}_mean"], r[f"{m}_std"], DIGITS[m]) for m in metrics]
        else:
            cells = ["Δ " + _pm(r[f"{m}_delta"], r[f"{m}_delta_std"], DIGITS[m], signed=True) for m in metrics]
        lines.append("| " + " | ".join([r["method"], f"`{r['mode']}`", *cells]) + " |")
    lines += ["", "`real`: mean ± std over seeds. `zero` (depth channel 0) and `shuffled` (the depth of "
              "a frame from another sequence): Δ = mode − `real` of the same seed, mean ± std over seeds."]

    real = table[table["mode"] == "real"].set_index("method")
    if {"espcn_l1_rgbd", "espcn_l1_rgbd_lindepth"} <= set(real.index):
        log, lin = real.loc["espcn_l1_rgbd"], real.loc["espcn_l1_rgbd_lindepth"]
        lines += ["", f"### Depth normalisation (L1, RGB-D), {town}", "",
                  "| Depth input | " + " | ".join(HEADERS[m] for m in metrics) + " |",
                  "|" + "---|" * (len(metrics) + 1)]
        for name, r in (("log(1 + d) / log(1001)", log), ("d / 1000", lin)):
            lines.append(f"| {name} | " + " | ".join(_pm(r[f"{m}_mean"], r[f"{m}_std"], DIGITS[m])
                                                   for m in metrics) + " |")
        lines.append("| Δ linear − log | " + " | ".join(
            _pm(lin[f"{m}_mean"] - log[f"{m}_mean"], math.nan, DIGITS[m], signed=True) for m in metrics) + " |")
        lines += ["", "Mean ± std over seeds; the seeds of the two runs are separate trainings, so Δ is the "
                  "difference of the means."]
    return "\n".join(lines) + "\n"


def write_depth_table(split: str = "test", root: Path = OUT) -> Path:
    """``<root>/<split>/per_image.csv`` -> ``<root>/depth_<split>.csv`` and ``.md``."""
    table = depth_table(pd.read_csv(Path(root) / split / "per_image.csv"))
    table.to_csv(Path(root) / f"depth_{split}.csv", index=False)
    md = Path(root) / f"depth_{split}.md"
    md.write_text(depth_markdown(table, split), encoding="utf-8")
    print(md.read_text(encoding="utf-8"), flush=True)
    return md


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation figures and tables (#12).")
    sub = parser.add_subparsers(dest="command", required=True)
    curve = sub.add_parser("lambda-curve", help="λ sweeps in the perception-distortion plane")
    curve.add_argument("--lang", nargs="+", default=["en"], choices=sorted(TEXT))
    depth = sub.add_parser("depth-table", help="depth ablation: real scores and zero / shuffled deltas")
    depth.add_argument("--split", default="test", choices=["val", "test"])
    depth.add_argument("--root", default=str(OUT), help="results folder of the ablation run")
    args = parser.parse_args()
    if args.command == "lambda-curve":
        for lang in args.lang:
            print(lambda_curve(lang))
    else:
        write_depth_table(args.split, Path(args.root))


if __name__ == "__main__":
    main()
