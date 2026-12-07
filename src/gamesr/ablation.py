"""Ablation figures and tables (#12).

Owner: @ishakturk · Tracking issue: #12

``lambda-curve`` draws the λ sweeps of the perceptual (#8) and the adversarial (#9) loss in the
perception-distortion plane, PSNR-Y against LPIPS, from the committed sweep results
(``results/sweep/{vgg,gan}_lambda.csv``: Town07, RGB, seed 0, LPIPS-selected checkpoints)::

    python -m gamesr.ablation lambda-curve --lang en tr

writes ``results/ablation/lambda_curve.png`` (English, repository) and
``results/ablation/lambda_curve_tr.png`` (Turkish, report and slides).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SWEEP = REPO / "results" / "sweep"
OUT = REPO / "results" / "ablation"

# Categorical slots 1 and 2 of the validated default palette (light surface); L1, the shared
# starting point of both curves, is neutral. Text stays in text inks, never in series colours.
COLOURS = {"vgg": "#257de0", "gan": "#f47230", "l1": "#6b6b6b"}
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation figures and tables (#12).")
    sub = parser.add_subparsers(dest="command", required=True)
    curve = sub.add_parser("lambda-curve", help="λ sweeps in the perception-distortion plane")
    curve.add_argument("--lang", nargs="+", default=["en"], choices=sorted(TEXT))
    args = parser.parse_args()
    if args.command == "lambda-curve":
        for lang in args.lang:
            print(lambda_curve(lang))


if __name__ == "__main__":
    main()
