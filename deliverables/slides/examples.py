"""Good and bad example strips for slide 8 of the talk (#17), in one shared layout.

Each strip is: frame with the crop marked | LR input | Bicubic | L1 | L1 + VGG | L1 -> GAN |
ground truth, with the frame's LPIPS (seed 0, from ``results/test/per_image.csv``) under every
method. Labels are Turkish because the strips are shown in the talk.

    # Colab (needs the Town05 cache): searches the frames where L1 + VGG gains most LPIPS over
    # Bicubic for a window on a recognisable object (car, sign, light, pedestrian, building),
    # writes a candidate sheet to outputs/ and builds the strip from the best one
    python deliverables/slides/examples.py good
    # after looking at the sheet, pick another candidate by its printed arguments
    python deliverables/slides/examples.py good --frame <id> --at <y> <x> --label araba
    # anywhere: the worst frame of the failure analysis, cut from the committed figure
    python deliverables/slides/examples.py bad

Outputs ``deliverables/slides/img/iyi_ornek.png`` (+ ``iyi_ornek.json`` with the frame, crop and
LPIPS, read by ``build_deck.js``) and ``img/kotu_ornek.png`` (composite figures).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
IMG = Path(__file__).with_name("img")
BAD_FRAME = "dynamic_town05_19_00000040"    # highest LPIPS of L1 -> GAN (failure analysis)
COLUMNS = (("LR girdi", None), ("Bikübik", "bicubic"), ("L1", "espcn_l1_rgb"),
           ("L1 + VGG", "espcn_vgg_rgb"), ("L1 → GAN", "espcn_gan_rgb"), ("Gerçek görüntü", None))


def frame_lpips(frame: str) -> dict[str, float]:
    d = pd.read_csv(ROOT / "results/test/per_image.csv")
    d = d[(d.frame_id == frame) & (d.seed == 0)]
    return dict(zip(d.method, d.lpips))


def strip(thumb: np.ndarray, crops: list[np.ndarray], frame: str, out: Path) -> Path:
    """Draw one strip; ``crops`` follow ``COLUMNS``."""
    scores = frame_lpips(frame)
    best = min(scores[m] for _, m in COLUMNS if m)
    fig, axes = plt.subplots(1, 7, figsize=(14, 2.55), gridspec_kw={"width_ratios": [1.33] + [1] * 6})
    axes[0].imshow(thumb)
    axes[0].set_title("Kare (kutu: kırpma)", fontsize=11)
    for ax, (label, method), crop in zip(axes[1:], COLUMNS, crops):
        ax.imshow(crop, interpolation="nearest")
        bold = label in ("L1 + VGG", "Gerçek görüntü")
        ax.set_title(label, fontsize=12, fontweight="bold" if bold else "normal")
        if method:
            v = scores[method]
            ax.text(0.5, -0.1, f"LPIPS {v:.3f}".replace(".", ","), transform=ax.transAxes, ha="center", va="top",
                    fontsize=11, fontweight="bold" if v == best else "normal")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.84, bottom=0.14, wspace=0.06)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


OBJECTS = {"araba": (14, 15, 16), "trafik levhası": (8,), "trafik ışığı": (7,), "yaya": (12, 13), "bina": (3,)}


def top_frames(n: int) -> list[str]:
    """Town05 frames where L1 + VGG gains most LPIPS over Bicubic (seed 0), best first."""
    d = pd.read_csv(ROOT / "results/test/per_image.csv")
    lp = d[d.seed == 0].pivot_table(index="frame_id", columns="method", values="lpips")
    gain = (lp.bicubic - lp.espcn_vgg_rgb) / lp.bicubic
    return list(gain.sort_values(ascending=False).index[:n])


def object_windows(hr: np.ndarray, seg: np.ndarray, size: int) -> list[tuple[str, int, int, float]]:
    """For each object class, the ``size`` window that is mostly that object and most textured."""
    import torch
    import torch.nn.functional as F

    from gamesr import metrics as M

    luma = M.rgb_to_luma(torch.from_numpy(hr).permute(2, 0, 1)[None].double() / 255)
    texture = F.avg_pool2d(M.highpass(luma) ** 2, size, stride=size // 8)[0, 0]
    out = []
    for label, ids in OBJECTS.items():
        mask = torch.from_numpy(np.isin(seg, ids).astype(np.float64))[None, None]
        frac = F.avg_pool2d(mask, size, stride=size // 8)[0, 0]
        score = torch.where(frac >= 0.3, frac * texture, torch.zeros_like(frac))
        if score.max() <= 0:
            continue
        iy, ix = divmod(int(score.argmax()), score.shape[1])
        out.append((label, iy * (size // 8), ix * (size // 8), float(frac[iy, ix])))
    return out


def find_candidates(frames: list[str], cache: str | None, size: int, device: str) -> list[dict]:
    from demo import upscale_all
    from gamesr import metrics as M
    from gamesr.data import load_pair

    found = []
    for frame in frames:
        pair = load_pair(frame, cache)
        lr, hr, seg = np.array(pair["lr"]), np.array(pair["hr"]), np.array(pair["seg"])
        outputs, _ = upscale_all(lr, device)
        for label, y, x, frac in object_windows(hr, seg, size):
            crop = lambda im: np.ascontiguousarray(im[y:y + size, x:x + size]).astype(np.float32) / 255  # noqa: E731
            lb = M.lpips(crop(outputs["Bikübik"]), crop(hr), crop=0)
            lv = M.lpips(crop(outputs["L1 + VGG"]), crop(hr), crop=0)
            found.append({"frame": frame, "label": label, "y": y, "x": x, "size": size, "object_fraction": frac,
                          "crop_lpips_bicubic": lb, "crop_lpips_vgg": lv, "gain": (lb - lv) / lb,
                          "crops": {k: v[y:y + size, x:x + size] for k, v in outputs.items()} | {"gt": hr[y:y + size, x:x + size]}})
    return sorted(found, key=lambda c: c["gain"], reverse=True)


def candidate_sheet(cands: list[dict], out: Path) -> Path:
    """Bicubic | L1 + VGG | ground truth for every candidate, to choose the example by eye."""
    n = len(cands)
    fig, axes = plt.subplots(n, 3, figsize=(7.5, 2.6 * n), squeeze=False)
    for i, c in enumerate(cands):
        for ax, (key, title) in zip(axes[i], (("Bikübik", "Bikübik"), ("L1 + VGG", "L1 + VGG"), ("gt", "Gerçek"))):
            ax.imshow(c["crops"][key], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title if i == 0 else "", fontsize=10)
        axes[i, 0].set_ylabel(f"#{i + 1} {c['label']}\n{c['frame']}\n({c['y']}, {c['x']})\n"
                              f"LPIPS {c['crop_lpips_bicubic']:.3f}→{c['crop_lpips_vgg']:.3f}", fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def good(frame: str | None, at: tuple[int, int] | None, label: str | None, cache: str | None, size: int,
         n_frames: int, n_show: int) -> Path:
    import torch

    from demo import upscale_all
    from gamesr.data import load_pair

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if frame is None or at is None:
        cands = find_candidates([frame] if frame else top_frames(n_frames), cache, size, device)
        if not cands:
            raise SystemExit("no object window found; pass --frame and --at")
        sheet = candidate_sheet(cands[:n_show], ROOT / "outputs" / "iyi_ornek_adaylari.png")
        print(f"candidates: {sheet}")
        for i, c in enumerate(cands[:n_show], 1):
            print(f"#{i:<2} {c['label']:<15} gain {c['gain']:+.0%}  --frame {c['frame']} --at {c['y']} {c['x']}"
                  f" --label \"{c['label']}\"")
        frame, at, label = cands[0]["frame"], (cands[0]["y"], cands[0]["x"]), cands[0]["label"]
    y, x = at
    pair = load_pair(frame, cache)
    lr, hr = np.array(pair["lr"]), np.array(pair["hr"])
    outputs, _ = upscale_all(lr, device)
    crops = [lr[y // 2:(y + size) // 2, x // 2:(x + size) // 2]]
    crops += [outputs[name][y:y + size, x:x + size] for name, _ in COLUMNS[1:5]]
    crops.append(hr[y:y + size, x:x + size])
    thumb = Image.fromarray(hr).copy()
    ImageDraw.Draw(thumb).rectangle((x, y, x + size, y + size), outline=(242, 183, 5), width=14)
    out = strip(np.asarray(thumb.resize((480, 360), Image.LANCZOS)), crops, frame, IMG / "iyi_ornek.png")
    meta = {"frame": frame, "label": label or "", "y": y, "x": x, "size": size, "frame_lpips": frame_lpips(frame)}
    (IMG / "iyi_ornek.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return out


def bad() -> Path:
    """Cut the first row of the committed worst-frame figure (layout of ``gamesr.analysis``)."""
    im = Image.open(ROOT / "results/failure/test/worst_espcn_gan_rgb_lpips_tr.jpg").convert("RGB")
    # the offsets below fit this figure size only; a regenerated figure must be measured again
    assert im.size == (2076, 1426), f"unexpected figure size {im.size}"
    y, size = 179, 188
    cols = {"LR girdi": 503, "Gerçek görüntü": 728, "Bikübik": 954, "L1": 1179, "L1 + VGG": 1405, "L1 → GAN": 1631}
    crops = [np.asarray(im.crop((cols[l] + 1, y + 1, cols[l] + size - 1, y + size - 1))) for l, _ in COLUMNS]
    thumb = np.asarray(im.crop((277, 203, 465, 344)))
    return strip(thumb, crops, BAD_FRAME, IMG / "kotu_ornek.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("good", help="needs the Town05 cache (Colab)")
    g.add_argument("--frame", default=None, help="default: search the frames where L1 + VGG gains most")
    g.add_argument("--at", type=int, nargs=2, metavar=("Y", "X"), default=None, help="top-left corner of the crop (HR px)")
    g.add_argument("--label", default=None, help="what the crop shows, e.g. araba")
    g.add_argument("--cache", default=None)
    g.add_argument("--size", type=int, default=256)
    g.add_argument("--frames", type=int, default=30, help="frames to search")
    g.add_argument("--show", type=int, default=12, help="candidates on the sheet")
    sub.add_parser("bad", help="from the committed failure-analysis figure")
    a = ap.parse_args()
    print("wrote", good(a.frame, a.at, a.label, a.cache, a.size, a.frames, a.show) if a.cmd == "good" else bad())
