"""Backup demo video of the talk (#17): ~1 minute, captions on screen instead of a voice-over.

Built only from committed results: the Town05 crops come from the worst-frame figures of the
failure analysis (``results/failure/test/worst_*_tr.jpg``), the plane from
``results/test/figures/pd_plane_tr.png`` and the speed from ``results/timing.csv``. On-screen
text is Turkish because the video is shown in the talk.

    pip install imageio-ffmpeg
    python deliverables/slides/make_demo_video.py   # writes deliverables/slides/demo_yedek.mp4

The video is not committed (see ``.gitignore``); rebuild it with this script.
"""

from __future__ import annotations

import csv
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("demo_yedek.mp4")
W, H, FPS, FADE = 1920, 1080, 30, 0.5

INK, MUTED, BG, DARK = (31, 36, 48), (74, 85, 104), (255, 255, 255), (31, 36, 48)
YELLOW = (242, 183, 5)

# Cell layout of the worst-frame figures (2076x1426): thumbnail, then six method columns.
THUMB_X, PANEL_X = 277, (503, 728, 954, 1179, 1405, 1631)
ROW_Y, PANEL, THUMB = (179, 426, 674, 921, 1168), 188, (188, 141)
LABELS = ("LR girdi (960×720)", "Gerçek görüntü", "Bikübik", "L1", "L1 + VGG", "L1 → GAN")


def font(size: int, bold: bool = False, serif: bool = False) -> ImageFont.FreeTypeFont:
    name = ("cambriab.ttf" if bold else "cambria.ttc") if serif else ("calibrib.ttf" if bold else "calibri.ttf")
    return ImageFont.truetype(f"C:/Windows/Fonts/{name}" if Path("C:/Windows/Fonts").exists() else name, size)


def panels(figure: str, row: int) -> tuple[Image.Image, list[Image.Image]]:
    """Thumbnail and the six method crops of one row of a worst-frame figure."""
    im = Image.open(ROOT / "results/failure/test" / figure).convert("RGB")
    y = ROW_Y[row]
    thumb_y = y + (PANEL - THUMB[1]) // 2 + 12
    thumb = im.crop((THUMB_X, thumb_y, THUMB_X + THUMB[0], thumb_y + THUMB[1]))
    return thumb, [im.crop((x + 1, y + 1, x + PANEL - 1, y + PANEL - 1)) for x in PANEL_X]


def caption(img: Image.Image, text: str) -> None:
    d = ImageDraw.Draw(img)
    d.rectangle((0, H - 170, W, H), fill=DARK)
    f, lines, line = font(40), [], ""
    for word in text.split():
        probe = f"{line} {word}".strip()
        if d.textlength(probe, font=f) > W - 240 and line:
            lines.append(line)
            line = word
        else:
            line = probe
    lines.append(line)
    y0 = H - 85 - 26 * len(lines)
    for i, ln in enumerate(lines):
        d.text((W // 2, y0 + i * 52), ln, font=f, fill=(255, 255, 255), anchor="ma")


def header(img: Image.Image, text: str) -> None:
    ImageDraw.Draw(img).text((60, 40), text, font=font(28), fill=MUTED)


def grid(crops: list[Image.Image], shown: set[int], tag: str, text: str) -> Image.Image:
    """Two rows of three crops; columns not in ``shown`` are greyed placeholders."""
    img = Image.new("RGB", (W, H), BG)
    header(img, tag)
    size, gap, title_h = 330, 40, 48
    x0 = (W - 3 * size - 2 * gap) // 2
    d = ImageDraw.Draw(img)
    for k, crop in enumerate(crops):
        x, y = x0 + (k % 3) * (size + gap), 90 + (k // 3) * (size + title_h + 20)
        d.text((x + size // 2, y), LABELS[k], font=font(30, bold=True), fill=INK if k in shown else (200, 205, 212), anchor="ma")
        box = (x, y + title_h, x + size, y + title_h + size)
        if k in shown:
            img.paste(crop.resize((size, size), Image.NEAREST), box[:2])
        else:
            d.rectangle(box, fill=(238, 242, 246))
    caption(img, text)
    return img


def title_card(lines: list[tuple[str, ImageFont.FreeTypeFont, tuple]]) -> Image.Image:
    img = Image.new("RGB", (W, H), DARK)
    d = ImageDraw.Draw(img)
    y = 380
    for text, f, colour in lines:
        d.text((150, y), text, font=f, fill=colour)
        y += f.size + 30
    return img


def overview(thumb: Image.Image, tag: str, text: str) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    header(img, tag)
    big = thumb.resize((1000, 750), Image.LANCZOS)
    img.paste(big, ((W - 1000) // 2, 110))
    caption(img, text)
    return img


def figure_scene(path: str, tag: str, text: str) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    header(img, tag)
    fig = Image.open(ROOT / path).convert("RGB")
    h = 800
    fig = fig.resize((round(fig.width * h / fig.height), h), Image.LANCZOS)
    img.paste(fig, ((W - fig.width) // 2, 95))
    caption(img, text)
    return img


def speed_scene() -> Image.Image:
    with open(ROOT / "results/timing.csv", encoding="utf-8") as f:
        rows = {r["method"]: r for r in csv.DictReader(f) if r["precision"] == "fp32"}
    names = [("bicubic", "Bikübik"), ("lanczos_usm", "Lanczos-3 + USM"), ("espcn_rgb", "ESPCN (RGB)"), ("espcn_rgbd", "ESPCN (RGB-D)")]
    img = Image.new("RGB", (W, H), BG)
    header(img, "NVIDIA L4 · 1920×1440 çıktı · yığın 1 · FP32 medyan")
    d = ImageDraw.Draw(img)
    budget = 1000 / 60
    x0 = 560
    scale = (1560 - x0) / budget  # px per ms; the 60 FPS budget sits at x = 1560
    d.text((W // 2, 110), "Kare başına süre (ms)", font=font(40, bold=True, serif=True), fill=INK, anchor="ma")
    for i, (key, label) in enumerate(names):
        ms = float(rows[key]["median_ms"])
        y = 230 + i * 150
        colour = (37, 125, 224) if key.startswith("espcn") else (107, 107, 107)
        d.text((x0 - 30, y + 30), label, font=font(36, bold=key.startswith("espcn")), fill=INK, anchor="rm")
        d.rectangle((x0, y, x0 + ms * scale, y + 60), fill=colour)
        d.text((x0 + ms * scale + 20, y + 30), f"{ms:.2f} ms · {1000 / ms:.0f} FPS".replace(".", ","),
               font=font(32), fill=INK, anchor="lm")
    bx = x0 + budget * scale
    for y in range(200, 770, 24):
        d.line((bx, y, bx, y + 12), fill=(244, 114, 48), width=3)
    d.text((bx, 790), "60 FPS bütçesi (16,7 ms)", font=font(28), fill=(244, 114, 48), anchor="ma")
    caption(img, "ESPCN kare başına 8,5 ms sürüyor (117 FPS): 60 FPS bütçesinin yaklaşık yarısı, yani gerçek zamanlı. Derinlik kanalı 0,5 ms ekliyor.")
    return img


def scenes() -> list[tuple[float, Image.Image]]:
    pave_thumb, pave = panels("worst_espcn_vgg_rgb_logrho_tr.jpg", 0)   # dynamic_town05_06_00000020
    _, fence = panels("worst_espcn_gan_rgb_lpips_tr.jpg", 0)            # dynamic_town05_19_00000040
    tag1, tag2 = "Town05 (test) · dynamic_06_00000020", "Town05 (test) · dynamic_19_00000040"
    return [
        (5, title_card([("Demo", font(44, bold=True), (37, 125, 224)),
                        ("Oyun karelerinde ×2 süper çözünürlük", font(72, bold=True, serif=True), (255, 255, 255)),
                        ("Bikübik, L1, L1 + VGG ve L1 → GAN aynı kare üzerinde", font(40), (205, 212, 222))])),
        (6, overview(pave_thumb, tag1, "Test şehri Town05'ten bir kare. Sarı kutudaki 192×192 piksellik bölgeyi yakınlaştırıyoruz.")),
        (7, grid(pave, {0, 1}, tag1, "Solda modelin girdisi, yanında gerçek görüntü. Kaldırım taşlarının ince çizgileri girdide neredeyse yok.")),
        (9, grid(pave, set(range(6)), tag1, "Dört yöntem aynı girdiyi 2 kat büyütüyor. Hiçbiri çizgileri geri getiremiyor: sonuç bulanık (ρ < 1).")),
        (6, grid(fence, {0, 1}, tag2, "Başka bir kare: gerçek görüntüdeki beton ayak, girdide hiç görünmüyor.")),
        (7, grid(fence, set(range(6)), tag2, "Girdide olmayan bilgiyi hiçbir yöntem geri getiremiyor. Bu, test setindeki en yüksek LPIPS'li kare.")),
        (10, figure_scene("results/test/figures/pd_plane_tr.png", "Town05 (test) · 240 kare · 3 tohum ortalaması",
                          "240 test karesinin ortalaması: L1 + VGG algısal hatayı (LPIPS) %19 düşürüyor, bedeli 0,6 dB PSNR.")),
        (9, speed_scene()),
        (4, title_card([("Kod, modeller ve bütün sonuçlar", font(44, bold=True), (37, 125, 224)),
                        ("github.com/ishakturk/game-sr-perception-distortion", font(56, bold=True, serif=True), (255, 255, 255))])),
    ]


def main() -> None:
    writer = imageio_ffmpeg.write_frames(str(OUT), (W, H), fps=FPS, codec="libx264", quality=8,
                                         pix_fmt_out="yuv420p", macro_block_size=8)
    writer.send(None)
    prev = None
    for seconds, img in scenes():
        cur = np.asarray(img, dtype=np.float32)
        for i in range(round(seconds * FPS)):
            a = min(1.0, (i + 1) / (FADE * FPS))
            frame = cur if prev is None or a >= 1 else prev * (1 - a) + cur * a
            writer.send(frame.astype(np.uint8).tobytes())
        prev = cur
    writer.close()
    print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
