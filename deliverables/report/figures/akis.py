# System flow diagram of the report (Section 2.7, Turkish labels).
# Usage: python deliverables/report/figures/akis.py deliverables/report/figures/akis.png
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK, INK2, LINE = "#1f1f1f", "#5c5c5c", "#9a9a9a"
FILL = {"io": "#f2f2f2", "net": "#e3eefb", "train": "#fdeee4", "eval": "#e5f6f1"}
fig, ax = plt.subplots(figsize=(11, 4.2), dpi=200)
ax.set_xlim(0, 110); ax.set_ylim(0, 42); ax.axis("off")

def box(x, y, w, h, title, sub, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=FILL[kind], ec=LINE, lw=1))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=8.5, color=INK, weight="bold")
    ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=7, color=INK2)

def arrow(x0, y0, x1, y1, label=None, dashed=False):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color=INK2,
                                 lw=1, ls="--" if dashed else "-"))
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 1.4, label, ha="center", fontsize=6.5, color=INK2)

y = 24; h = 11
box(1, y, 14, h, "Oyun motoru", "CARLA / UE4", "io")
box(19, y + 6, 15, 5.5, "LR RGB", "960×720, [0, 1]", "io")
box(19, y - 0.5, 15, 5.5, "Derinlik d (m)", "960×720", "io")
box(38, y - 0.5, 14, 5.5, "Normalizasyon", "log, Denk. (5)", "net")
box(56, y, 17, h, "ESPCN", "LR'de 3 evrişim\n5×5·64, 3×3·32, 3×3·12", "net")
box(77, y, 13, h, "PixelShuffle ×2", "Denk. (4)", "net")
box(94, y, 14, h, "HR kestirim ŷ", "1920×1440\n[0, 1] kırpma", "io")
arrow(15, y + 8.7, 19, y + 8.7); arrow(15, y + 2.2, 19, y + 2.2)
arrow(34, y + 2.2, 38, y + 2.2)
arrow(34, y + 8.7, 56, y + 8.7, "RGB (3 kanal)")
arrow(52, y + 2.2, 56, y + 2.2)
ax.text(45, y - 3.2, "yalnızca RGB-D: 4. kanal", ha="center", fontsize=6.5, color=INK2)
arrow(73, y + h / 2, 77, y + h / 2); arrow(90, y + h / 2, 94, y + h / 2)

box(26, 4, 64, 11, "Eğitim (Town01–04, 06, 08)", "kayıp(ŷ, HR referans y): L1  |  L1 + 0,1·VGG  |  L1 → GAN (λ_adv = 0,1)\nseçim Town07'de: PSNR-Y (L1), LPIPS (VGG, GAN)", "train")
box(94, 4, 14, 11, "Değerlendirme", "Town05, bir kez\nPSNR, SSIM, LPIPS,\nSobel, ρ, ms", "eval")
arrow(101, y, 101, 15)
ax.text(102, 19.5, "8 bit", fontsize=6.5, color=INK2)
arrow(64.5, 15, 64.5, y, dashed=True)
ax.text(65.5, 19.5, "∇θ (eğitimde)", fontsize=6.5, color=INK2)
ax.text(1, 40, "Tek kare ×2 süper çözünürlük: sistem akışı", fontsize=10, color=INK, weight="bold")
fig.savefig(sys.argv[1], facecolor="white", bbox_inches="tight")
