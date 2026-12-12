"""Build the submission notebook (#16) from the course template's section order.

Writes ``deliverables/notebook/gamesr_proje.ipynb`` (outputs empty). The committed .ipynb is the
executed copy (Restart & Run All on a Colab L4), so rebuilding drops its outputs: run it again on
Colab and commit the downloaded copy. Markdown is Turkish (a
course deliverable); code and comments are English. Edit the cells here, not in the .ipynb::

    python deliverables/notebook/build_notebook.py

Sections follow ``BIL458_Proje_Notebook_Sablonu.ipynb`` (0-10). With ``TRAIN = False`` the
notebook downloads nothing but the repository and a small Town05 subset (a prefix of one tar,
streamed), loads the committed checkpoints and results, and finishes in minutes on a Colab GPU.
"""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

OUT = Path(__file__).with_name("gamesr_proje.ipynb")
CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("markdown", dedent(text).strip("\n")))


def code(text: str) -> None:
    CELLS.append(("code", dedent(text).strip("\n")))


# --------------------------------------------------------------------------- title

md("""
# BİL458 Bilgisayarlı Görme — Dönem Projesi
**Proje başlığı:** Oyun Karelerinde Gerçek Zamanlı Süper Çözünürlükte Algı–Bozulma Dengesi: Kayıp
Fonksiyonu ve G-Buffer Derinliğinin Etkisi
**Ekip:** İshak Türk (23120205003), Burak Can Öztolan (23120205004)
**Dersi veren:** Doç. Dr. Murat GEZER
**Kod deposu:** https://github.com/ishakturk/game-sr-perception-distortion

> Teslimden önce: *Kernel → Restart & Run All* ile baştan sona hatasız çalıştığını doğrulayın.

Bu not defteri raporun bütün denklemlerini kod olarak içerir (her hücrede ilgili denklem
numarası yazılıdır) ve depodaki eğitilmiş modellerle sonuçları yeniden üretir. Varsayılan ayar
(`TRAIN = False`) yalnızca depoyu ve Town05 (test) şehrinden küçük bir kare alt kümesini indirir;
bir Colab GPU'sunda birkaç dakikada biter. `TRAIN = True` bütün modelleri sıfırdan eğitir
(yaklaşık 13 GB veri ve saatlerce GPU süresi).
""")

# --------------------------------------------------------------------------- 0. environment

md("""
## 0. Ortam ve tekrar üretilebilirlik
Bütün ayarlar (veri yolu, tohumlar, alt küme boyutu, eğitim bayrağı) aşağıdaki ilk hücrededir.
Depo yoksa klonlanır; `gamesr` paketi depodaki kodun kendisidir ve bu not defterindeki satır içi
kod, birim testlerinde (Bölüm 9) paketle karşılaştırılır.
""")

code("""
import os, sys, random, platform, subprocess, time, re, json, io, math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# --- Configuration -------------------------------------------------------------------------
TRAIN = False                 # True: retrain all 18 models from scratch (~13 GB data, hours of GPU)
SEED = 0                      # seed of this notebook's random operations
SEEDS = (0, 1, 2)             # seeds of every learned model (mean ± std over these)
N_FRAMES = int(os.environ.get("GAMESR_N_FRAMES", 12))  # Town05 (test) frames evaluated live here; full 240-frame results are committed
REPO_URL = "https://github.com/ishakturk/game-sr-perception-distortion"
REPO_REF = "main"
OFFICIAL_DATA = "GAMESR_TOWN05_TAR" not in os.environ   # False only when testing with another archive
IN_COLAB = "google.colab" in sys.modules
WORK_DIR = Path("/content") if IN_COLAB else Path.cwd()
DATA_DIR = Path(os.environ.get("GAMESR_SUBSET_DIR", WORK_DIR / "gamesr_town05_subset"))  # decoded subset
TOWN05_TAR = os.environ.get(  # official Town05 archive of GameIR-SR mini (MIT licence)
    "GAMESR_TOWN05_TAR",
    "https://huggingface.co/datasets/LLLebin/GameIR/resolve/main/mini_dataset/test/GameIR-SR/GameIR-SR-000000.tar")


def find_repo() -> Path | None:
    for d in [Path.cwd(), *Path.cwd().parents]:
        if (d / "src" / "gamesr" / "__init__.py").is_file():
            return d
    return None


REPO = find_repo()
if REPO is None:  # e.g. a fresh Colab runtime: clone the repository (code, checkpoints, results)
    REPO = WORK_DIR / "game-sr-perception-distortion"
    if not REPO.is_dir():
        subprocess.run(["git", "clone", "--depth", "1", "--branch", REPO_REF, REPO_URL, str(REPO)], check=True)
sys.path.insert(0, str(REPO / "src"))

try:
    import lpips  # LPIPS (Zhang et al. 2018), AlexNet backbone
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lpips"], check=True)
    import lpips

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

try:
    from IPython.display import display, Image as ShowImage, Markdown
except ImportError:  # plain Python (no Jupyter): print instead
    display = print
    ShowImage = lambda filename, **kw: f"[image] {filename}"
    Markdown = lambda s: s

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32 if DEVICE.type == "cuda" else torch.float64  # metric precision (as gamesr.metrics)


def set_seed(s: int) -> None:
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


set_seed(SEED)
print("Python", platform.python_version(), "| torch", torch.__version__, "| device", DEVICE,
      f"({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else "")
print("Repository:", REPO)
""")

# --------------------------------------------------------------------------- 1. data

md("""
## 1. Veri seti
**GameIR-SR mini** [Zhou 2024]: CARLA / Unreal Engine 4 ile aynı sahnenin 960×720 (LR) ve
1920×1440 (HR) render'ları, her iki çözünürlükte derinlik ve anlamsal bölütleme (G-buffer).
Kaynak: Hugging Face `LLLebin/GameIR`, `mini_dataset/{train,test}/GameIR-SR`; lisans **MIT**.
8 şehir × 2 tür (dinamik / statik) × 20 dizi × 6 kare = **1.920 kare**, eksik dosya yok.

| Küme | Şehirler | Dizi | Kare |
|---|---|---|---|
| Eğitim | Town01–04, 06, 08 | 240 | 1.440 |
| Doğrulama | Town07 | 40 | 240 |
| Test | Town05 | 40 | 240 |

Sınıf dağılımı (HR piksel payı, %; küme başına 40 kare, rapor Tablo 3.2): yol 32 / 23 / 33,
gökyüzü 32 / 32 / 28, bitki örtüsü 9 / 23 / 7, bina 8 / 6 / 13, ince yapılar (direk, trafik ışığı
ve levhası) 1,5 / 1,0 / 1,0 (eğitim / Town07 / Town05).

**Bölme şehir düzeyindedir ve bir kez yapılıp dosyaya yazılmıştır** (`splits/*.csv`): aynı dizideki
kareler neredeyse aynı sahneden geldiği için kare ya da dizi düzeyinde bölme sızıntıya yol açardı.
Aşağıdaki hücre depodaki bölme dosyalarını okur ve kümelerin kesişmediğini denetler.
""")

code("""
splits = {s: pd.read_csv(REPO / "splits" / f"{s}.csv") for s in ("train", "val", "test")}
summary = pd.DataFrame({s: df.groupby("town").size() for s, df in splits.items()}).fillna(0).astype(int)
display(summary)

towns = {s: set(df["town"]) for s, df in splits.items()}
frames = {s: set(df["frame_id"]) for s, df in splits.items()}
assert towns["val"] == {"Town07"} and towns["test"] == {"Town05"}
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    assert not towns[a] & towns[b], f"{a} and {b} share a town"
    assert not frames[a] & frames[b], f"{a} and {b} share a frame"
print({s: len(df) for s, df in splits.items()}, "frames; no town or frame is shared between splits")
""")

md("""
**Town05 alt kümesi.** Bu not defteri 240 test karesinden `N_FRAMES` tanesini canlı değerlendirir.
Kareler sonuçlara bakılmadan sabitlenmiştir: on farklı dinamik diziden birer kare (kare 20) ile
sunum demosunun karesi ve hata analizinin en kötü karesi. Resmî Town05 arşivinin (1,5 GB)
tamamı indirilmez: arşiv akış olarak okunur, yalnızca gereken dosyalar diske yazılır ve hepsi
bulununca indirme durdurulur. Kodlama: derinlik CARLA'nın 24 bitlik biçimindedir (Denk. 20),
bölütlemede sınıf kimliği kırmızı kanaldadır.
""")

code("""
FRAME_IDS = ([f"dynamic_town05_{s:02d}_00000020" for s in range(0, 20, 2)]
             + ["dynamic_town05_19_00000040", "dynamic_town05_03_00000030"])[:N_FRAMES]
DEMO_FRAME, DEMO_AT = "static_town05_08_00000000", (544, 0)   # good example of slide 8: building facade, crop (y, x)
NEEDED = [("720p", "rgb"), ("720p", "depth"), ("1440p", "rgb"), ("1440p", "depth"), ("1440p", "seg")]
MEMBER = re.compile(r"(dynamic|static)_town(\\d+)/(\\d+)/(720p|1440p)/(\\d+)\\.(rgb|depth|seg)\\.png$")


def subset_path(frame_id: str, res: str, mod: str) -> Path:
    return DATA_DIR / frame_id / f"{res}.{mod}.png"


def fetch_town05_frames(frame_ids, url: str = TOWN05_TAR) -> None:
    \"\"\"Stream the Town05 tar and keep only the files of ``frame_ids`` (stops when all are found).\"\"\"
    import tarfile, urllib.request

    todo = {(f, r, m) for f in frame_ids for r, m in NEEDED if not subset_path(f, r, m).is_file()}
    if not todo:
        print("Town05 subset already on disk:", DATA_DIR)
        return
    headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"} if os.environ.get("HF_TOKEN") else {}
    src = open(url[7:], "rb") if url.startswith("file://") else urllib.request.urlopen(urllib.request.Request(url, headers=headers))
    t0, seen = time.time(), 0
    with src, tarfile.open(fileobj=src, mode="r|*") as tar:
        for member in tar:
            seen += member.size
            m = MEMBER.search(member.name)
            if not m:
                continue
            kind, town, seq, res, stem, mod = m.groups()
            key = (f"{kind}_town{town}_{seq}_{stem}", res, mod)
            if key in todo:
                path = subset_path(*key)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(tar.extractfile(member).read())
                todo.discard(key)
                if not todo:
                    break
    print(f"Streamed {seen / 1e9:.2f} GB in {time.time() - t0:.0f} s; missing files: {len(todo)}")
    if todo:
        raise FileNotFoundError(f"{len(todo)} files not found in the archive, e.g. {sorted(todo)[0]}")


def read_png(path) -> np.ndarray:
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA if img.shape[2] == 4 else cv2.COLOR_BGR2RGB)


DEPTH_FAR_M = 1000.0


def decode_depth(rgba: np.ndarray) -> np.ndarray:
    \"\"\"Eq. (20): d = 1000 · (R + 256 G + 256² B) / (256³ − 1) metres.\"\"\"
    c = rgba[..., :3].astype(np.float64)
    return (DEPTH_FAR_M * (c[..., 0] + 256.0 * c[..., 1] + 65536.0 * c[..., 2]) / (256.0 ** 3 - 1)).astype(np.float32)


def load_frame(frame_id: str) -> dict:
    p = lambda r, m: subset_path(frame_id, r, m)
    return {"lr": read_png(p("720p", "rgb"))[..., :3], "lr_depth": decode_depth(read_png(p("720p", "depth"))),
            "hr": read_png(p("1440p", "rgb"))[..., :3], "hr_depth": decode_depth(read_png(p("1440p", "depth"))),
            "seg": read_png(p("1440p", "seg"))[..., 0].copy()}


try:
    fetch_town05_frames(sorted(set(FRAME_IDS + [DEMO_FRAME])))
    DATA_OK = True
except Exception as e:  # no internet / rate limit: the notebook falls back to the committed results
    DATA_OK = False
    print("Town05 subset not available, using the committed results only:", repr(e))

if DATA_OK:
    f0 = load_frame(FRAME_IDS[0])
    assert f0["lr"].shape == (720, 960, 3) and f0["hr"].shape == (1440, 1920, 3)
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    ax[0].imshow(f0["lr"]); ax[0].set_title(f"LR girdi 960×720 · {FRAME_IDS[0]}")
    ax[1].imshow(f0["hr"]); ax[1].set_title("HR referans 1920×1440")
    im = ax[2].imshow(np.log1p(f0["lr_depth"]), cmap="magma"); ax[2].set_title("LR derinlik, log(1 + d)")
    plt.colorbar(im, ax=ax[2], fraction=0.035)
    for a in ax: a.axis("off")
    plt.tight_layout(); plt.show()
""")

# --------------------------------------------------------------------------- 2. preprocessing

md("""
## 2. Ön işleme ve veri artırma
RGB değerleri $[0, 1]$'e ölçeklenir. RGB-D modellerde LR derinlik, bütün kareler için aynı sabit
$d_{\\max} = 1000$ m ile logaritmik olarak normalize edilip dördüncü kanal olur (Denk. 5); ablasyonda
doğrusal normalizasyon (Denk. 6) karşılaştırılır. LR kare ayrı bir render olduğu için yeniden
üretilmez ve derinliğin küçültülmesi gerekmez.

**Veri artırma (yalnızca eğitimde):** her epokta her eğitim karesinden 16 rastgele, hizalı yama
(LR 96×96 / HR 192×192) kesilir ve 0,5 olasılıkla yatay çevrilir; derinlik aynı kesimi ve çevirmeyi
alır. Dikey çevirme ve döndürme kullanılmaz (sürüş sahnelerinde gökyüzü hep yukarıdadır).
""")

code("""
def normalize_depth(depth_m: np.ndarray, mode: str = "log", d_max: float = DEPTH_FAR_M) -> np.ndarray:
    \"\"\"Eq. (5) log: log(1 + min(d, d_max)) / log(1 + d_max);  Eq. (6) linear: min(d, d_max) / d_max.\"\"\"
    d = np.clip(np.asarray(depth_m, dtype=np.float32), 0.0, d_max)
    return np.log1p(d) / np.float32(np.log1p(d_max)) if mode == "log" else d / np.float32(d_max)


def preprocess(lr_rgb: np.ndarray, lr_depth: np.ndarray | None = None, depth_norm: str = "log") -> np.ndarray:
    \"\"\"Input: HxWx3 uint8 [+ HxW depth in metres]. Output: CxHxW float32 in [0, 1], C = 3 or 4.\"\"\"
    x = np.asarray(lr_rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0
    if lr_depth is None:
        return np.ascontiguousarray(x)
    return np.concatenate([x, normalize_depth(lr_depth, depth_norm)[None]], axis=0)


def random_patch(lr, hr, lr_depth=None, size=96, rng=np.random.default_rng(SEED)):
    \"\"\"Training augmentation: aligned LR/HR crop (HR = 2 × LR) and a horizontal flip with p = 0.5.\"\"\"
    y, x = rng.integers(0, lr.shape[0] - size + 1), rng.integers(0, lr.shape[1] - size + 1)
    l, h = lr[y:y + size, x:x + size], hr[2 * y:2 * (y + size), 2 * x:2 * (x + size)]
    d = None if lr_depth is None else lr_depth[y:y + size, x:x + size]
    if rng.random() < 0.5:
        l, h = l[:, ::-1], h[:, ::-1]
        d = None if d is None else d[:, ::-1]
    return l, h, d


for d in (0.0, 10.0, 100.0, 1000.0):
    print(f"d = {d:6.0f} m -> log {normalize_depth(np.float32(d)):.3f} | linear {normalize_depth(np.float32(d), 'linear'):.3f}")
if DATA_OK:
    x = preprocess(f0["lr"], f0["lr_depth"])
    print("network input", x.shape, x.dtype, "range", float(x.min()), "-", float(x.max()))
    l, h, d = random_patch(f0["lr"], f0["hr"], f0["lr_depth"])
    print("patch shapes (illustration only; training never uses Town05):", l.shape, h.shape, d.shape)
""")

# --------------------------------------------------------------------------- 3. baseline

md("""
## 3. Temel çizgi (baseline)
İki klasik yöntem: **bikübik** (Keys çekirdeği, $a = -0{,}75$) ve **Lanczos-3 + keskinleştirme
maskesi (USM)**. USM parametreleri ($\\sigma$, miktar) yalnızca Town07'de 16 noktalık bir ızgarada,
önceden sabitlenmiş "en düşük LPIPS" kuralıyla seçildi (`configs/lanczos_usm.yaml`). Bikübik
burada satır içi yazılmıştır; Lanczos-3 + USM depodaki `gamesr.baselines` modülünden gelir.
""")

code("""
from gamesr import baselines as B


def bicubic(lr: torch.Tensor, scale: int = 2) -> torch.Tensor:
    \"\"\"Bicubic ×2 upsampling of (1, 3, h, w) in [0, 1], clamped to [0, 1].\"\"\"
    return F.interpolate(lr, scale_factor=scale, mode="bicubic", align_corners=False).clamp(0, 1)


CLASSICAL = {"bicubic": bicubic, "lanczos_usm": B.get_method("lanczos_usm")}
print("USM parameters (selected on Town07):", B.load_usm_params())
grid = pd.read_csv(REPO / "results" / "usm_grid_town07.csv")
display(grid.sort_values("lpips_mean")[["method", "sigma", "amount", "psnr_mean", "lpips_mean", "rho_mean", "selected"]].head(5).round(4))
""")

# --------------------------------------------------------------------------- 4. method

md("""
## 4. Önerilen yöntem
Aşağıdaki kod raporun Bölüm 2'sindeki denklemlerle birebir eşleşir.

* **ESPCN** (Denk. 3–4): üç evrişim katmanı LR çözünürlükte, sonunda PixelShuffle ile ×2.
* **Kayıplar:** L1 (Denk. 7), VGG19 `conv5_4` algısal kayıp (Denk. 8), $\\mathcal{L}_1 + \\lambda\\,\\mathcal{L}_{VGG}$
  ($\\lambda = 0{,}1$, Denk. 9), PatchGAN ayırt edicisiyle doymayan GAN kayıpları (Denk. 10–12,
  $\\lambda_{adv} = 0{,}1$).
* **Metrikler:** BT.601 parlaklık (Denk. 13), PSNR (14), SSIM (15), LPIPS (16), Sobel kenar
  hatası (17), yüksek frekans enerji oranı $\\rho$ (18); her kenardan $r = 2$ piksel atılır.
* **Karmaşıklık:** MAC sayısı (Denk. 19), $O(HW)$.
""")

code("""
class ESPCN(nn.Module):
    \"\"\"Eq. (3)-(4): conv5x5(C_in->64)-tanh-conv3x3(64->32)-tanh-conv3x3(32->3r²)-PixelShuffle(r).\"\"\"

    def __init__(self, in_channels: int = 3, scale: int = 2):
        super().__init__()
        self.in_channels, self.scale = in_channels, scale
        self.body = nn.Sequential(nn.Conv2d(in_channels, 64, 5, padding=2), nn.Tanh(),
                                  nn.Conv2d(64, 32, 3, padding=1), nn.Tanh(),
                                  nn.Conv2d(32, 3 * scale ** 2, 3, padding=1))
        self.shuffle = nn.PixelShuffle(scale)   # Eq. (4): channel c·r² + r·(i mod r) + (j mod r) -> pixel (i, j)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.shuffle(self.body(z))

    @torch.no_grad()
    def upscale(self, z: torch.Tensor) -> torch.Tensor:
        return self(z).clamp_(0, 1)              # inference output is clipped to [0, 1]


def load_espcn(method: str, seed: int, device=DEVICE) -> tuple[ESPCN, dict]:
    \"\"\"A committed checkpoint ``checkpoints/<method>/seed<k>.pt`` in the inline ESPCN.\"\"\"
    ckpt = torch.load(REPO / "checkpoints" / method / f"seed{seed}.pt", map_location=device, weights_only=True)
    model = ESPCN(4 if ckpt["config"]["model"]["inputs"] == "rgbd" else 3).to(device).eval()
    model.load_state_dict(ckpt["model"])
    return model, {k: v for k, v in ckpt.items() if k != "model"}


# ---- losses ---------------------------------------------------------------------------------
def l1_loss(pred, target):                       # Eq. (7)
    return (pred - target).abs().mean()


class VGGLoss(nn.Module):
    \"\"\"Eq. (8): L1 distance of frozen VGG19 conv5_4 features (before ReLU) of ImageNet-normalised images.\"\"\"

    def __init__(self, weights="IMAGENET1K_V1"):
        super().__init__()
        from torchvision.models import vgg19
        self.features = vgg19(weights=weights).features[:35].eval()   # up to conv5_4 (index 34)
        for p in self.features.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred, target):
        f = lambda x: self.features((x - self.mean) / self.std)
        with torch.no_grad():
            ft = f(target)
        return (f(pred) - ft).abs().mean()


def perceptual_loss(pred, target, vgg: VGGLoss, lam: float = 0.1):   # Eq. (9)
    return l1_loss(pred, target) + lam * vgg(pred, target)


class PatchDiscriminator(nn.Module):
    \"\"\"3 × (conv4x4/2 + LeakyReLU 0.2) with 64/128/256 channels + conv3x3 -> logits; spectral norm.\"\"\"

    def __init__(self):
        super().__init__()
        sn, layers, c = nn.utils.parametrizations.spectral_norm, [], 3
        for w in (64, 128, 256):
            layers += [sn(nn.Conv2d(c, w, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True)]
            c = w
        self.body = nn.Sequential(*layers, sn(nn.Conv2d(c, 1, 3, padding=1)))

    def forward(self, y):
        return self.body(y)


def discriminator_loss(real_logits, fake_logits):   # Eq. (10)
    return (F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits))
            + F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits)))


def adversarial_loss(fake_logits):                   # Eq. (11), non-saturating
    return F.binary_cross_entropy_with_logits(fake_logits, torch.ones_like(fake_logits))


def generator_loss(pred, target, fake_logits, lam_adv: float = 0.1):   # Eq. (12)
    return l1_loss(pred, target) + lam_adv * adversarial_loss(fake_logits)


# ---- metrics (one HR frame, (1, 3, H, W) in [0, 1]) -------------------------------------------
CROP = 2                                              # border of r = 2 pixels removed (SR protocol)
crop = lambda x, c=CROP: x[..., c:-c, c:-c] if c > 0 else x


def rgb_to_y(x):                                     # Eq. (13), BT.601 luma of the SR protocol
    return (16.0 + (x * x.new_tensor([65.481, 128.553, 24.966]).view(1, 3, 1, 1)).sum(1, keepdim=True)) / 255.0


def rgb_to_luma(x):                                  # full-range luma L for Sobel and rho
    return (x * x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)


def masked_mean(m, mask=None):
    return m.mean().item() if mask is None else (m[..., mask].mean().item() if mask.any() else float("nan"))


def psnr(pred, gt, mask=None):                       # Eq. (14)
    mse = masked_mean(crop((rgb_to_y(pred) - rgb_to_y(gt)) ** 2), None if mask is None else crop(mask))
    return float("inf") if mse == 0 else 10 * math.log10(1.0 / mse)


def ssim(pred, gt):                                  # Eq. (15): 11x11 Gaussian (sigma 1.5), valid windows only
    x, y = crop(rgb_to_y(pred)), crop(rgb_to_y(gt))
    ax_ = torch.arange(11, dtype=x.dtype, device=x.device) - 5
    g = torch.exp(-ax_ ** 2 / (2 * 1.5 ** 2)); g = g / g.sum()
    blur = lambda t: F.conv2d(F.conv2d(t, g.view(1, 1, 11, 1)), g.view(1, 1, 1, 11))   # separable Gaussian
    mu_x, mu_y = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mu_x ** 2, blur(y * y) - mu_y ** 2, blur(x * y) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))).mean().item()


_LPIPS = {}


def lpips_dist(pred, gt):                            # Eq. (16), AlexNet, inputs mapped to [-1, 1]
    dev = str(pred.device)
    if dev not in _LPIPS:
        _LPIPS[dev] = lpips.LPIPS(net="alex", verbose=False).to(pred.device).eval()
    with torch.no_grad():
        return _LPIPS[dev](crop(pred).float() * 2 - 1, crop(gt).float() * 2 - 1).item()


def sobel_magnitude(l):
    kx = l.new_tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3)
    lp = F.pad(l, (1, 1, 1, 1), mode="replicate")
    return torch.sqrt(F.conv2d(lp, kx) ** 2 + F.conv2d(lp, kx.transpose(-1, -2)) ** 2)


def sobel_error(pred, gt, mask=None):                # Eq. (17), filter on the full frame, then crop
    d = crop((sobel_magnitude(rgb_to_luma(pred)) - sobel_magnitude(rgb_to_luma(gt))).abs())
    return masked_mean(d, None if mask is None else crop(mask))


def highpass(l, scale: int = 2):
    \"\"\"Ideal high-pass H: removes |f_x|, |f_y| <= f_N = 1/(2r) (the LR passband), symmetric extension.\"\"\"
    h, w = l.shape[-2:]
    e = torch.cat([l, l.flip(-1)], -1); e = torch.cat([e, e.flip(-2)], -2)
    fy = torch.fft.fftfreq(2 * h, device=l.device, dtype=l.dtype).abs()
    fx = torch.fft.rfftfreq(2 * w, device=l.device, dtype=l.dtype)
    keep = ~((fy[:, None] <= 1 / (2 * scale)) & (fx[None, :] <= 1 / (2 * scale)))
    return torch.fft.irfft2(torch.fft.rfft2(e) * keep, s=(2 * h, 2 * w))[..., :h, :w]


def rho(pred, gt, mask=None):                        # Eq. (18): E_HF(pred) / E_HF(gt) over M
    ep, eg = crop(highpass(rgb_to_luma(pred)) ** 2), crop(highpass(rgb_to_luma(gt)) ** 2)
    if mask is not None:
        m = crop(mask)
        ep, eg = ep[..., m], eg[..., m]
    return (ep.sum() / eg.sum()).item()


def to_t(img_uint8) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img_uint8)).permute(2, 0, 1)[None].to(DEVICE, DTYPE) / 255.0


def quantise(sr: torch.Tensor) -> torch.Tensor:
    \"\"\"Predictions are scored on the 8-bit grid, exactly as if saved as PNG.\"\"\"
    return ((sr.clamp(0, 1) * 255).round() / 255).to(DTYPE)


def all_metrics(pred, gt, with_lpips=True) -> dict:
    out = {"psnr": psnr(pred, gt), "ssim": ssim(pred, gt), "sobel": sobel_error(pred, gt), "rho": rho(pred, gt)}
    if with_lpips:
        out["lpips"] = lpips_dist(pred, gt)
    return out


# ---- complexity, Eq. (19) --------------------------------------------------------------------
def espcn_macs(c_in: int, h: int = 720, w: int = 960) -> int:
    layers = [(5, c_in, 64), (3, 64, 32), (3, 32, 12)]
    return h * w * sum(k * k * a * b for k, a, b in layers)


for c in (3, 4):
    n_par = sum(p.numel() for p in ESPCN(c).parameters())
    print(f"ESPCN {'RGB' if c == 3 else 'RGB-D'}: {n_par:,} parameters, {espcn_macs(c) / 1e9:.2f} GMAC per 960x720 frame, "
          f"{espcn_macs(c) // (720 * 960):,} MAC per LR pixel -> O(HW)")
print("PatchGAN discriminator:", f"{sum(p.numel() for p in PatchDiscriminator().parameters()):,}", "parameters")
""")

# --------------------------------------------------------------------------- 5. training

md("""
## 5. Eğitim
Raporun Algoritma 1'i: her (yapılandırma, tohum) için Adam + kosinüs öğrenme oranı; L1 ve
L1 + VGG 30.000 iterasyon, GAN ince ayarı aynı tohumlu L1 modelinden 5.000 iterasyon (TTUR:
ayırt edici 4×10⁻⁴, üreteç 10⁻⁴, $\\beta_1 = 0{,}5$). Kontrol noktası yalnızca Town07'de seçilir
(L1: en yüksek PSNR-Y, algısal kayıplar: en düşük LPIPS). Aşağıdaki `train_step` bir iterasyonun
(Algoritma 1, satır 5–7) satır içi karşılığıdır.

`TRAIN = False` iken eğitim yeniden çalıştırılmaz; depodaki eğitim geçmişleri (`history.json`)
çizilir. `TRAIN = True` iken bütün veri indirilir, önbelleğe alınır ve 18 model `gamesr.train`
ile eğitilir.
""")

code("""
def train_step(G, batch, opt_g, vgg=None, D=None, opt_d=None, lam=0.1, lam_adv=0.1):
    \"\"\"One iteration of Algorithm 1 (lines 5-7). batch = (z: LR input, y: HR patch).\"\"\"
    z, y = batch
    y_hat = G(z)                                                    # line 5, Eq. (3)-(4)
    if D is None:
        loss = perceptual_loss(y_hat, y, vgg, lam) if vgg is not None else l1_loss(y_hat, y)   # Eq. (7) / (9)
    else:
        loss = generator_loss(y_hat, y, D(y_hat), lam_adv)         # Eq. (12)
    opt_g.zero_grad(set_to_none=True); loss.backward(); opt_g.step()   # line 6
    if D is not None:                                               # line 7, same batch, Eq. (10)
        d_loss = discriminator_loss(D(y), D(y_hat.detach()))
        opt_d.zero_grad(set_to_none=True); d_loss.backward(); opt_d.step()
    return loss.item()


METHODS = [f"espcn_{loss}_{inp}" for loss in ("l1", "vgg", "gan") for inp in ("rgb", "rgbd")]

if TRAIN:
    data_root, cache = WORK_DIR / "gamesr_data", WORK_DIR / "gamesr_cache"
    run = lambda *a: subprocess.run([sys.executable, "-m", *a], check=True, cwd=REPO)
    run("gamesr.download", "--out", str(data_root))
    run("gamesr.cache", "--data", str(data_root), "--out", str(cache))
    for method in METHODS:          # L1 first: the GAN runs start from the L1 checkpoints of the same seed
        for seed in SEEDS:
            run("gamesr.train", "--config", f"configs/{method}.yaml", "--seed", str(seed),
                "--cache", str(cache), "--export")
else:
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.5), sharex="col")
    colours = {"l1": "#257de0", "vgg": "#f47230", "gan": "#00b894"}
    for j, loss in enumerate(("l1", "vgg", "gan")):
        for inp, ls in (("rgb", "-"), ("rgbd", "--")):
            hist = [json.loads((REPO / "results" / "train" / f"espcn_{loss}_{inp}" / f"seed{s}" / "history.json").read_text())
                    for s in SEEDS]
            for i, key in enumerate(("val_psnr_y", "val_lpips")):
                curves = [pd.DataFrame(h["val"]).set_index("iteration")[key] for h in hist if key in h["val"][0]]
                if not curves:
                    axes[i, j].text(0.5, 0.5, "kaydedilmedi", ha="center", transform=axes[i, j].transAxes)
                    continue
                c = pd.concat(curves, axis=1)
                axes[i, j].plot(c.index, c.mean(axis=1), ls, color=colours[loss], label=inp.upper().replace("RGBD", "RGB-D"))
                axes[i, j].fill_between(c.index, c.min(axis=1), c.max(axis=1), color=colours[loss], alpha=0.15)
        axes[0, j].set_title({"l1": "L1", "vgg": "L1 + VGG", "gan": "L1 → GAN"}[loss]); axes[0, j].legend()
        axes[1, j].set_xlabel("iterasyon")
    axes[0, 0].set_ylabel("Town07 PSNR-Y (dB)"); axes[1, 0].set_ylabel("Town07 LPIPS")
    plt.suptitle("Eğitim sırasında doğrulama (3 tohum: ortalama ve min–maks)"); plt.tight_layout(); plt.show()

    rows = []
    for method in METHODS:
        for seed in SEEDS:
            meta = torch.load(REPO / "checkpoints" / method / f"seed{seed}.pt", map_location="cpu", weights_only=True)
            rows.append({"method": method, "seed": seed, "selected iteration": meta["iteration"],
                         "Town07 PSNR-Y": round(meta["val_psnr_y"], 3)})
    display(pd.DataFrame(rows).pivot(index="method", columns="seed", values="selected iteration"))
""")

# --------------------------------------------------------------------------- 6. evaluation

md("""
## 6. Değerlendirme (≥ 3 tohum, ortalama ± std)
Her yöntem Town05 alt kümesinde canlı değerlendirilir: önce bir (yöntem, tohum) çifti için kareler
üzerinden ortalama, sonra 0, 1, 2 tohumları üzerinden ortalama ± standart sapma. Aynı kareler için
depodaki tam değerlendirmenin (`results/test/per_image.csv`) değerleri de yeniden üretilip
karşılaştırılır. Raporun Tablo 4.1'i, 240 karenin tamamı üzerindeki sonuçtur ve en altta gösterilir.
""")

code("""
def predict(method: str, seed: int, frame: dict, model=None, depth_mode: str = "real") -> torch.Tensor:
    \"\"\"HR prediction (1, 3, H, W) on the 8-bit grid. depth_mode: real / zero / given array (ablation).\"\"\"
    lr = to_t(frame["lr"]).float()
    if method in CLASSICAL:
        return quantise(CLASSICAL[method](lr))
    if model.in_channels == 4:
        depth = frame["lr_depth"] if isinstance(depth_mode, str) else depth_mode
        d = torch.from_numpy(normalize_depth(depth)).to(DEVICE)[None, None]
        if isinstance(depth_mode, str) and depth_mode == "zero":
            d = torch.zeros_like(d)
        lr = torch.cat([lr, d], 1)
    return quantise(model.upscale(lr))


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [m for m in ("psnr", "ssim", "lpips", "sobel", "rho") if m in df]
    per_seed = df.groupby(["method", "seed"])[metrics].mean()
    agg = per_seed.groupby("method").agg(["mean", "std"])
    out = pd.DataFrame(index=agg.index)
    for m in metrics:
        out[m] = [f"{a:.4f} ± {b:.4f}" if not np.isnan(b) else f"{a:.4f}" for a, b in zip(agg[(m, "mean")], agg[(m, "std")])]
    order = ["bicubic", "lanczos_usm", *METHODS]
    return out.reindex([m for m in order if m in out.index])


if DATA_OK:
    t0, rows = time.time(), []
    sources = [(m, 0, None) for m in CLASSICAL] + [(m, s, load_espcn(m, s)[0]) for m in METHODS for s in SEEDS]
    for fid in FRAME_IDS:
        frame = load_frame(fid)
        gt = to_t(frame["hr"])
        for method, seed, model in sources:
            rows.append({"method": method, "seed": seed, "frame_id": fid, **all_metrics(predict(method, seed, frame, model), gt)})
    live = pd.DataFrame(rows)
    print(f"{len(live)} (method, seed, frame) scores in {time.time() - t0:.0f} s on {DEVICE}")
    display(Markdown(f"**Town05 alt kümesi, {len(FRAME_IDS)} kare** (öğrenilen yöntemler: 3 tohum ortalaması ± std)"))
    display(summarise(live))

    committed = pd.read_csv(REPO / "results" / "test" / "per_image.csv")
    both = live.merge(committed, on=["method", "seed", "frame_id"], suffixes=("", "_repo"))
    diffs = {m: float((both[m] - both[f"{m}_repo"]).abs().max()) for m in ("psnr", "ssim", "lpips", "sobel", "rho")}
    print(f"{len(both)} scores matched with the committed evaluation; max |difference|:",
          {k: f"{v:.1e}" for k, v in diffs.items()})
    if OFFICIAL_DATA:  # the official frames must reproduce the committed scores
        assert diffs["psnr"] < 1e-2 and diffs["lpips"] < 1e-3, "live scores differ from the committed evaluation"

main = pd.read_csv(REPO / "results" / "test" / "main.csv")
display(Markdown("**Tablo 4.1, Town05'in 240 karesi** (`results/test/main.md`; † klasik yöntemlerde ± kareler arası std)"))
display(Markdown((REPO / "results" / "test" / "main.md").read_text(encoding="utf-8")))
""")

md("""
**Süre.** Raporda bütün süreler aynı GPU'da (NVIDIA L4), yığın boyutu 1, 50 ısınma ve 500 ölçüm
çalıştırmasıyla, CUDA olaylarıyla ölçülmüştür (`results/timing.csv`). Aşağıdaki hücre ESPCN'i bu
oturumun GPU'sunda kısaca ölçer; Colab'ın verdiği GPU'ya göre sonuç değişir.
""")

code("""
def time_ms(fn, x, warmup=10, runs=50) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            fn(x)
        ts = []
        for _ in range(runs):
            if x.is_cuda:
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); fn(x); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
            else:
                t = time.perf_counter(); fn(x); ts.append((time.perf_counter() - t) * 1e3)
    return float(np.median(ts))


x = torch.rand(1, 3, 720, 960, device=DEVICE)
model = load_espcn("espcn_l1_rgb", 0)[0]
for name, fn in (("bicubic", bicubic), ("ESPCN (RGB)", model.upscale)):
    ms = time_ms(fn, x, runs=50 if DEVICE.type == "cuda" else 5)
    print(f"{name:12s} {ms:7.2f} ms / frame  ({1000 / ms:6.0f} FPS) on {DEVICE}")
timing = pd.read_csv(REPO / "results" / "timing.csv")
display(timing[["method", "precision", "median_ms", "fps", "params", "gmacs", "gpu"]].round(2))
""")

# --------------------------------------------------------------------------- 7. ablation

md("""
## 7. Ablasyon çalışması
1. **λ taramaları** (Town07, RGB, tohum 0): $\\lambda \\in \\{0{,}01; 0{,}1; 1\\}$ ve
   $\\lambda_{adv} \\in \\{0{,}001; 0{,}01; 0{,}1\\}$; kural: PSNR-Y kaybı ≤ 1 dB olanlar içinde en düşük LPIPS.
2. **Derinlik kullanımı:** RGB-D modellere test anında sıfır derinlik ve başka bir diziden derinlik
   (karıştırılmış) verilir. Δ = değişik − gerçek derinlik, aynı tohumda.
3. **Derinlik normalizasyonu:** logaritmik (Denk. 5) ve doğrusal (Denk. 6) derinlikle eğitilmiş L1 RGB-D.
""")

code("""
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for key, colour, marker in (("vgg", "#f47230", "o"), ("gan", "#00b894", "s")):
    s = pd.read_csv(REPO / "results" / "sweep" / f"{key}_lambda.csv").sort_values("lambda")
    ax.plot(s["val_lpips"], s["val_psnr_y"], marker=marker, color=colour, label={"vgg": "L1 + λ·VGG", "gan": "L1 → GAN, λ_adv"}[key])
    for lam, x_, y_ in zip(s["lambda"], s["val_lpips"], s["val_psnr_y"]):
        ax.annotate(f"λ={lam:g}", (x_, y_), textcoords="offset points", xytext=(6, 4), fontsize=8)
ax.set_xlabel("Town07 LPIPS (düşük daha iyi)"); ax.set_ylabel("Town07 PSNR-Y (dB)"); ax.legend(); ax.grid(alpha=0.3)
ax.set_title("λ taramaları, algı–bozulma düzleminde"); plt.tight_layout(); plt.show()

display(Markdown("**Derinlik ablasyonu, Town05'in 240 karesi** (`results/ablation/depth_test.md`)"))
display(Markdown((REPO / "results" / "ablation" / "depth_test.md").read_text(encoding="utf-8")))

if DATA_OK:  # live check on the subset: the RGB-D GAN with real, zero and shuffled depth
    rows, frames_ = [], {fid: load_frame(fid) for fid in FRAME_IDS}
    order = list(FRAME_IDS)
    for seed in SEEDS:
        model = load_espcn("espcn_gan_rgbd", seed)[0]
        for k, fid in enumerate(order):
            other = next(o for o in order[k + 1:] + order[:k] if o.split("_")[2] != fid.split("_")[2])
            gt = to_t(frames_[fid]["hr"])
            for mode, dm in (("real", "real"), ("zero", "zero"), ("shuffled", frames_[other]["lr_depth"])):
                rows.append({"seed": seed, "frame_id": fid, "mode": mode,
                             **all_metrics(predict("espcn_gan_rgbd", seed, frames_[fid], model, dm), gt)})
    abl = pd.DataFrame(rows).groupby(["seed", "mode"])[["psnr", "lpips", "rho"]].mean()
    delta = abl.unstack("mode")
    out = pd.DataFrame({f"Δ {m} ({mode})": delta[(m, mode)] - delta[(m, "real")]
                        for m in ("psnr", "lpips", "rho") for mode in ("zero", "shuffled")})
    display(Markdown(f"**Canlı kontrol: L1 → GAN (RGB-D), {len(FRAME_IDS)} Town05 karesi, tohum başına Δ**"))
    display(out.round(4))
    del frames_
""")

# --------------------------------------------------------------------------- 8. failure analysis

md("""
## 8. Başarısızlık analizi
Hatalar bölütleme ve derinlikten otomatik çıkarılan bölgelerde ölçülür: **ince yapılar** (7 HR
pikselden ince direk, levha, trafik ışığı parçaları, 2 piksel genişletilmiş), **uzak** (karenin en
uzak %10'u), **gökyüzü**. Aşağıda (i) depodaki 240 karelik bölge tablosu, (ii) en kötü 5 kare ve
nedenleri, (iii) alt kümede ince yapıların canlı ölçümü verilir.

**En kötü 5 kare (L1 → GAN, LPIPS):** hepsi `dynamic_town05_19`'dan, bir üst geçidin altındaki
çit. Gerçek görüntüde çitin arkasında bir beton ayak vardır; LR render'da bu ayak hiç yoktur.
Neden: LR, HR'nin küçültülmüşü değil ayrı bir render'dır; girdide olmayan nesneyi hiçbir tek kare
yöntemi üretemez. **En büyük |log ρ|** kareleri ise kaldırım taşı, asfalt ve tuğla dokusudur;
hepsinde ρ ≪ 1 (bulanıklık): desen LR Nyquist frekansının üzerindedir.
""")

code("""
regions = pd.read_csv(REPO / "results" / "failure" / "test" / "regions.csv")
show = ["bicubic", "espcn_l1_rgb", "espcn_vgg_rgb", "espcn_gan_rgb", "espcn_gan_rgbd"]
r = regions[regions["method"].isin(show) & regions["region"].isin(["all", "non_sky", "thin", "distant", "sky"])]
display(Markdown("**Bölgelere göre PSNR-Y ve ρ, Town05 (240 kare)**"))
display(r.pivot(index="method", columns="region", values="psnr_mean").reindex(show).round(2))
display(r.pivot(index="method", columns="region", values="rho_mean").reindex(show).round(3))

committed = pd.read_csv(REPO / "results" / "test" / "per_image.csv")
gan = committed[committed["method"] == "espcn_gan_rgb"].groupby("frame_id")[["lpips", "psnr", "rho"]].mean()
display(Markdown("**L1 → GAN (RGB): LPIPS'i en yüksek 5 kare** (3 tohum ortalaması)"))
display(gan.nlargest(5, "lpips").round(4))
display(ShowImage(filename=str(REPO / "results" / "failure" / "test" / "worst_espcn_gan_rgb_lpips_tr.jpg"), width=1100))

if DATA_OK:  # live: thin structures on the subset (masks from the HR segmentation)
    from gamesr.analysis import thin_mask, sky_mask
    rows = []
    models = {m: load_espcn(m, 0)[0] for m in ("espcn_l1_rgb", "espcn_vgg_rgb", "espcn_gan_rgb")}
    for fid in FRAME_IDS:
        frame = load_frame(fid)
        thin = thin_mask(frame["seg"], device=DEVICE)
        non_sky = ~sky_mask(frame["seg"], frame["hr_depth"], device=DEVICE)
        if not thin.any():
            continue
        gt = to_t(frame["hr"])
        for method in ("bicubic", *models):
            sr = predict(method, 0, frame, models.get(method))
            rows.append({"method": method, "frame_id": fid, "non-sky PSNR-Y": psnr(sr, gt, non_sky),
                         "thin PSNR-Y": psnr(sr, gt, thin), "thin Sobel": sobel_error(sr, gt, thin)})
    t = pd.DataFrame(rows).groupby("method").mean(numeric_only=True)
    t["gap (dB)"] = t["non-sky PSNR-Y"] - t["thin PSNR-Y"]
    n_thin = len({r_["frame_id"] for r_ in rows})
    display(Markdown(f"**Canlı: ince yapılar, ince yapı içeren {n_thin} Town05 karesi, tohum 0**"))
    display(t.reindex(["bicubic", *models]).round(3))
""")

# --------------------------------------------------------------------------- 9. unit tests

md("""
## 9. Birim testleri
(i) Bu not defterindeki satır içi kodun depodaki `gamesr` paketiyle aynı sonucu verdiği
(model, kayıplar, metrikler, ön işleme), (ii) metriklerin bilinen özellikleri (eşit görüntüde
PSNR = ∞, SSIM = 1, ρ = 1; bulanıklık ρ < 1; gürültü ρ > 1) ve (iii) depodaki pytest testlerinin
hızlı bir alt kümesi.
""")

code("""
from gamesr import metrics as M, models as GM, losses as GL, data as GD


def test_preprocess():
    x = np.full((4, 4, 3), 255, np.uint8)
    assert np.allclose(preprocess(x), 1.0)
    d = np.array([[0.0, 10.0], [1000.0, 5000.0]], np.float32)
    np.testing.assert_allclose(preprocess(np.zeros((2, 2, 3), np.uint8), d)[3], GD.normalize_depth(d), rtol=1e-6)
    assert normalize_depth(np.float32(1000.0)) == 1.0 and normalize_depth(np.float32(0.0)) == 0.0


def test_depth_decoding_matches_package():
    rgba = np.random.default_rng(0).integers(0, 256, (8, 8, 4), dtype=np.uint8)
    np.testing.assert_array_equal(decode_depth(rgba), GD.decode_depth(rgba))


def test_espcn_matches_package():
    for inputs, c in (("rgb", 3), ("rgbd", 4)):
        ref = GM.build_espcn(inputs).eval()
        mine = ESPCN(c).eval(); mine.load_state_dict(ref.state_dict())
        z = torch.rand(1, c, 12, 16)
        assert torch.allclose(mine(z), ref(z), atol=1e-6) and mine(z).shape == (1, 3, 24, 32)
    assert sum(p.numel() for p in ESPCN(3).parameters()) == 26_796


def test_losses_match_package():
    torch.manual_seed(0)
    p, y = torch.rand(2, 3, 32, 32, requires_grad=True), torch.rand(2, 3, 32, 32)
    assert torch.allclose(l1_loss(p, y), GL.L1Loss()(p, y))
    ref = GL.VGGLoss(weights=None).eval()
    mine = VGGLoss(weights=None).eval(); mine.features.load_state_dict(ref.features.state_dict())
    assert torch.allclose(mine(p, y), ref(p, y), atol=1e-6)
    r, f = torch.randn(2, 1, 4, 4), torch.randn(2, 1, 4, 4)
    assert torch.allclose(discriminator_loss(r, f), GL.discriminator_loss(r, f))
    assert torch.allclose(adversarial_loss(f), GL.generator_adv_loss(f))
    assert sum(q.numel() for q in PatchDiscriminator().parameters()) == sum(q.numel() for q in GM.PatchDiscriminator().parameters())


def test_metrics_match_package():
    g = torch.Generator().manual_seed(0)
    gt = torch.rand(1, 3, 64, 80, generator=g, dtype=torch.float64)
    pred = (gt + 0.05 * torch.randn(1, 3, 64, 80, generator=g, dtype=torch.float64)).clamp(0, 1)
    assert abs(psnr(pred, gt) - M.psnr(pred, gt)) < 1e-9
    assert abs(ssim(pred, gt) - M.ssim(pred, gt)) < 1e-9
    assert abs(sobel_error(pred, gt) - M.sobel_edge_error(pred, gt)) < 1e-9
    assert abs(rho(pred, gt) - M.hf_energy_ratio(pred, gt)) < 1e-9
    assert abs(lpips_dist(pred, gt) - M.lpips(pred, gt)) < 1e-5
    mask = torch.zeros(64, 80, dtype=torch.bool); mask[10:30, 20:50] = True
    assert abs(psnr(pred, gt, mask) - M.psnr(pred, gt, mask)) < 1e-9


def test_metric_properties():
    g = torch.Generator().manual_seed(1)
    img = torch.rand(1, 3, 64, 64, generator=g, dtype=torch.float64)
    assert psnr(img, img) == float("inf") and abs(ssim(img, img) - 1) < 1e-12 and abs(rho(img, img) - 1) < 1e-12
    blurred = F.avg_pool2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    noisy = (img + 0.2 * torch.randn(img.shape, generator=g, dtype=torch.float64)).clamp(0, 1)
    assert rho(blurred, img) < 1 < rho(noisy, img)


for test in (test_preprocess, test_depth_decoding_matches_package, test_espcn_matches_package,
             test_losses_match_package, test_metrics_match_package, test_metric_properties):
    test()
print("Testler geçti (satır içi kod = gamesr paketi)")

try:
    import pytest  # noqa: F401
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                          "tests/test_metrics.py", "tests/test_models.py", "tests/test_losses.py", "tests/test_data.py"],
                         cwd=REPO, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO / "src")})
    print(res.stdout.strip().splitlines()[-1])
    assert res.returncode == 0, res.stdout[-2000:]
except ImportError:
    print("pytest is not installed; skipped the repository tests")
""")

# --------------------------------------------------------------------------- 10. demo

md("""
## 10. Demo
Tek hücrelik demo: bir Town05 LR karesi bütün yöntemlerle büyütülür, 256×256'lık bir bölge
yakınlaştırılır ve her yöntem için yerel $\\log_2 \\rho$ haritası çizilir (mavi: bulanık, kırmızı:
referanstan fazla yüksek frekans). Varsayılan, sunumun 8. slaytındaki iyi örnektir (bina cephesi);
`demo("<kare>", at=(y, x))` başka bir kareyi ve bölgeyi gösterir, `at=None` ise gökyüzü dışında
en dokulu bölgeyi kendisi seçer.
""")

code("""
from gamesr.metrics import hf_ratio_map   # local rho map (sliding window), used only for the picture


def demo(frame_id: str = DEMO_FRAME, at: tuple[int, int] | None = DEMO_AT, size: int = 256, seed: int = 0):
    frame = load_frame(frame_id)
    gt = to_t(frame["hr"])
    shown = {"Bikübik": ("bicubic", None), "Lanczos-3 + USM": ("lanczos_usm", None),
             "L1": ("espcn_l1_rgb", None), "L1 + VGG": ("espcn_vgg_rgb", None),
             "L1 → GAN": ("espcn_gan_rgb", None), "L1 → GAN (RGB-D)": ("espcn_gan_rgbd", None)}
    per_image = pd.read_csv(REPO / "results" / "test" / "per_image.csv")   # whole-frame LPIPS of this seed
    scores = per_image[(per_image.frame_id == frame_id) & (per_image.seed == seed)].set_index("method")["lpips"].to_dict()
    preds = {k: predict(m, seed, frame, None if m in CLASSICAL else load_espcn(m, seed)[0]) for k, (m, _) in shown.items()}
    if at is None:  # most textured non-sky window of the ground truth (stride size/4)
        e = highpass(rgb_to_luma(gt))[0, 0] ** 2
        e[torch.from_numpy(frame["hr_depth"] >= DEPTH_FAR_M - 1).to(e.device)] = 0
        s = F.avg_pool2d(e[None, None].float(), size, stride=size // 4)[0, 0]
        iy, ix = divmod(int(s.argmax()), s.shape[1]); at = (iy * (size // 4), ix * (size // 4))
    y, x = at
    cut = lambda t: t[0, :, y:y + size, x:x + size].permute(1, 2, 0).float().cpu().numpy()

    n = len(preds)
    fig = plt.figure(figsize=(2.9 * n, 10))
    gs = fig.add_gridspec(3, n)
    a = fig.add_subplot(gs[0, :3]); a.imshow(frame["hr"]); a.axis("off"); a.set_title(frame_id)
    a.add_patch(plt.Rectangle((x, y), size, size, fill=False, edgecolor="#f2b705", lw=2))
    a = fig.add_subplot(gs[0, 3]); a.imshow(frame["lr"][y // 2:(y + size) // 2, x // 2:(x + size) // 2], interpolation="nearest")
    a.set_title("LR girdi"); a.axis("off")
    a = fig.add_subplot(gs[0, 4]); a.imshow(cut(gt)); a.set_title("Gerçek görüntü (HR)"); a.axis("off")
    a = fig.add_subplot(gs[0, 5]); a.axis("off")
    a.text(0, 0.5, "2. satır: yakınlaştırılmış bölge\\n3. satır: yerel log₂ ρ\\n  mavi < 0: bulanık\\n  kırmızı > 0: fazla yüksek frekans", va="center", fontsize=10)
    for k, (name, sr) in enumerate(preds.items()):
        win = lambda t: t[..., y:y + size, x:x + size]
        crop_lpips, crop_rho = lpips_dist(win(sr), win(gt)), rho(win(sr), win(gt))
        frame_lpips = scores.get(shown[name][0], float("nan"))
        a = fig.add_subplot(gs[1, k]); a.imshow(cut(sr), interpolation="nearest"); a.axis("off")
        a.set_title(f"{name}\\nkare LPIPS {frame_lpips:.3f}\\nbölge LPIPS {crop_lpips:.3f} · ρ {crop_rho:.2f}", fontsize=9)
        local = hf_ratio_map(sr[..., y:y + size, x:x + size], gt[..., y:y + size, x:x + size], window=24)
        a = fig.add_subplot(gs[2, k]); im = a.imshow(np.log2(local), cmap="RdBu_r", vmin=-3, vmax=3); a.axis("off")
    fig.colorbar(im, ax=fig.axes[-1], fraction=0.046, label="yerel log₂ ρ")
    plt.tight_layout(); plt.show()


if DATA_OK:
    demo(DEMO_FRAME)
else:
    display(ShowImage(filename=str(REPO / "results" / "failure" / "test" / "worst_espcn_l1_rgb_logrho_tr.jpg"), width=1100))
""")


def build() -> dict:
    cells = []
    for kind, src in CELLS:
        lines = src.splitlines(keepends=True)
        cell = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "accelerator": "GPU",
                         "colab": {"provenance": [], "gpuType": "T4"}}}


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", OUT, f"({len(CELLS)} cells)")
