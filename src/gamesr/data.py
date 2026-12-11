"""Dataset loading, town-based split and patch sampling (RGB + log-normalised depth).

Owner: @ishakturk · Tracking issue: #2, #3, #12 (test-time depth modes)

Layout of the extracted GameIR-SR mini archives (see ``docs/data.md``)::

    <data_root>/.../GameIR-SR/<kind>_town<NN>/<sequence>/<res>/<stem>.<modality>.png
                                                            <res>/<stem>.json

    kind      "dynamic" | "static"
    sequence  spawn point, e.g. "04"
    res       "720p" (LR, 960x720) | "1440p" (HR, 1920x1440)
    stem      frame number, e.g. "00000010" (every 10th rendered frame)
    modality  "rgb" | "depth" | "seg"   (all 8-bit RGBA PNG, at both resolutions)
    json      camera extrinsic (4x4) and intrinsic (3x4) matrices

Depth and segmentation follow CARLA's conventions (segmentation ids of CARLA 0.9.14+),
verified on the real data in issue #2 (``notebooks/01_data_exploration.ipynb``,
``docs/data.md``). LR is rendered independently of HR, not downscaled from it.

Training and evaluation read the decoded cache (``gamesr.cache``) through :func:`load_pair`,
:class:`PatchDataset` and :class:`FrameDataset` (issue #3).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .utils import TEST_TOWNS, TRAIN_TOWNS, VAL_TOWNS

RESOLUTIONS = {"lr": "720p", "hr": "1440p"}
MODALITIES = ("rgb", "depth", "seg")
DEPTH_FAR_M = 1000.0  # CARLA far plane; the sky decodes to this value

# CARLA 0.9.14+ semantic classes, as stored in the red channel of ``seg.png``.
SEG_CLASSES = {0: "unlabeled", 1: "road", 2: "sidewalk", 3: "building", 4: "wall", 5: "fence",
               6: "pole", 7: "traffic_light", 8: "traffic_sign", 9: "vegetation", 10: "terrain",
               11: "sky", 12: "pedestrian", 13: "rider", 14: "car", 15: "truck", 16: "bus",
               17: "train", 18: "motorcycle", 19: "bicycle", 20: "static", 21: "dynamic",
               22: "other", 23: "water", 24: "road_line", 25: "ground", 26: "bridge",
               27: "rail_track", 28: "guard_rail"}
THIN_CLASS_IDS = {"pole": 6, "traffic_light": 7, "traffic_sign": 8}  # see docs/data.md caveat
SKY_ID = 11

_SEQUENCE_DIR = re.compile(r"^(dynamic|static)_town(\d+)$")


def town_name(number: str | int) -> str:
    """``"05"`` or ``5`` -> ``"Town05"`` (the naming used in ``gamesr.utils``)."""
    return f"Town{int(number):02d}"


def split_of_town(town: str) -> str:
    """Return ``"train"``, ``"val"`` or ``"test"`` for a town such as ``"Town07"``."""
    if town in TRAIN_TOWNS:
        return "train"
    if town in VAL_TOWNS:
        return "val"
    if town in TEST_TOWNS:
        return "test"
    raise ValueError(f"{town} is not assigned to any split")


@dataclass(frozen=True)
class Frame:
    """One rendered frame, available at LR and HR with RGB, depth and segmentation."""

    kind: str       # "dynamic" | "static"
    town: str       # "Town05"
    sequence: str   # spawn folder, e.g. "04"
    stem: str       # frame number as in the file name, e.g. "00000010"
    root: Path      # .../<kind>_town<NN>/<sequence>

    @property
    def frame_id(self) -> str:
        """Unique, path-safe id, e.g. ``"dynamic_town05_04_00000010"``."""
        return f"{self.kind}_{self.town.lower()}_{self.sequence}_{self.stem}"

    @property
    def split(self) -> str:
        return split_of_town(self.town)

    def path(self, res: str, modality: str) -> Path:
        """Path of one file; ``res`` is ``"lr"`` or ``"hr"``, ``modality`` one of
        :data:`MODALITIES` or ``"json"``."""
        suffix = "json" if modality == "json" else f"{modality}.png"
        return self.root / RESOLUTIONS[res] / f"{self.stem}.{suffix}"

    def missing_files(self) -> list[Path]:
        paths = [self.path(r, m) for r in RESOLUTIONS for m in (*MODALITIES, "json")]
        return [p for p in paths if not p.is_file()]


def scan_frames(data_root: str | Path) -> list[Frame]:
    """Find every frame below ``data_root``, sorted by ``frame_id``.

    A frame is identified by its LR RGB file; use :meth:`Frame.missing_files` to check
    that the other seven files exist.
    """
    frames = []
    for seq_parent in sorted(Path(data_root).rglob("*_town*")):
        match = _SEQUENCE_DIR.match(seq_parent.name)
        if not match or not seq_parent.is_dir():
            continue
        kind, town_number = match.groups()
        for seq_dir in sorted(p for p in seq_parent.iterdir() if p.is_dir()):
            for rgb in sorted((seq_dir / RESOLUTIONS["lr"]).glob("*.rgb.png")):
                frames.append(Frame(kind=kind, town=town_name(town_number),
                                    sequence=seq_dir.name,
                                    stem=rgb.name.split(".")[0], root=seq_dir))
    frames.sort(key=lambda f: f.frame_id)
    return frames


# --- File decoding ---------------------------------------------------------------------

def read_png(path: str | Path) -> np.ndarray:
    """Read a PNG unchanged (keeps alpha and bit depth); channels in RGB(A) order."""
    try:
        import cv2
    except ImportError:  # local machines without OpenCV
        from PIL import Image

        return np.asarray(Image.open(path))
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:
        code = cv2.COLOR_BGRA2RGBA if img.shape[2] == 4 else cv2.COLOR_BGR2RGB
        img = cv2.cvtColor(img, code)
    return img


def read_rgb(path: str | Path) -> np.ndarray:
    """uint8 array (H, W, 3); drops the alpha channel."""
    return read_png(path)[..., :3]


def decode_depth(rgba: np.ndarray) -> np.ndarray:
    """CARLA 24-bit depth encoding -> float32 metres in ``[0, DEPTH_FAR_M]``.

    ``d = far * (R + 256 G + 256^2 B) / (256^3 - 1)``
    """
    c = rgba[..., :3].astype(np.float64)
    normalised = (c[..., 0] + 256.0 * c[..., 1] + 65536.0 * c[..., 2]) / (256.0**3 - 1)
    return (DEPTH_FAR_M * normalised).astype(np.float32)


def encode_depth(depth_m: np.ndarray) -> np.ndarray:
    """Inverse of :func:`decode_depth` (uint8 RGBA, alpha 255); used by the tests."""
    v = np.rint(np.clip(depth_m, 0, DEPTH_FAR_M) / DEPTH_FAR_M * (256**3 - 1)).astype(np.int64)
    out = np.empty((*v.shape, 4), dtype=np.uint8)
    out[..., 0], out[..., 1], out[..., 2] = v % 256, (v // 256) % 256, v // 65536
    out[..., 3] = 255
    return out


def decode_seg(rgba: np.ndarray) -> np.ndarray:
    """CARLA raw semantic segmentation: the class id (:data:`SEG_CLASSES`) is in the red channel."""
    return rgba[..., 0].copy()


def read_camera(path: str | Path) -> dict[str, np.ndarray]:
    """Camera matrices from a frame's JSON: ``extrinsic`` (4, 4), ``intrinsic`` (3, 4)."""
    raw = json.loads(Path(path).read_text())
    return {"extrinsic": np.asarray(raw["extrinsic_matrix"], dtype=np.float64),
            "intrinsic": np.asarray(raw["intrinsic_matrix"], dtype=np.float64)}


# --- Network input, load_pair and PyTorch datasets (issue #3) ---------------------------
#
# Training and evaluation read the decoded cache (``gamesr.cache``), not the PNGs. The
# datasets return numpy arrays: ``torch.utils.data.DataLoader`` turns them into tensors.

DEPTH_NORMS = ("log", "linear")


def normalize_depth(depth_m: np.ndarray, mode: str = "log", d_max: float = DEPTH_FAR_M) -> np.ndarray:
    """Depth in metres -> float32 in [0, 1] with one global ``d_max`` (never per image).

    ``log``:    log(1 + d) / log(1 + d_max)   (the network input of the proposal)
    ``linear``: d / d_max                     (ablation, #12)
    """
    d = np.clip(np.asarray(depth_m, dtype=np.float32), 0.0, d_max)
    if mode == "log":
        return np.log1p(d) / np.float32(np.log1p(d_max))
    if mode == "linear":
        return d / np.float32(d_max)
    raise ValueError(f"unknown depth normalisation {mode!r}; use one of {DEPTH_NORMS}")


def network_input(lr_rgb: np.ndarray, lr_depth: np.ndarray | None = None,
                  depth_norm: str = "log") -> np.ndarray:
    """uint8 RGB (H, W, 3) [+ depth in metres (H, W)] -> float32 (C, H, W), C = 3 or 4."""
    x = np.asarray(lr_rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0
    if lr_depth is None:
        return np.ascontiguousarray(x)
    return np.concatenate([x, normalize_depth(lr_depth, depth_norm)[None]], axis=0)


def default_cache_dir() -> Path:
    """``$GAMESR_CACHE`` if set, else ``/content/cache`` on Colab, else ``<repo>/cache``."""
    import os

    if os.environ.get("GAMESR_CACHE"):
        return Path(os.environ["GAMESR_CACHE"])
    colab = Path("/content/cache")
    return colab if colab.is_dir() else Path(__file__).resolve().parents[2] / "cache"


def parse_frame_id(frame_id: str) -> dict[str, str]:
    """``"dynamic_town05_04_00000010"`` -> kind, town (``"Town05"``), sequence, stem, split."""
    kind, town, sequence, stem = frame_id.split("_")
    match = re.fullmatch(r"town(\d+)", town)
    if kind not in ("dynamic", "static") or not match:
        raise ValueError(f"not a frame id: {frame_id!r}")
    town = town_name(match.group(1))
    return {"kind": kind, "town": town, "sequence": sequence, "stem": stem,
            "split": split_of_town(town)}


_OPEN_SPLITS: dict[tuple, tuple[dict, dict[str, int]]] = {}


def _open_split(cache_dir: Path, split: str) -> tuple[dict, dict[str, int]]:
    from . import cache

    # The manifest is rewritten whenever a split is rebuilt, so its mtime is part of the key:
    # a cache rebuilt in the same kernel is reopened instead of served from the old memmaps.
    manifest = cache_dir / split / "manifest.json"
    key = (str(cache_dir), split, manifest.stat().st_mtime_ns if manifest.is_file() else None)
    if key not in _OPEN_SPLITS:
        for old in [k for k in _OPEN_SPLITS if k[:2] == key[:2]]:
            del _OPEN_SPLITS[old]
        arrays = cache.load_split(cache_dir, split)
        _OPEN_SPLITS[key] = (arrays, {f: i for i, f in enumerate(arrays["frame_ids"])})
    return _OPEN_SPLITS[key]


def load_pair(frame_id: str, cache_dir: str | Path | None = None) -> dict:
    """The interface contract of ``CONTRIBUTING.md``.

    Returns ``lr`` uint8 (720, 960, 3), ``hr`` uint8 (1440, 1920, 3), ``depth`` float32
    (720, 960) in metres and ``seg`` (1440, 1920) CARLA 0.9.14+ ids, plus ``hr_depth``
    float32 (1440, 1920). ``seg`` and ``hr_depth`` are only cached for val and test frames;
    they are ``None`` for training frames.
    """
    split = parse_frame_id(frame_id)["split"]
    arrays, index = _open_split(Path(cache_dir) if cache_dir else default_cache_dir(), split)
    if frame_id not in index:
        raise KeyError(f"{frame_id} is not in the {split} cache")
    i = index[frame_id]

    def get(name, dtype):
        return np.asarray(arrays[name][i], dtype=dtype) if name in arrays else None

    return {"frame_id": frame_id, "lr": get("lr_rgb", np.uint8), "hr": get("hr_rgb", np.uint8),
            "depth": get("lr_depth", np.float32), "seg": get("hr_seg", np.uint8),
            "hr_depth": get("hr_depth", np.float32)}


class _CachedSplit:
    """Opens the memory-mapped cache lazily, so DataLoader workers do not pickle the arrays."""

    def __init__(self, cache_dir: str | Path | None, split: str):
        self.cache_dir = Path(cache_dir) if cache_dir else default_cache_dir()
        self.split = split
        self._arrays = None

    @property
    def arrays(self) -> dict:
        if self._arrays is None:
            from . import cache

            self._arrays = cache.load_split(self.cache_dir, self.split)
        return self._arrays

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_arrays"] = None
        return state

    @property
    def frame_ids(self) -> list[str]:
        return self.arrays["frame_ids"]


class PatchDataset(_CachedSplit):
    """Random aligned LR/HR patches for training.

    Item ``idx`` crops frame ``idx % n_frames``; one epoch visits every frame
    ``patches_per_frame`` times. Crops and flips come from ``(seed, epoch, idx)``, so they do
    not depend on the number of DataLoader workers; call :meth:`set_epoch` before each epoch
    (keep ``persistent_workers=False`` so workers see the new epoch).

    Item: ``lr`` float32 (C, p, p) in [0, 1] with C = 3, or 4 with ``use_depth``;
    ``hr`` float32 (3, s·p, s·p); ``index`` (frame row in the cache).
    """

    def __init__(self, cache_dir: str | Path | None = None, split: str = "train", lr_patch: int = 96,
                 use_depth: bool = False, depth_norm: str = "log", hflip: bool = True,
                 patches_per_frame: int = 16, seed: int = 0, scale: int | None = None):
        from .utils import SCALE

        super().__init__(cache_dir, split)
        if depth_norm not in DEPTH_NORMS:
            raise ValueError(f"unknown depth normalisation {depth_norm!r}")
        self.lr_patch, self.use_depth, self.depth_norm = lr_patch, use_depth, depth_norm
        self.hflip, self.patches_per_frame, self.seed = hflip, patches_per_frame, seed
        self.scale = scale or SCALE
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.frame_ids) * self.patches_per_frame

    def __getitem__(self, idx: int) -> dict:
        a, p, s = self.arrays, self.lr_patch, self.scale
        i = idx % len(self.frame_ids)
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        h, w = a["lr_rgb"].shape[1:3]
        y, x = int(rng.integers(0, h - p + 1)), int(rng.integers(0, w - p + 1))
        depth = a["lr_depth"][i, y:y + p, x:x + p] if self.use_depth else None
        lr = network_input(a["lr_rgb"][i, y:y + p, x:x + p], depth, self.depth_norm)
        hr = network_input(a["hr_rgb"][i, s * y:s * (y + p), s * x:s * (x + p)])
        if self.hflip and rng.random() < 0.5:
            lr, hr = lr[..., ::-1], hr[..., ::-1]
        return {"lr": np.ascontiguousarray(lr), "hr": np.ascontiguousarray(hr), "index": i}


# Test-time depth of the depth-usage ablation (#12): the frame's own depth, a zero depth
# channel, or the depth of a frame from another sequence.
DEPTH_MODES = ("real", "zero", "shuffled")


def sequence_of(frame_id: str) -> str:
    """``"dynamic_town07_03_00000020"`` -> ``"dynamic_town07_03"``."""
    return frame_id.rsplit("_", 1)[0]


def shuffled_depth_index(frame_ids: list[str], seed: int = 0) -> np.ndarray:
    """For each frame, the index of the frame whose depth replaces its own.

    The sequences are put in a random order (``seed``) and each takes its depth from the next
    one, frame k from frame k (modulo the other sequence's length): no frame keeps the depth of
    its own sequence, whose camera position and scene are nearly the same. Every depth map is
    used exactly once only when all sequences have the same length (as in Town07 and Town05,
    6 frames each); otherwise the modulo reuses some maps and skips others."""
    groups: dict[str, list[int]] = {}
    for i, f in enumerate(frame_ids):
        groups.setdefault(sequence_of(f), []).append(i)
    if len(groups) < 2:
        raise ValueError("shuffling depth across sequences needs at least two sequences")
    names = sorted(groups)
    order = [names[k] for k in np.random.default_rng(seed).permutation(len(names))]
    index = np.empty(len(frame_ids), dtype=np.int64)
    for a, b in zip(order, order[1:] + order[:1]):
        for k, i in enumerate(groups[a]):
            index[i] = groups[b][k % len(groups[b])]
    return index


class FrameDataset(_CachedSplit):
    """Full frames for validation and test: ``lr`` (C, 720, 960), ``hr`` (3, 1440, 1920),
    ``frame_id``, ``index``; same input format as :class:`PatchDataset`.

    ``depth_mode`` (RGB-D only, #12): ``"real"``, ``"zero"`` (the normalised depth channel is
    0) or ``"shuffled"`` (depth of a frame from another sequence, :func:`shuffled_depth_index`)."""

    def __init__(self, cache_dir: str | Path | None = None, split: str = "val",
                 use_depth: bool = False, depth_norm: str = "log", depth_mode: str = "real",
                 depth_seed: int = 0):
        super().__init__(cache_dir, split)
        if depth_norm not in DEPTH_NORMS:
            raise ValueError(f"unknown depth normalisation {depth_norm!r}")
        if depth_mode not in DEPTH_MODES:
            raise ValueError(f"depth_mode must be one of {DEPTH_MODES}, got {depth_mode!r}")
        if depth_mode != "real" and not use_depth:
            raise ValueError(f"depth_mode {depth_mode!r} needs a model with depth input")
        self.use_depth, self.depth_norm, self.depth_mode = use_depth, depth_norm, depth_mode
        self.depth_index = (shuffled_depth_index(self.frame_ids, depth_seed) if depth_mode == "shuffled"
                            else np.arange(len(self.frame_ids)))

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, i: int) -> dict:
        a = self.arrays
        depth = a["lr_depth"][self.depth_index[i]] if self.use_depth else None
        lr = network_input(a["lr_rgb"][i], depth, self.depth_norm)
        if self.depth_mode == "zero":
            lr[3] = 0.0
        return {"lr": lr, "hr": network_input(a["hr_rgb"][i]), "frame_id": self.frame_ids[i], "index": i}
