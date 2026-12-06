"""Dataset loading, town-based split and patch sampling (RGB + log-normalised depth).

Owner: @ishakturk · Tracking issue: #2, #3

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
