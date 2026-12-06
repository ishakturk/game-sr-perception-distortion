import json

import numpy as np
import pytest
from PIL import Image

from gamesr import data as D


def _write_frame(seq_dir, stem, size_lr=(8, 6), seed=0):
    """Write the 8 files of one frame with tiny random images (layout as in GameIR-SR).

    Returns the expected decoded arrays, keyed like the cache: ``"lr_rgb"``, ``"hr_depth"``, ...
    """
    rng = np.random.default_rng(seed)
    expected = {}
    for res, folder, scale in (("lr", "720p", 1), ("hr", "1440p", 2)):
        w, h = size_lr[0] * scale, size_lr[1] * scale
        out = seq_dir / folder
        out.mkdir(parents=True, exist_ok=True)
        rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        depth = rng.uniform(1, 1000, (h, w)).astype(np.float32)
        seg = rng.integers(0, 29, (h, w), dtype=np.uint8)
        alpha = np.full((h, w, 1), 255, np.uint8)
        seg_rgba = np.dstack([seg, np.zeros_like(seg), np.zeros_like(seg), alpha[..., 0]])
        Image.fromarray(np.dstack([rgb, alpha])).save(out / f"{stem}.rgb.png")
        Image.fromarray(D.encode_depth(depth)).save(out / f"{stem}.depth.png")
        Image.fromarray(seg_rgba).save(out / f"{stem}.seg.png")
        (out / f"{stem}.json").write_text(json.dumps(
            {"extrinsic_matrix": np.eye(4).tolist(),
             "intrinsic_matrix": [[w / 2, 0, w / 2, 0], [0, w / 2, h / 2, 0], [0, 0, 0, 1]]}))
        expected.update({f"{res}_rgb": rgb, f"{res}_depth": depth, f"{res}_seg": seg})
    return expected


@pytest.fixture
def write_frame():
    return _write_frame


def _make_cache(cache_dir, split, frame_ids, lr_rgb, lr_depth, hr_rgb=None, hr_depth=None, hr_seg=None):
    """Write a cache split directly from arrays (same format as ``gamesr.cache``).

    By default HR is LR upsampled by pixel repetition, so aligned crops match exactly.
    """
    split_dir = cache_dir / split
    split_dir.mkdir(parents=True)
    if hr_rgb is None:
        hr_rgb = lr_rgb.repeat(2, axis=1).repeat(2, axis=2)
    arrays = {"lr_rgb": lr_rgb, "hr_rgb": hr_rgb, "lr_depth": lr_depth.astype(np.float16)}
    if split != "train":
        arrays["hr_depth"] = (hr_depth if hr_depth is not None
                              else lr_depth.repeat(2, axis=1).repeat(2, axis=2)).astype(np.float16)
        arrays["hr_seg"] = (hr_seg if hr_seg is not None
                            else np.zeros(hr_rgb.shape[:3], np.uint8))
    for name, a in arrays.items():
        np.save(split_dir / f"{name}.npy", a)
    rows = [D.parse_frame_id(f) for f in frame_ids]
    lines = ["frame_id,kind,town,sequence,stem"]
    lines += [f"{f},{r['kind']},{r['town']},{r['sequence']},{r['stem']}" for f, r in zip(frame_ids, rows)]
    (split_dir / "frames.csv").write_text("\n".join(lines) + "\n")
    (split_dir / "manifest.json").write_text(json.dumps({"version": 1, "split": split}))
    return arrays


@pytest.fixture
def make_cache():
    return _make_cache
