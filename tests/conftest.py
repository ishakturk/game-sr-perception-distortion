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
