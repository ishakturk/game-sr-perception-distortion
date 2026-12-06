import json

import numpy as np
import pytest
from PIL import Image

from gamesr import data as D


def _write_frame(seq_dir, stem, size_lr=(8, 6)):
    """Write the 8 files of one frame with tiny images (layout as in GameIR-SR)."""
    for res, scale in (("720p", 1), ("1440p", 2)):
        w, h = size_lr[0] * scale, size_lr[1] * scale
        out = seq_dir / res
        out.mkdir(parents=True, exist_ok=True)
        for m in D.MODALITIES:
            Image.fromarray(np.zeros((h, w, 4), np.uint8)).save(out / f"{stem}.{m}.png")
        (out / f"{stem}.json").write_text(json.dumps(
            {"extrinsic_matrix": np.eye(4).tolist(),
             "intrinsic_matrix": [[w / 2, 0, w / 2, 0], [0, w / 2, h / 2, 0], [0, 0, 0, 1]]}))


def test_split_of_town():
    assert D.split_of_town("Town01") == "train"
    assert D.split_of_town("Town07") == "val"
    assert D.split_of_town("Town05") == "test"
    with pytest.raises(ValueError):
        D.split_of_town("Town10")


def test_scan_frames_finds_layout(tmp_path):
    root = tmp_path / "mini_dataset" / "test" / "GameIR-SR" / "GameIR-SR"
    _write_frame(root / "dynamic_town05" / "04", "00000010")
    _write_frame(root / "dynamic_town05" / "04", "00000000")
    _write_frame(root / "static_town07" / "12", "00000000")
    (root / "static_town07" / "notes.txt").write_text("not a sequence")

    frames = D.scan_frames(tmp_path)

    assert [f.frame_id for f in frames] == ["dynamic_town05_04_00000000",
                                            "dynamic_town05_04_00000010",
                                            "static_town07_12_00000000"]
    f = frames[1]
    assert (f.kind, f.town, f.sequence, f.stem, f.split) == ("dynamic", "Town05", "04", "00000010", "test")
    assert f.path("hr", "depth").name == "00000010.depth.png"
    assert f.path("hr", "depth").parent.name == "1440p"
    assert f.missing_files() == []
    f.path("lr", "seg").unlink()
    assert f.missing_files() == [f.path("lr", "seg")]


def test_depth_round_trip():
    depth = np.array([[0.0, 0.5, 3.25], [42.0, 999.9, 1000.0]], np.float32)
    rgba = D.encode_depth(depth)
    assert rgba.dtype == np.uint8 and rgba.shape == (2, 3, 4)
    assert (rgba[..., 3] == 255).all()
    np.testing.assert_allclose(D.decode_depth(rgba), depth, atol=1e-3)


def test_depth_known_encoding():
    # R is the least significant byte: (R, G, B) = (0, 0, 255) is ~ 1000 * 255 * 65536 / (2^24 - 1)
    rgba = np.array([[[255, 255, 255, 255], [0, 0, 0, 255], [0, 0, 128, 255]]], np.uint8)
    np.testing.assert_allclose(D.decode_depth(rgba)[0], [1000.0, 0.0, 1000.0 * 128 * 65536 / (256**3 - 1)],
                               rtol=1e-6)


def test_read_png_keeps_rgba_channel_order(tmp_path):
    img = np.zeros((4, 5, 4), np.uint8)
    img[..., 0], img[..., 1], img[..., 2], img[..., 3] = 10, 20, 30, 255
    Image.fromarray(img).save(tmp_path / "x.png")
    out = D.read_png(tmp_path / "x.png")
    np.testing.assert_array_equal(out, img)
    assert D.read_rgb(tmp_path / "x.png").shape == (4, 5, 3)


def test_decode_seg_uses_red_channel():
    rgba = np.zeros((2, 2, 4), np.uint8)
    rgba[..., 0] = [[6, 8], [7, 11]]
    rgba[..., 1] = 99
    np.testing.assert_array_equal(D.decode_seg(rgba), [[6, 8], [7, 11]])


def test_read_camera(tmp_path):
    _write_frame(tmp_path / "dynamic_town01" / "00", "00000000")
    frame = D.scan_frames(tmp_path)[0]
    cam = D.read_camera(frame.path("hr", "json"))
    assert cam["extrinsic"].shape == (4, 4) and cam["intrinsic"].shape == (3, 4)


def test_thin_class_ids_match_table():
    for name, cid in D.THIN_CLASS_IDS.items():
        assert D.SEG_CLASSES[cid] == name
    assert D.SEG_CLASSES[D.SKY_ID] == "sky"
