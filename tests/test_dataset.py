import pickle
import sys

import numpy as np
import pytest

from gamesr import data as D

TRAIN_IDS = ["dynamic_town01_00_00000000", "static_town03_07_00000010", "dynamic_town08_19_00000050"]
VAL_IDS = ["dynamic_town07_00_00000000", "static_town07_12_00000020"]


@pytest.fixture
def cache(tmp_path, make_cache):
    rng = np.random.default_rng(0)
    n, h, w = len(TRAIN_IDS), 24, 32
    train = make_cache(tmp_path, "train", TRAIN_IDS,
                       rng.integers(0, 256, (n, h, w, 3), dtype=np.uint8),
                       rng.uniform(1, 1000, (n, h, w)))
    val = make_cache(tmp_path, "val", VAL_IDS,
                     rng.integers(0, 256, (2, h, w, 3), dtype=np.uint8),
                     rng.uniform(1, 1000, (2, h, w)),
                     hr_seg=rng.integers(0, 29, (2, 2 * h, 2 * w), dtype=np.uint8))
    return tmp_path, train, val


# --- depth normalisation ---------------------------------------------------------------

def test_normalize_depth_range_and_anchors():
    d = np.array([0.0, 1.0, 10.0, 999.0, 1000.0, 5000.0], np.float32)
    for mode in D.DEPTH_NORMS:
        out = D.normalize_depth(d, mode)
        assert out.dtype == np.float32
        assert out.min() >= 0.0 and out.max() <= 1.0
        assert out[0] == 0.0 and out[4] == pytest.approx(1.0) and out[5] == pytest.approx(1.0)
        assert np.all(np.diff(out[:5]) > 0)
    # median scene depth (~11 m) sits near 0.36 with the log normalisation
    assert D.normalize_depth(np.float32(10.8)) == pytest.approx(np.log(11.8) / np.log(1001), rel=1e-5)


def test_normalize_depth_rejects_unknown_mode():
    with pytest.raises(ValueError):
        D.normalize_depth(np.ones(2), "per_image")


def test_network_input_layout():
    rgb = np.full((4, 5, 3), 255, np.uint8)
    x = D.network_input(rgb)
    assert x.shape == (3, 4, 5) and x.dtype == np.float32 and x.max() == 1.0
    x = D.network_input(rgb, np.full((4, 5), 1000.0))
    assert x.shape == (4, 4, 5) and np.allclose(x[3], 1.0)


# --- frame ids and load_pair -------------------------------------------------------------

def test_parse_frame_id():
    assert D.parse_frame_id("static_town05_04_00000010") == {
        "kind": "static", "town": "Town05", "sequence": "04", "stem": "00000010", "split": "test"}
    with pytest.raises(ValueError):
        D.parse_frame_id("parked_town05_04_00000010")


def test_load_pair_matches_contract(cache):
    cache_dir, _, val = cache
    pair = D.load_pair(VAL_IDS[1], cache_dir)
    assert pair["lr"].dtype == np.uint8 and pair["lr"].shape == (24, 32, 3)
    assert pair["hr"].dtype == np.uint8 and pair["hr"].shape == (48, 64, 3)
    assert pair["depth"].dtype == np.float32 and pair["depth"].shape == (24, 32)  # cast from float16
    assert pair["seg"].shape == (48, 64) and pair["hr_depth"].dtype == np.float32
    np.testing.assert_array_equal(pair["seg"], val["hr_seg"][1])


def test_load_pair_train_frame_has_no_seg(cache):
    pair = D.load_pair(TRAIN_IDS[0], cache[0])
    assert pair["seg"] is None and pair["hr_depth"] is None and pair["lr"] is not None


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot delete memory-mapped files")
def test_load_pair_sees_a_rebuilt_cache(tmp_path, make_cache):
    import os
    import shutil

    ids = VAL_IDS[:1]
    rgb = np.zeros((1, 4, 6, 3), np.uint8)
    make_cache(tmp_path, "val", ids, rgb, np.ones((1, 4, 6)))
    assert D.load_pair(ids[0], tmp_path)["lr"].max() == 0
    shutil.rmtree(tmp_path / "val")
    make_cache(tmp_path, "val", ids, rgb + 7, np.ones((1, 4, 6)))
    manifest = tmp_path / "val" / "manifest.json"
    os.utime(manifest, ns=(manifest.stat().st_atime_ns, manifest.stat().st_mtime_ns + 10**9))
    assert D.load_pair(ids[0], tmp_path)["lr"].max() == 7


def test_load_pair_unknown_frame(cache):
    with pytest.raises(KeyError):
        D.load_pair("dynamic_town07_09_00000000", cache[0])


# --- datasets ------------------------------------------------------------------------------

@pytest.mark.parametrize("use_depth", [False, True])
def test_patch_dataset_shapes_ranges_and_alignment(cache, use_depth):
    cache_dir, train, _ = cache
    ds = D.PatchDataset(cache_dir, "train", lr_patch=8, use_depth=use_depth, patches_per_frame=4)
    assert len(ds) == 3 * 4
    flipped = 0
    for idx in range(len(ds)):
        item = ds[idx]
        lr, hr = item["lr"], item["hr"]
        assert lr.shape == ((4 if use_depth else 3), 8, 8) and hr.shape == (3, 16, 16)
        assert lr.dtype == hr.dtype == np.float32
        assert 0.0 <= lr.min() and lr.max() <= 1.0 and 0.0 <= hr.min() and hr.max() <= 1.0
        assert item["index"] == idx % 3
        # HR is LR repeated 2x2 in this cache: aligned crops (and flips) match exactly
        np.testing.assert_array_equal(hr[:, ::2, ::2], lr[:3])
        # find the crop in the full LR frame to detect flips
        full = D.network_input(train["lr_rgb"][item["index"]])
        found = [(y, x) for y in range(24 - 7) for x in range(32 - 7)
                 if np.array_equal(full[:, y:y + 8, x:x + 8], lr[:3])]
        flipped += not found
        if use_depth and found:
            y, x = found[0]
            expected = D.normalize_depth(train["lr_depth"][item["index"], y:y + 8, x:x + 8].astype(np.float32))
            np.testing.assert_allclose(lr[3], expected, atol=1e-6)
    assert 0 < flipped < len(ds)  # both flipped and unflipped patches occur


def test_patch_dataset_is_deterministic_per_seed_and_epoch(cache):
    ds = D.PatchDataset(cache[0], "train", lr_patch=8)
    first = ds[5]["lr"]
    np.testing.assert_array_equal(D.PatchDataset(cache[0], "train", lr_patch=8)[5]["lr"], first)
    other_seed = D.PatchDataset(cache[0], "train", lr_patch=8, seed=1)
    ds.set_epoch(1)
    assert not np.array_equal(ds[5]["lr"], first) or not np.array_equal(other_seed[5]["lr"], first)


def test_dataset_pickles_without_arrays(cache):
    ds = D.PatchDataset(cache[0], "train", lr_patch=8)
    ds[0]  # opens the memmaps
    blob = pickle.dumps(ds)
    assert len(blob) < 2000
    np.testing.assert_array_equal(pickle.loads(blob)[0]["lr"], ds[0]["lr"])


def test_frame_dataset(cache):
    cache_dir, _, val = cache
    ds = D.FrameDataset(cache_dir, "val", use_depth=True)
    assert len(ds) == 2
    item = ds[1]
    assert item["frame_id"] == VAL_IDS[1]
    assert item["lr"].shape == (4, 24, 32) and item["hr"].shape == (3, 48, 64)
    np.testing.assert_array_equal(item["hr"], D.network_input(val["hr_rgb"][1]))


def test_shuffled_depth_index_takes_depth_from_another_sequence():
    ids = [f"{kind}_town07_{seq:02d}_{k * 10:08d}" for kind in ("dynamic", "static")
           for seq in range(4) for k in range(6)]
    index = D.shuffled_depth_index(ids, seed=0)
    assert sorted(index) == list(range(len(ids)))  # every depth map is used exactly once
    for i, j in enumerate(index):
        assert D.sequence_of(ids[j]) != D.sequence_of(ids[i])
        assert ids[j][-8:] == ids[i][-8:]  # frame k takes frame k of the other sequence
    np.testing.assert_array_equal(index, D.shuffled_depth_index(ids, seed=0))
    assert not np.array_equal(index, D.shuffled_depth_index(ids, seed=1))
    with pytest.raises(ValueError, match="two sequences"):
        D.shuffled_depth_index(ids[:6])


def test_frame_dataset_depth_modes(cache):
    cache_dir, _, val = cache
    real = D.FrameDataset(cache_dir, "val", use_depth=True)
    zero = D.FrameDataset(cache_dir, "val", use_depth=True, depth_mode="zero")
    shuffled = D.FrameDataset(cache_dir, "val", use_depth=True, depth_mode="shuffled")
    for i in range(2):
        np.testing.assert_array_equal(zero[i]["lr"][:3], real[i]["lr"][:3])
        assert not zero[i]["lr"][3].any()
        np.testing.assert_array_equal(shuffled[i]["lr"][:3], real[i]["lr"][:3])
        np.testing.assert_array_equal(shuffled[i]["lr"][3], real[1 - i]["lr"][3])  # two sequences swap
        np.testing.assert_array_equal(shuffled[i]["hr"], real[i]["hr"])
    with pytest.raises(ValueError, match="depth input"):
        D.FrameDataset(cache_dir, "val", use_depth=False, depth_mode="zero")
    with pytest.raises(ValueError, match="depth_mode"):
        D.FrameDataset(cache_dir, "val", use_depth=True, depth_mode="flat")


def test_dataloader_batches(cache):
    torch = pytest.importorskip("torch")
    loader = torch.utils.data.DataLoader(D.PatchDataset(cache[0], "train", lr_patch=8, use_depth=True),
                                         batch_size=4, shuffle=True, num_workers=0)
    batch = next(iter(loader))
    assert tuple(batch["lr"].shape) == (4, 4, 8, 8) and tuple(batch["hr"].shape) == (4, 3, 16, 16)
