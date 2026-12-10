import math

import numpy as np
import pandas as pd
import pytest
import torch

from gamesr import analysis as A
from gamesr import evaluate as E
from gamesr import metrics as M
from gamesr.data import SKY_ID, THIN_CLASS_IDS

IDS = ["dynamic_town07_00_00000000", "dynamic_town07_00_00000010", "static_town07_01_00000000"]
H, W = 64, 80


def _seg_depth():
    seg = np.zeros((H, W), np.uint8)
    seg[:10] = SKY_ID
    seg[10:, 20:22] = THIN_CLASS_IDS["pole"]        # 2 px wide: thin
    seg[20:60, 40:60] = THIN_CLASS_IDS["pole"]      # 20 px wide: thick (girder / pillar)
    depth = np.tile(np.linspace(1, 300, W, dtype=np.float32), (H, 1))
    depth[:10] = 1000.0
    return seg, depth


def test_thin_mask_keeps_only_thin_parts():
    seg, _ = _seg_depth()
    m = A.thin_mask(seg, open_px=7, dilate_px=0).numpy()
    assert m[30, 20] and m[30, 21]
    assert not m[40, 50]                             # inside the thick block
    d = A.thin_mask(seg, open_px=7, dilate_px=2).numpy()
    assert d[30, 18] and d[30, 23] and not d[30, 26]


def test_region_masks_partition():
    seg, depth = _seg_depth()
    m = A.region_masks(seg, depth)
    assert m["all"] is None
    assert not (m["sky"] & m["non_sky"]).any() and (m["sky"] | m["non_sky"]).all()
    bins = sum(m[b].int() for b in A.bin_names())
    assert torch.equal(bins.bool(), m["non_sky"]) and bins.max() == 1
    assert not (m["distant"] & m["sky"]).any()
    assert 0.05 < m["distant"].float().sum() / m["non_sky"].float().sum() < 0.15


def test_region_metrics_match_masked_metrics():
    rng = np.random.default_rng(0)
    gt = rng.uniform(0, 1, (H, W, 3))
    pred = np.clip(gt + rng.normal(0, 0.05, gt.shape), 0, 1)
    seg, depth = _seg_depth()
    masks = A.region_masks(seg, depth)
    out = M.region_metrics(pred, gt, masks)
    for name, mask in masks.items():
        if mask is not None and not mask[2:-2, 2:-2].any():
            assert math.isnan(out[name]["psnr"]) and out[name]["n"] == 0
            continue
        assert out[name]["psnr"] == pytest.approx(M.psnr(pred, gt, mask), rel=1e-12), name
        assert out[name]["sobel"] == pytest.approx(M.sobel_edge_error(pred, gt, mask), rel=1e-12), name
        assert out[name]["rho"] == pytest.approx(M.hf_energy_ratio(pred, gt, mask), rel=1e-12), name


@pytest.fixture
def cache(tmp_path, make_cache):
    rng = np.random.default_rng(0)
    lr = rng.integers(0, 256, (3, H // 2, W // 2, 3), dtype=np.uint8)
    seg, depth = _seg_depth()
    make_cache(tmp_path / "cache", "val", IDS, lr, rng.uniform(1, 100, (3, H // 2, W // 2)),
               hr_depth=np.stack([depth] * 3), hr_seg=np.stack([seg] * 3))
    return tmp_path / "cache"


def test_run_and_summarize_regions(tmp_path, cache, capsys):
    out = A.run_regions("val", [("bicubic", 0, "bicubic"), ("lanczos_usm", 0, "lanczos_usm")], cache, "cpu",
                        tmp_path / "results")
    df = pd.read_csv(out)
    assert set(df["region"]) == set(A.MAIN_REGIONS) | set(A.bin_names())
    assert df.groupby(["method", "frame_id"]).size().eq(len(A.MAIN_REGIONS) + len(A.bin_names())).all()
    A.run_regions("val", [("bicubic", 0, "bicubic")], cache, "cpu", tmp_path / "results")
    assert "already analysed" in capsys.readouterr().out

    s = A.summarize_regions(df)
    full = s[(s["method"] == "bicubic") & (s["region"] == "all")].iloc[0]
    assert full["px_share"] == pytest.approx(1.0)
    ref = pd.DataFrame(E.score_source("bicubic", 0, "bicubic", "val", cache, "cpu", with_lpips=False))
    assert full["psnr_mean"] == pytest.approx(ref["psnr"].mean(), rel=1e-6)  # CSV keeps 7 digits
    sky = s[(s["method"] == "bicubic") & (s["region"] == "sky")].iloc[0]
    assert sky["px_share"] == pytest.approx(10 / H, abs=0.03)
    md = A.markdown_regions(s, "val")
    assert "thin" in md and "lanczos_usm †" in md

    summary = A.write_summary("val", tmp_path / "results", langs=("en", "tr"))
    assert (tmp_path / "results" / "failure" / "val" / "depth_bins_tr.png").is_file()
    assert len(summary) == len(s)


def test_worst_frames_and_crop():
    df = pd.DataFrame({"method": ["m"] * 6, "seed": [0, 0, 0, 1, 1, 1], "frame_id": ["a", "b", "c"] * 2,
                       "lpips": [0.1, 0.3, 0.2, 0.1, 0.3, 0.2], "rho": [0.5, 1.0, 0.1, 0.5, 1.0, 0.1]})
    assert A.worst_frames(df, "m", "lpips", 2) == ["b", "c"]
    assert A.worst_frames(df, "m", "logrho", 1) == ["c"]
    rng = np.random.default_rng(1)
    gt = torch.from_numpy(rng.uniform(0, 1, (3, H, W)))
    pred = gt.clone()
    pred[:, 40:56, 50:66] = 0.5                       # damage one square
    y, x = A.crop_centre(pred, gt, torch.zeros(H, W, dtype=torch.bool), "lpips", 16)
    assert abs(y - 40) <= 3 and abs(x - 50) <= 3


def test_worst_figure_renders(tmp_path, cache):
    if not (E.REPO / "checkpoints" / "espcn_gan_rgb" / "seed0.pt").is_file():
        pytest.skip("committed checkpoints not available")
    paths = A.worst_figure("val", "espcn_gan_rgb", "logrho", IDS[:2], cache, "cpu", ("en", "tr"),
                           tmp_path / "results", size=16)
    assert [p.name for p in paths] == ["worst_espcn_gan_rgb_logrho_en.jpg", "worst_espcn_gan_rgb_logrho_tr.jpg"]
    assert all(p.stat().st_size > 0 for p in paths)


def test_region_sums_match_region_metrics():
    rng = np.random.default_rng(3)
    gt = rng.uniform(0, 1, (H, W, 3))
    pred = np.clip(gt + rng.normal(0, 0.05, gt.shape), 0, 1)
    seg, depth = _seg_depth()
    ref = M.region_metrics(pred, gt, A.region_masks(seg, depth))
    sums = M.region_sums(pred, gt, A.region_codes(seg, depth), A.N_CODES)
    for name, sel in A.REGIONS.items():
        got = M.metrics_from_sums(*(sums @ torch.as_tensor(sel, dtype=torch.float64)).tolist())
        assert got["n"] == ref[name]["n"], name
        for k in ("psnr", "sobel", "rho", "e_pred", "e_gt"):
            if math.isnan(ref[name][k]):
                assert math.isnan(got[k]), (name, k)
            else:
                assert got[k] == pytest.approx(ref[name][k], rel=1e-10), (name, k)
