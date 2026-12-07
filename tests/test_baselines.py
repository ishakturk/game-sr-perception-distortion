import csv

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from gamesr import baselines as B
from gamesr import metrics as M


def _smooth(h=48, w=64, seed=0):
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(rng.random((1, 3, h, w)))
    return F.avg_pool2d(x, 5, 1, 2, count_include_pad=False).float()


ALL = {
    "bicubic": B.bicubic,
    "lanczos": B.lanczos_upsample,
    "lanczos_usm": lambda x: B.lanczos_usm(x, 1.0, 1.0),
}


@pytest.mark.parametrize("name", list(ALL))
def test_constant_image_stays_constant(name):
    x = torch.full((1, 3, 20, 24), 0.37)
    np.testing.assert_allclose(ALL[name](x).numpy(), 0.37, atol=1e-6)


@pytest.mark.parametrize("name", list(ALL))
def test_output_shape_hr(name):
    x = torch.rand(1, 3, 720, 960)
    y = ALL[name](x)
    assert y.shape == (1, 3, 1440, 1920)
    assert y.min() >= 0 and y.max() <= 1


def test_lanczos_weights_are_normalised_and_symmetric():
    w = B.lanczos_weights(2)
    assert w.shape == (2, 7)
    np.testing.assert_allclose(w.sum(1).numpy(), 1.0, atol=1e-12)
    np.testing.assert_allclose(w[0].numpy(), w[1].flip(0).numpy(), atol=1e-12)  # phases mirror


def test_lanczos_close_to_bicubic_on_smooth_image():
    x = _smooth()
    diff = (B.lanczos_upsample(x) - B.bicubic(x))[..., 4:-4, 4:-4].abs().max()
    assert diff < 0.02


def test_lanczos_sharper_than_bilinear():
    x = _smooth(seed=1)
    hr = x
    lr = F.avg_pool2d(hr, 2)
    lin = F.interpolate(lr, scale_factor=2, mode="bilinear", align_corners=False)
    assert M.hf_energy_ratio(B.lanczos_upsample(lr)[0], hr[0]) > M.hf_energy_ratio(lin[0], hr[0])


def test_usm_zero_amount_is_identity_and_sharpens():
    x = _smooth()
    torch.testing.assert_close(B.unsharp_mask(x, 1.0, 0.0), x)
    assert M.hf_energy_ratio(B.unsharp_mask(x, 1.0, 1.0)[0], x[0]) > 1


def test_gaussian_kernel_normalised():
    for s in B.USM_SIGMAS:
        assert B.gaussian_kernel(s).sum().item() == pytest.approx(1.0)


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        B.get_method("nearest")


# ------------------------------------------------------------------ end to end on a tiny cache


@pytest.fixture
def tiny_cache(tmp_path, make_cache):
    rng = np.random.default_rng(0)
    ids = ["dynamic_town07_00_00000000", "dynamic_town07_00_00000010"]
    lr = rng.integers(0, 256, (2, 32, 40, 3), dtype=np.uint8)
    make_cache(tmp_path / "cache", "val", ids, lr, rng.uniform(1, 100, (2, 32, 40)))
    return tmp_path / "cache", ids


def test_grid_search_and_predict(tmp_path, tiny_cache):
    pytest.importorskip("lpips")
    cache, ids = tiny_cache
    out_csv, cfg = tmp_path / "grid.csv", tmp_path / "usm.yaml"
    res = B.grid_search(cache, out_csv, cfg, device="cpu")

    rows = list(csv.DictReader(out_csv.open()))
    assert len(rows) == 2 + len(B.USM_SIGMAS) * len(B.USM_AMOUNTS)
    grid = [r for r in rows if r["in_grid"] == "1"]
    best = min(grid, key=lambda r: float(r["lpips_mean"]))
    assert [r["selected"] for r in rows].count("1") == 1 and best["selected"] == "1"
    assert B.load_usm_params(cfg) == {"sigma": res["sigma"], "amount": res["amount"]}

    out = tmp_path / "outputs"
    n = B.predict(splits=("val",), cache_dir=cache, out_dir=out, device="cpu", usm_config=cfg)
    assert n == 2 * len(B.METHODS)
    for m in B.METHODS:
        img = np.asarray(Image.open(out / m / "0" / f"{ids[0]}.png"))
        assert img.shape == (64, 80, 3) and img.dtype == np.uint8
