import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from gamesr import metrics as M


def _texture(h=96, w=128, seed=0):
    """Synthetic frame with smooth shading, hard edges and fine texture, values in [0, 1]."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
    base = 0.5 + 0.2 * np.sin(6 * xx + 3 * yy)[..., None] * np.array([1.0, 0.8, 0.6])
    base[h // 3: h // 2, :] += 0.2  # horizontal band (hard edges)
    base[:, w // 4: w // 4 + 2] -= 0.3  # thin vertical line (2 px, like a pole)
    tex = rng.normal(0, 0.06, (h, w, 3))
    tex = F.avg_pool2d(torch.from_numpy(tex).permute(2, 0, 1)[None], 2, 1, padding=1,
                       count_include_pad=False)[0].permute(1, 2, 0).numpy()[:h, :w]
    return np.clip(base + tex, 0, 1)


def _t(img):
    return torch.from_numpy(img).permute(2, 0, 1)


def _blur(img, sigma=1.5):
    r = int(3 * sigma)
    ax = np.arange(-r, r + 1)
    k = np.exp(-ax ** 2 / (2 * sigma ** 2))
    k = torch.from_numpy(k / k.sum())
    x = _t(img)[:, None]  # (3, 1, H, W)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return x[:, 0].permute(1, 2, 0).numpy()


@pytest.fixture(scope="module")
def y():
    return _texture()


# ------------------------------------------------------------------ identities


def test_identity_values(y):
    assert M.psnr(y, y) == math.inf
    assert M.ssim(y, y) == pytest.approx(1.0, abs=1e-12)
    assert M.sobel_edge_error(y, y) == 0.0
    assert M.hf_energy_ratio(y, y) == pytest.approx(1.0, abs=1e-12)


def test_lpips_identity(y):
    pytest.importorskip("lpips")
    assert M.lpips(y, y) == pytest.approx(0.0, abs=1e-6)
    assert M.lpips(y, y, mask=np.ones(y.shape[:2], bool)) == pytest.approx(0.0, abs=1e-6)
    assert M.lpips(_blur(y), y) > 0.01


# ------------------------------------------------------------------ high-frequency energy ratio


def test_rho_blur_below_one(y):
    assert M.hf_energy_ratio(_blur(y), y) < 1


def test_rho_noise_above_one(y):
    noisy = y + np.random.default_rng(1).normal(0, 0.05, y.shape)
    assert M.hf_energy_ratio(noisy, y) > 1


def test_rho_bicubic_of_downsampled_below_one(y):
    lr = F.avg_pool2d(_t(y)[None], 2)
    up = F.interpolate(lr, scale_factor=2, mode="bicubic", align_corners=False)[0]
    assert M.hf_energy_ratio(up.clamp(0, 1), y) < 1


def test_highpass_cuts_at_lr_nyquist():
    h, w = 64, 128
    xx = np.arange(w)[None, :].repeat(h, 0)
    for f, kept in ((0.10, False), (0.40, True)):  # LR Nyquist for x2 is 0.25 cycles/px
        img = np.repeat((0.5 + 0.4 * np.cos(2 * np.pi * f * xx))[..., None], 3, axis=2)
        x = M.rgb_to_luma(M.to_tensor(img))
        hp = M.highpass(x, scale=2)[..., 8:-8, 8:-8]  # ignore the extension seams
        ac = (x - x.mean())[..., 8:-8, 8:-8]
        frac = (hp ** 2).sum() / (ac ** 2).sum()
        assert (frac > 0.95) if kept else (frac < 0.01)


def test_hf_energy_constant_image_is_zero():
    c = np.full((32, 32, 3), 0.3)
    assert M.hf_energy(c) == pytest.approx(0.0, abs=1e-20)
    assert math.isnan(M.hf_energy_ratio(c, c))


def test_hf_ratio_map(y):
    rmap = M.hf_ratio_map(y, y, window=16)
    assert rmap.shape == y.shape[:2]
    np.testing.assert_allclose(rmap, 1.0, atol=1e-9)
    blur_map = M.hf_ratio_map(_blur(y), y, window=16)
    assert np.median(blur_map) < 1


# ------------------------------------------------------------------ distortion metrics


def test_psnr_constant_offset(y):
    c = 0.01
    pred = y + c  # Y changes by c * 219 / 255 at every pixel
    assert M.psnr(pred, y) == pytest.approx(-20 * math.log10(c * 219 / 255), rel=1e-9)


def test_ssim_matches_skimage(y):
    metrics = pytest.importorskip("skimage.metrics")
    pred = _blur(y, 1.0)
    yp = M.rgb_to_y(M.to_tensor(pred))[0, 0, 2:-2, 2:-2].numpy()
    yg = M.rgb_to_y(M.to_tensor(y))[0, 0, 2:-2, 2:-2].numpy()
    ref = metrics.structural_similarity(yp, yg, data_range=1.0, gaussian_weights=True,
                                        sigma=1.5, use_sample_covariance=False)
    assert M.ssim(pred, y) == pytest.approx(ref, abs=1e-9)
    assert 0 < M.ssim(pred, y) < 1


def test_sobel_detects_blurred_edges(y):
    assert M.sobel_edge_error(_blur(y), y) > M.sobel_edge_error(_blur(y, 0.5), y) > 0


def test_ordering_blur_worse_than_mild_blur(y):
    strong, mild = _blur(y, 2.0), _blur(y, 0.7)
    assert M.psnr(strong, y) < M.psnr(mild, y)
    assert M.ssim(strong, y) < M.ssim(mild, y)
    assert M.hf_energy_ratio(strong, y) < M.hf_energy_ratio(mild, y) < 1


# ------------------------------------------------------------------ masks


@pytest.mark.parametrize("fn", [M.psnr, M.ssim, M.sobel_edge_error, M.hf_energy_ratio])
def test_full_mask_equals_unmasked(y, fn):
    pred = _blur(y)
    full = np.ones(y.shape[:2], bool)
    assert fn(pred, y, mask=full) == pytest.approx(fn(pred, y), rel=1e-12)


@pytest.mark.parametrize("fn", [M.psnr, M.ssim, M.sobel_edge_error, M.hf_energy_ratio, M.lpips])
def test_empty_mask_is_nan(y, fn):
    if fn is M.lpips:
        pytest.importorskip("lpips")
    assert math.isnan(fn(_blur(y), y, mask=np.zeros(y.shape[:2], bool)))


def test_mask_selects_region(y):
    pred = y.copy()
    pred[:, 64:] = _blur(y)[:, 64:]  # degrade the right half only
    left = np.zeros(y.shape[:2], bool)
    left[:, :50] = True
    right = np.zeros_like(left)
    right[:, 80:] = True
    assert M.psnr(pred, y, mask=left) == math.inf
    assert M.sobel_edge_error(pred, y, mask=left) == 0.0
    # the ideal high-pass has infinite support, so a change 14+ px away leaks in slightly
    assert M.hf_energy_ratio(pred, y, mask=left) == pytest.approx(1.0, abs=0.02)
    assert M.hf_energy_ratio(pred, y, mask=right) < 1
    assert M.ssim(pred, y, mask=right) < M.ssim(pred, y, mask=left) == pytest.approx(1.0)


def test_mask_shape_mismatch_raises(y):
    with pytest.raises(ValueError):
        M.psnr(y, y, mask=np.ones((10, 10), bool))


# ------------------------------------------------------------------ inputs


def test_torch_and_numpy_inputs_agree(y):
    pred = _blur(y)
    vals_np = M.compute_all(pred, y, with_lpips=False)
    vals_t = M.compute_all(_t(pred).float()[None], _t(y).float(), with_lpips=False)
    for k in vals_np:
        assert vals_t[k] == pytest.approx(vals_np[k], rel=1e-5), k


def test_uint8_rejected(y):
    u8 = (y * 255).astype(np.uint8)
    with pytest.raises(TypeError):
        M.psnr(u8, u8)


def test_compute_all_keys(y):
    pytest.importorskip("lpips")
    assert set(M.compute_all(_blur(y), y)) == {"psnr", "ssim", "sobel", "rho", "lpips"}


def test_compute_dtype():
    assert M.compute_dtype(None) == torch.float64
    assert M.compute_dtype("cpu") == torch.float64
    assert M.compute_dtype("cuda") == torch.float32


def test_float32_path_matches_float64(y, monkeypatch):
    """The GPU path (float32) agrees with the exact CPU path far below reported precision."""
    pred = _blur(y)
    ref = M.compute_all(pred, y, with_lpips=False)
    monkeypatch.setattr(M, "compute_dtype", lambda device: torch.float32)
    f32 = M.compute_all(pred, y, with_lpips=False)
    assert f32["psnr"] == pytest.approx(ref["psnr"], abs=1e-3)
    assert f32["ssim"] == pytest.approx(ref["ssim"], abs=1e-5)
    assert f32["sobel"] == pytest.approx(ref["sobel"], rel=1e-4)
    assert f32["rho"] == pytest.approx(ref["rho"], rel=1e-4)


def test_mixed_numpy_and_tensor_inputs_share_a_device(y):
    pred = _blur(y)
    ref = M.compute_all(pred, y, with_lpips=False)
    for p, g in ((pred, _t(y)), (_t(pred), y)):
        out = M.compute_all(p, g, with_lpips=False)
        for k in ref:
            assert out[k] == pytest.approx(ref[k], rel=1e-9), k


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_numpy_pred_with_cuda_gt(y):
    pred = _blur(y)
    out = M.compute_all(pred, _t(y).float().cuda(), with_lpips=False)
    ref = M.compute_all(pred, y, with_lpips=False)
    assert out["psnr"] == pytest.approx(ref["psnr"], abs=1e-3)
