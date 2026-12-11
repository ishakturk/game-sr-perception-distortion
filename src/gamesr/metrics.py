"""PSNR, SSIM, LPIPS, Sobel edge error, high-frequency energy ratio rho, masked variants.

Owner: @Burakcanoztolan · Tracking issue: #4

Conventions shared by every metric (they are stated once in the report, Section 2):

- ``pred`` (written :math:`\\hat y`) and ``gt`` (written :math:`y`) are single RGB frames at HR
  resolution with values in [0, 1]. Accepted layouts: NumPy ``(H, W, 3)`` or torch
  ``(3, H, W)`` / ``(1, 3, H, W)``. Computation runs in PyTorch on the device of ``pred`` (so
  evaluation can run on the GPU); NumPy inputs run on the CPU. Precision is float64 on the
  CPU and float32 on a GPU (:func:`compute_dtype`).
- **Border crop.** Following the standard SR protocol, ``crop = scale`` pixels are removed from
  every side before any metric is averaged (for x2: 2 pixels). The Sobel and high-pass filters
  are applied to the full frame first, so the crop also removes their boundary effects. SSIM
  is computed on the cropped frame and keeps only windows that fit entirely inside it (as in
  Wang et al. and ``skimage``), so its average covers another ``SSIM_WIN // 2`` = 5 pixels
  less on every side.
- **Y channel.** PSNR and SSIM use the ITU-R BT.601 luma of the standard SR protocol (MATLAB
  ``rgb2ycbcr``), :math:`Y = (16 + 65.481 R + 128.553 G + 24.966 B) / 255`.
  Sobel edge error and the HF energy ratio use full-range luma
  :math:`L = 0.299 R + 0.587 G + 0.114 B`.
- **Masks.** Every metric takes an optional boolean ``mask`` of shape ``(H, W)`` (HR pixels,
  same frame as ``pred``). It is border-cropped like the images and the metric is computed
  over :math:`M = \\{p : \\text{mask}(p)\\}` only (issue #11). ``mask=None`` means all pixels.
  An empty mask gives ``nan``.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from .utils import SCALE

__all__ = [
    "to_tensor", "rgb_to_y", "rgb_to_luma",
    "psnr", "ssim", "lpips", "sobel_magnitude", "sobel_edge_error",
    "highpass", "hf_energy", "hf_energy_ratio", "hf_ratio_map", "compute_all",
]

# SSIM constants (Wang et al., 2004)
SSIM_WIN = 11
SSIM_SIGMA = 1.5
SSIM_K1, SSIM_K2 = 0.01, 0.03

_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])


# --------------------------------------------------------------------------- input handling


def compute_dtype(device) -> torch.dtype:
    """float64 on the CPU (exact unit tests), float32 on a GPU.

    Consumer GPUs and the T4/L4 run float64 at 1/32-1/64 of the float32 rate, which made a
    full-frame evaluation ~30x slower; float32 changes PSNR/SSIM only far below the reported
    precision.
    """
    return torch.float64 if torch.device(device or "cpu").type == "cpu" else torch.float32


def to_tensor(img, device=None) -> torch.Tensor:
    """Convert an RGB frame to a tensor of shape ``(1, 3, H, W)`` (dtype: :func:`compute_dtype`)."""
    if isinstance(img, np.ndarray):
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"expected NumPy array (H, W, 3), got {img.shape}")
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)
    elif isinstance(img, torch.Tensor):
        t = img.detach()
        if t.ndim == 4:
            if t.shape[0] != 1:
                raise ValueError("metrics work on one frame at a time; got a batch of "
                                 f"{t.shape[0]}")
            t = t[0]
        if t.ndim != 3 or t.shape[0] != 3:
            raise ValueError(f"expected tensor (3, H, W) or (1, 3, H, W), got {tuple(img.shape)}")
    else:
        raise TypeError(f"unsupported image type {type(img)}")
    if not t.is_floating_point():
        raise TypeError("images must be float in [0, 1] (convert uint8 with / 255 first)")
    device = device if device is not None else t.device
    return t.to(device=device, dtype=compute_dtype(device)).unsqueeze(0)


def _mask_tensor(mask, shape, device) -> torch.Tensor | None:
    if mask is None:
        return None
    m = torch.as_tensor(np.asarray(mask) if not isinstance(mask, torch.Tensor) else mask)
    m = m.to(device=device).bool()
    if tuple(m.shape) != tuple(shape):
        raise ValueError(f"mask shape {tuple(m.shape)} does not match image {tuple(shape)}")
    return m


def _prepare(pred, gt, mask):
    """Tensors (1,3,H,W) on one device plus the boolean mask (H, W) or None.

    The device is ``pred``'s if it is a tensor, else ``gt``'s if that is a tensor, else the
    CPU, so a NumPy prediction is compared with a CUDA ground truth on the GPU.
    """
    device = next((x.device for x in (pred, gt) if isinstance(x, torch.Tensor)), torch.device("cpu"))
    p, g = to_tensor(pred, device), to_tensor(gt, device)
    if p.shape != g.shape:
        raise ValueError(f"pred {tuple(p.shape)} and gt {tuple(g.shape)} differ in shape")
    return p, g, _mask_tensor(mask, p.shape[-2:], p.device)


def _crop(x: torch.Tensor, crop: int) -> torch.Tensor:
    """Remove ``crop`` pixels from every side of the last two dimensions."""
    return x[..., crop:-crop, crop:-crop] if crop > 0 else x


def _masked_mean(x: torch.Tensor, mask: torch.Tensor | None) -> float:
    """Mean of a ``(..., H, W)`` map over the pixels selected by ``mask`` (all if None)."""
    if mask is None:
        return x.mean().item()
    if not mask.any():
        return math.nan
    return x[..., mask].mean().item()


def rgb_to_y(x: torch.Tensor) -> torch.Tensor:
    """BT.601 luma of the SR protocol, :math:`Y = (16 + 65.481R + 128.553G + 24.966B)/255`."""
    w = x.new_tensor([65.481, 128.553, 24.966]).view(1, 3, 1, 1)
    return (16.0 + (x * w).sum(1, keepdim=True)) / 255.0


def rgb_to_luma(x: torch.Tensor) -> torch.Tensor:
    """Full-range luma :math:`L = 0.299R + 0.587G + 0.114B`, shape ``(1, 1, H, W)``."""
    w = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return (x * w).sum(1, keepdim=True)


# --------------------------------------------------------------------------- distortion metrics


def psnr(pred, gt, mask=None, scale: int = SCALE, crop: int | None = None) -> float:
    r"""Peak signal-to-noise ratio on the Y channel, in dB.

    .. math::

        \mathrm{PSNR}(\hat y, y) = 10 \log_{10} \frac{1}{\mathrm{MSE}}, \qquad
        \mathrm{MSE} = \frac{1}{|M|} \sum_{p \in M} \big(Y_{\hat y}(p) - Y_y(p)\big)^2

    with :math:`Y` the BT.601 luma in [0, 1] (peak value 1) and :math:`M` the border-cropped
    (and optionally masked) pixel set. Identical images give ``inf``.
    """
    crop = scale if crop is None else crop
    p, g, m = _prepare(pred, gt, mask)
    se = _crop((rgb_to_y(p) - rgb_to_y(g)) ** 2, crop)
    mse = _masked_mean(se, None if m is None else _crop(m, crop))
    if math.isnan(mse):
        return math.nan
    return math.inf if mse == 0 else 10.0 * math.log10(1.0 / mse)


@lru_cache(maxsize=None)
def _gaussian_window(size: int, sigma: float) -> torch.Tensor:
    ax = torch.arange(size, dtype=torch.float64) - (size - 1) / 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, size, size)


def _ssim_map(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """SSIM map of two ``(1, 1, H, W)`` images, valid convolution (size H-10, W-10)."""
    w = _gaussian_window(SSIM_WIN, SSIM_SIGMA).to(x)
    c1, c2 = (SSIM_K1 * 1.0) ** 2, (SSIM_K2 * 1.0) ** 2
    mu_x, mu_y = F.conv2d(x, w), F.conv2d(y, w)
    sxx = F.conv2d(x * x, w) - mu_x ** 2
    syy = F.conv2d(y * y, w) - mu_y ** 2
    sxy = F.conv2d(x * y, w) - mu_x * mu_y
    return ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))


def ssim(pred, gt, mask=None, scale: int = SCALE, crop: int | None = None) -> float:
    r"""Structural similarity on the Y channel (Wang et al., 2004).

    .. math::

        \mathrm{SSIM}(\hat y, y) = \frac{1}{|M|} \sum_{p \in M}
        \frac{(2\mu_{\hat y}\mu_y + C_1)(2\sigma_{\hat y y} + C_2)}
             {(\mu_{\hat y}^2 + \mu_y^2 + C_1)(\sigma_{\hat y}^2 + \sigma_y^2 + C_2)}

    where the local means, variances and covariance at pixel :math:`p` are computed with an
    11x11 Gaussian window (:math:`\sigma = 1.5`), :math:`C_1 = (0.01)^2`, :math:`C_2 = (0.03)^2`
    (data range 1). Windows that do not fit entirely inside the image are discarded (as in
    Wang et al. and ``skimage`` with ``gaussian_weights=True``). Equal images give 1.
    """
    crop = scale if crop is None else crop
    p, g, m = _prepare(pred, gt, mask)
    yp, yg = _crop(rgb_to_y(p), crop), _crop(rgb_to_y(g), crop)
    smap = _ssim_map(yp, yg)
    if m is not None:
        r = SSIM_WIN // 2
        m = _crop(_crop(m, crop), r)  # window centres of the valid map
    return _masked_mean(smap, m)


# --------------------------------------------------------------------------- perceptual metric


@lru_cache(maxsize=None)
def _lpips_model(device: str, spatial: bool):
    import lpips as _lpips  # imported lazily: loading the package prints and downloads weights

    model = _lpips.LPIPS(net="alex", spatial=spatial, verbose=False).to(device).eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    return model


def lpips(pred, gt, mask=None, scale: int = SCALE, crop: int | None = None) -> float:
    r"""LPIPS distance (Zhang et al., 2018) with the AlexNet backbone (``lpips`` v0.1 weights).

    .. math::

        \mathrm{LPIPS}(\hat y, y) = \sum_{l} \frac{1}{H_l W_l} \sum_{h,w}
        \big\| w_l \odot \big(\hat\phi_l(\hat y)_{hw} - \hat\phi_l(y)_{hw}\big) \big\|_2^2

    where :math:`\hat\phi_l` are channel-normalised AlexNet activations of layer :math:`l` and
    :math:`w_l` the learned channel weights. RGB inputs are mapped from [0, 1] to [-1, 1].
    With a mask, the spatial LPIPS map (every layer's distance map upsampled to the image
    size and summed over :math:`l`) is averaged over :math:`M`. Lower is better; equal
    images give 0.
    """
    crop = scale if crop is None else crop
    p, g, m = _prepare(pred, gt, mask)
    p, g = _crop(p, crop).float() * 2 - 1, _crop(g, crop).float() * 2 - 1
    with torch.no_grad():
        if m is None:
            return _lpips_model(str(p.device), False)(p, g).item()
        dmap = _lpips_model(str(p.device), True)(p, g)  # (1, 1, H, W)
    return _masked_mean(dmap.double(), _crop(m, crop))


# --------------------------------------------------------------------------- edge metric


def sobel_magnitude(x: torch.Tensor) -> torch.Tensor:
    """Sobel gradient magnitude of a ``(1, 1, H, W)`` image (replicate padding, same size)."""
    kx = _SOBEL_X.to(x).view(1, 1, 3, 3)
    xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
    gx, gy = F.conv2d(xp, kx), F.conv2d(xp, kx.transpose(-1, -2))
    return torch.sqrt(gx ** 2 + gy ** 2)


def sobel_edge_error(pred, gt, mask=None, scale: int = SCALE, crop: int | None = None) -> float:
    r"""Sobel edge error: mean absolute difference of gradient magnitudes.

    .. math::

        E_{\mathrm{Sobel}}(\hat y, y) = \frac{1}{|M|} \sum_{p \in M}
        \big| G(\hat y)(p) - G(y)(p) \big|, \qquad
        G(x) = \sqrt{(S_x * L_x)^2 + (S_y * L_x)^2}

    with :math:`L_x` the full-range luma of :math:`x`, :math:`S_x = [-1\,0\,1; -2\,0\,2; -1\,0\,1]`
    and :math:`S_y = S_x^\top`. Lower is better; equal images give 0.
    """
    crop = scale if crop is None else crop
    p, g, m = _prepare(pred, gt, mask)
    diff = _crop((sobel_magnitude(rgb_to_luma(p)) - sobel_magnitude(rgb_to_luma(g))).abs(), crop)
    return _masked_mean(diff, None if m is None else _crop(m, crop))


# --------------------------------------------------------------------------- high-frequency energy


def highpass(x: torch.Tensor, scale: int = SCALE) -> torch.Tensor:
    r"""Ideal high-pass :math:`H * x` keeping frequencies above the LR Nyquist frequency.

    For an HR image sampled at 1 cycle/pixel the LR grid of an x``scale`` upscaler has Nyquist
    frequency :math:`f_N = 1 / (2\,\mathrm{scale})` cycles/HR pixel (0.25 for x2). The LR
    passband is the square :math:`|f_x| \le f_N, |f_y| \le f_N`; :math:`H` removes it and keeps
    the rest, i.e. exactly the band the upscaler has to create.

    The filter is applied in the Fourier domain on the symmetrically extended image (so the
    periodic boundary of the DFT introduces no artificial edges); ``x`` is ``(1, C, H, W)``.
    """
    h, w = x.shape[-2:]
    xe = torch.cat([x, x.flip(-1)], dim=-1)
    xe = torch.cat([xe, xe.flip(-2)], dim=-2)  # (2H, 2W) even extension
    fy = torch.fft.fftfreq(2 * h, device=x.device, dtype=x.dtype).abs()
    fx = torch.fft.rfftfreq(2 * w, device=x.device, dtype=x.dtype)
    fn = 1.0 / (2 * scale)
    keep = ~((fy[:, None] <= fn) & (fx[None, :] <= fn))
    hp = torch.fft.irfft2(torch.fft.rfft2(xe) * keep, s=(2 * h, 2 * w))
    return hp[..., :h, :w]


def hf_energy(x, mask=None, scale: int = SCALE, crop: int | None = None) -> float:
    r"""High-frequency energy :math:`E_{HF}(x; M) = \sum_{p \in M} |(H * L_x)(p)|^2`.

    :math:`H` is the high-pass of :func:`highpass` and :math:`L_x` the full-range luma.
    """
    crop = scale if crop is None else crop
    t = to_tensor(x, x.device if isinstance(x, torch.Tensor) else None)
    m = _mask_tensor(mask, t.shape[-2:], t.device)
    e = _crop(highpass(rgb_to_luma(t), scale) ** 2, crop)
    if m is None:
        return e.sum().item()
    m = _crop(m, crop)
    return e[..., m].sum().item() if m.any() else math.nan


def hf_energy_ratio(pred, gt, mask=None, scale: int = SCALE, crop: int | None = None) -> float:
    r"""High-frequency energy ratio.

    .. math::

        \rho(\hat y, y) = \frac{E_{HF}(\hat y; M)}{E_{HF}(y; M)}, \qquad
        E_{HF}(x; M) = \sum_{p \in M} \big|(H * L_x)(p)\big|^2

    where :math:`H` is an ideal high-pass filter that keeps frequencies above the LR Nyquist
    frequency :math:`f_N = 1/(2\,\mathrm{scale})` cycles/pixel (the band the upscaler has to
    create) and :math:`L_x` the full-range luma. :math:`\rho < 1` means missing detail (blur),
    :math:`\rho > 1` means more high-frequency energy than the ground truth (hallucinated
    detail, ringing or noise); :math:`\rho = 1` for equal images. ``nan`` if the ground truth
    has no high-frequency energy in :math:`M`.
    """
    crop = scale if crop is None else crop
    p, g, m = _prepare(pred, gt, mask)
    ep = _crop(highpass(rgb_to_luma(p), scale) ** 2, crop)
    eg = _crop(highpass(rgb_to_luma(g), scale) ** 2, crop)
    if m is not None:
        m = _crop(m, crop)
        if not m.any():
            return math.nan
        ep, eg = ep[..., m], eg[..., m]
    num, den = ep.sum().item(), eg.sum().item()
    return num / den if den > 0 else math.nan


def hf_ratio_map(pred, gt, window: int = 32, scale: int = SCALE, eps: float = 1e-8) -> np.ndarray:
    r"""Local :math:`\rho` map for visualisation (sliding window, stride 1).

    .. math::

        \rho_w(p) = \frac{\sum_{q \in W(p)} |(H * L_{\hat y})(q)|^2 + \varepsilon}
                         {\sum_{q \in W(p)} |(H * L_y)(q)|^2 + \varepsilon}

    with :math:`W(p)` the ``window`` x ``window`` neighbourhood of :math:`p` (clipped at the
    image border). Returns a float NumPy array of shape ``(H, W)``; plot it on a log scale
    (e.g. ``log2``) so that blur and hallucination are symmetric around 0.
    """
    p, g, _ = _prepare(pred, gt, None)
    ep = highpass(rgb_to_luma(p), scale) ** 2
    eg = highpass(rgb_to_luma(g), scale) ** 2
    h, w = p.shape[-2:]
    lo, hi = (window - 1) // 2, window // 2

    def local_sum(e):  # box sum via an integral image (exact, O(HW))
        c = F.pad(e[0, 0], (1, 0, 1, 0)).cumsum(0).cumsum(1)
        ys = torch.arange(h, device=e.device)
        xs = torch.arange(w, device=e.device)
        y0, y1 = (ys - lo).clamp(0, h), (ys + hi + 1).clamp(0, h)
        x0, x1 = (xs - lo).clamp(0, w), (xs + hi + 1).clamp(0, w)
        return (c[y1][:, x1] - c[y0][:, x1] - c[y1][:, x0] + c[y0][:, x0])

    return ((local_sum(ep) + eps) / (local_sum(eg) + eps)).cpu().numpy()


# --------------------------------------------------------------------------- many regions at once


def region_metrics(pred, gt, masks: dict, scale: int = SCALE, crop: int | None = None) -> dict[str, dict]:
    r"""PSNR, Sobel error and :math:`\rho` of one frame over many regions (issue #11).

    Same definitions as :func:`psnr`, :func:`sobel_edge_error` and :func:`hf_energy_ratio`
    with ``mask=masks[name]``, but the per-pixel maps are computed once and only reduced per
    region. Besides the metrics every entry holds the sums needed to pool regions over frames:
    ``n`` (pixels after the border crop), ``sse`` (sum of squared Y errors), ``sobel_sum``,
    ``e_pred`` and ``e_gt`` (high-frequency energies). A mask of ``None`` means all pixels;
    an empty region gives ``nan`` metrics and ``n = 0``.
    """
    crop = scale if crop is None else crop
    p, g, _ = _prepare(pred, gt, None)
    se = _crop((rgb_to_y(p) - rgb_to_y(g)) ** 2, crop)[0, 0]
    lp, lg = rgb_to_luma(p), rgb_to_luma(g)
    sob = _crop((sobel_magnitude(lp) - sobel_magnitude(lg)).abs(), crop)[0, 0]
    ep = _crop(highpass(lp, scale) ** 2, crop)[0, 0]
    eg = _crop(highpass(lg, scale) ** 2, crop)[0, 0]
    out = {}
    for name, mask in masks.items():
        m = _mask_tensor(mask, p.shape[-2:], p.device)
        if m is None:
            vals = [x.sum().item() for x in (se, sob, ep, eg)]
            n = se.numel()
        else:
            m = _crop(m, crop)
            n = int(m.sum().item())
            vals = [x[m].sum().item() for x in (se, sob, ep, eg)] if n else [0.0] * 4
        sse, sob_sum, e_p, e_g = vals
        mse = sse / n if n else math.nan
        out[name] = {
            "psnr": math.nan if not n else (math.inf if mse == 0 else 10.0 * math.log10(1.0 / mse)),
            "sobel": sob_sum / n if n else math.nan,
            "rho": e_p / e_g if n and e_g > 0 else math.nan,
            "n": n, "sse": sse, "sobel_sum": sob_sum, "e_pred": e_p, "e_gt": e_g,
        }
    return out


def region_sums(pred, gt, codes, n_codes: int, scale: int = SCALE, crop: int | None = None) -> torch.Tensor:
    r"""Per-code sums for :func:`region_metrics` in one pass (fast path of issue #11).

    ``codes`` is an integer map ``(H, W)`` in ``[0, n_codes)``; every region is a set of codes.
    Returns a CPU float64 tensor ``(5, n_codes)`` with rows ``n``, ``sse``, ``sobel_sum``,
    ``e_pred``, ``e_gt`` over the border-cropped pixels of each code (definitions as in
    :func:`region_metrics`).
    """
    crop = scale if crop is None else crop
    p, g, _ = _prepare(pred, gt, None)
    c = torch.as_tensor(codes, device=p.device).long()
    if tuple(c.shape) != tuple(p.shape[-2:]):
        raise ValueError(f"codes shape {tuple(c.shape)} does not match image {tuple(p.shape[-2:])}")
    c = _crop(c, crop).reshape(-1)
    lp, lg = rgb_to_luma(p), rgb_to_luma(g)
    maps = [
        _crop((rgb_to_y(p) - rgb_to_y(g)) ** 2, crop),
        _crop((sobel_magnitude(lp) - sobel_magnitude(lg)).abs(), crop),
        _crop(highpass(lp, scale) ** 2, crop),
        _crop(highpass(lg, scale) ** 2, crop),
    ]
    rows = [torch.bincount(c, minlength=n_codes).to(maps[0].dtype)]
    rows += [torch.bincount(c, weights=m.reshape(-1), minlength=n_codes) for m in maps]
    return torch.stack(rows).double().cpu()


def metrics_from_sums(n, sse, sobel_sum, e_pred, e_gt) -> dict:
    """PSNR, Sobel error and rho of a region from its sums (``nan`` for an empty region)."""
    n = int(round(n))
    mse = sse / n if n else math.nan
    return {
        "psnr": math.nan if not n else (math.inf if mse == 0 else 10.0 * math.log10(1.0 / mse)),
        "sobel": sobel_sum / n if n else math.nan,
        "rho": e_pred / e_gt if n and e_gt > 0 else math.nan,
        "n": n, "sse": sse, "sobel_sum": sobel_sum, "e_pred": e_pred, "e_gt": e_gt,
    }


# --------------------------------------------------------------------------- all at once


def compute_all(pred, gt, mask=None, scale: int = SCALE, with_lpips: bool = True) -> dict:
    """All scalar metrics of one frame as a dict (keys used as CSV columns by #10)."""
    out = {
        "psnr": psnr(pred, gt, mask, scale),
        "ssim": ssim(pred, gt, mask, scale),
        "sobel": sobel_edge_error(pred, gt, mask, scale),
        "rho": hf_energy_ratio(pred, gt, mask, scale),
    }
    if with_lpips:
        out["lpips"] = lpips(pred, gt, mask, scale)
    return out
