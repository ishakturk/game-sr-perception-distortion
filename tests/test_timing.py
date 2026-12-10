import csv

import numpy as np
import pytest
import torch

from gamesr import timing as T
from gamesr.data import normalize_depth
from gamesr.models import build_espcn


def test_time_method_cpu_statistics():
    calls = []
    res = T.time_method(lambda x: calls.append(x.sum()), torch.ones(4), warmup=3, runs=7)
    assert len(calls) == 10
    assert res["runs"] == 7 and res["warmup"] == 3
    assert res["median_ms"] >= 0 and res["std_ms"] >= 0
    assert res["fps"] == pytest.approx(1000 / res["median_ms"]) or res["median_ms"] == 0


def test_depth_normalisation_matches_data_module():
    d = np.random.default_rng(0).uniform(0, 1500, (8, 9)).astype(np.float32)  # includes > d_max
    np.testing.assert_allclose(T.normalize_depth_torch(torch.from_numpy(d)).numpy(),
                               normalize_depth(d, "log"), rtol=1e-6, atol=1e-7)


def test_espcn_macs_match_docs_and_counter():
    assert T.espcn_macs(3) == 26_688 * 720 * 960  # ~18.4 GMAC (docs/training.md)
    assert T.espcn_macs(4) == 28_288 * 720 * 960  # ~19.6 GMAC
    for inputs, c in (("rgb", 3), ("rgbd", 4)):
        model = build_espcn(inputs)
        x = torch.rand(1, c, 24, 32)
        assert T.counted_macs(model, x) == T.espcn_macs(c, 24, 32)


def test_classical_macs():
    h, w = 720, 960
    assert T.analytic_macs("bicubic") == 16 * 3 * 1440 * 1920
    assert T.analytic_macs("lanczos") == 3 * 7 * (h * 1920 + 1440 * 1920)
    usm = T.analytic_macs("lanczos_usm", usm_sigma=0.5) - T.analytic_macs("lanczos")
    assert usm == 3 * 1440 * 1920 * (2 * 5 + 1)  # sigma 0.5 -> 5-tap Gaussian


def test_build_methods_shapes_and_rgbd_path():
    methods = T.build_methods(device="cpu", random_weights=True)
    assert set(methods) == set(T.METHODS)
    for name, (fn, inputs, model) in methods.items():
        y = fn(*inputs)
        assert y.shape == (1, 3, 1440, 1920), name
        assert 0 <= y.min() and y.max() <= 1
    fn, (rgb, depth), model = methods["espcn_rgbd"]
    expected = model.upscale(torch.cat([rgb, T.normalize_depth_torch(depth)], 1))
    torch.testing.assert_close(fn(rgb, depth), expected)
    assert T.count_parameters(methods["espcn_rgb"][2]) == 26_796
    assert T.count_parameters(methods["espcn_rgbd"][2]) == 28_396


def test_committed_checkpoints_load():
    methods = T.build_methods(["espcn_rgb", "espcn_rgbd"], device="cpu")
    assert methods["espcn_rgb"][2].in_channels == 3 and methods["espcn_rgbd"][2].in_channels == 4


def test_run_writes_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "LR_SHAPE", (12, 16))
    out = tmp_path / "timing.csv"
    rows = T.run(device="cpu", warmup=1, runs=3, out_csv=out, random_weights=True)
    assert [r["method"] for r in rows] == list(T.METHODS)
    read = list(csv.DictReader(out.open()))
    assert {"median_ms", "mean_ms", "std_ms", "fps", "params", "gmacs", "gpu", "driver", "cuda",
            "torch"} <= set(read[0])
