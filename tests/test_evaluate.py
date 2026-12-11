import math

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from gamesr import evaluate as E
from gamesr import figures as Fg
from gamesr.models import build_espcn

IDS = ["dynamic_town07_00_00000000", "dynamic_town07_00_00000010", "static_town07_01_00000000"]


@pytest.fixture
def cache(tmp_path, make_cache):
    rng = np.random.default_rng(0)
    lr = rng.integers(0, 256, (3, 32, 40, 3), dtype=np.uint8)
    make_cache(tmp_path / "cache", "val", IDS, lr, rng.uniform(1, 100, (3, 32, 40)))
    return tmp_path / "cache"


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(0)
    model = build_espcn("rgbd")
    cfg = {"model": {"inputs": "rgbd", "activation": "tanh"}, "data": {"depth_norm": "log"}}
    path = tmp_path / "ckpt" / "seed1.pt"
    path.parent.mkdir()
    torch.save({"method": "espcn_l1_rgbd", "seed": 1, "iteration": 10, "config": cfg,
                "model": model.state_dict()}, path)
    return path


def test_run_scores_and_resumes(tmp_path, cache, checkpoint, capsys):
    pytest.importorskip("lpips")
    sources = [("bicubic", 0, "bicubic")] + E.checkpoint_sources([checkpoint])
    out = E.run("val", sources, cache, "cpu", tmp_path / "results")
    df = pd.read_csv(out)
    assert len(df) == 2 * len(IDS)
    assert set(df["method"]) == {"bicubic", "espcn_l1_rgbd"}
    assert set(E.METRICS) <= set(df.columns)
    assert df[list(E.METRICS)].notna().all().all()

    E.run("val", sources, cache, "cpu", tmp_path / "results")  # resume: nothing recomputed
    assert "already evaluated" in capsys.readouterr().out
    assert len(pd.read_csv(out)) == 2 * len(IDS)


def test_png_mode_matches_on_the_fly(tmp_path, cache):
    from gamesr.baselines import predict

    predict(methods=("bicubic",), splits=("val",), cache_dir=cache, out_dir=tmp_path / "outputs", device="cpu")
    fly = E.score_source("bicubic", 0, "bicubic", "val", cache, "cpu", with_lpips=False)
    png = E.score_pngs("bicubic", 0, "val", tmp_path / "outputs", cache, "cpu", with_lpips=False)
    for a, b in zip(fly, png):
        assert a["frame_id"] == b["frame_id"]
        for k in ("psnr", "ssim", "sobel", "rho"):
            assert a[k] == pytest.approx(b[k], rel=1e-9), k


def test_test_split_needs_freeze(tmp_path):
    with pytest.raises(SystemExit):
        E.run("test", [("bicubic", 0, "bicubic")], out_root=tmp_path)
    assert not (tmp_path / "test" / "FREEZE.md").exists()


def test_freeze_note_written(tmp_path):
    E._check_freeze(tmp_path, True, [("bicubic", 0, "bicubic")])
    note = (tmp_path / "test" / "FREEZE.md").read_text(encoding="utf-8")
    assert "Date:" in note and "bicubic" in note
    E._check_freeze(tmp_path, False, None)  # already frozen: a resumed test run may continue


def _per_image():
    rows = []
    rng = np.random.default_rng(0)
    for method, seeds, base in (("bicubic", [0], 30.0), ("espcn_l1_rgb", [0, 1, 2], 30.3),
                                ("espcn_gan_rgbd", [0, 1, 2], 29.7)):
        for s in seeds:
            for i in range(4):
                rows.append({"split": "val", "method": method, "seed": s, "frame_id": f"f{i}",
                             "psnr": base + 0.1 * s + rng.normal(0, 1), "ssim": 0.88, "lpips": 0.15 - 0.01 * s,
                             "sobel": 0.06, "rho": 0.1 + 0.1 * s})
    return pd.DataFrame(rows)


def test_summarize_seed_and_image_std(tmp_path):
    df = _per_image()
    timing = tmp_path / "timing.csv"
    pd.DataFrame([{"method": "bicubic", "precision": "fp32", "median_ms": 0.5, "fps": 2000},
                  {"method": "espcn_rgb", "precision": "fp32", "median_ms": 3.0, "fps": 333},
                  {"method": "espcn_rgb", "precision": "fp16", "median_ms": 1.0, "fps": 1000}]).to_csv(timing, index=False)
    main = E.summarize(df, timing)
    assert list(main["method"]) == ["bicubic", "espcn_l1_rgb", "espcn_gan_rgbd"]  # METHOD_ORDER
    l1 = main.set_index("method").loc["espcn_l1_rgb"]
    seed_means = df[df.method == "espcn_l1_rgb"].groupby("seed")["rho"].mean()
    assert l1["rho_mean"] == pytest.approx(seed_means.mean())
    assert l1["rho_std_seeds"] == pytest.approx(seed_means.std(ddof=1))
    assert l1["n_seeds"] == 3 and l1["n_images"] == 4
    assert l1["ms"] == 3.0  # fp32 row of the shared ESPCN-RGB architecture
    bic = main.set_index("method").loc["bicubic"]
    assert math.isnan(bic["psnr_std_seeds"]) and bic["psnr_std_images"] > 0
    assert math.isnan(main.set_index("method").loc["espcn_gan_rgbd", "ms"])  # no RGB-D timing row

    md = E.markdown_table(main, "val")
    assert "bicubic †" in md and "Town07" in md and "±" in md


def test_figures_render(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    folder = tmp_path / "val"
    folder.mkdir()
    main = E.summarize(_per_image(), None)
    main["ms"] = [0.5, 3.0, 3.2]
    main.to_csv(folder / "main.csv", index=False)
    train = tmp_path / "train" / "espcn_l1_rgb" / "seed0"
    train.mkdir(parents=True)
    train.joinpath("history.json").write_text(
        '{"val": [{"iteration": 1000, "val_psnr_y": 29.0}, {"iteration": 2000, "val_psnr_y": 30.0}]}')
    paths = Fg.make_all("val", ("en", "tr"), tmp_path, tmp_path / "train")
    names = sorted(p.name for p in paths)
    assert names == sorted(f"{n}_{l}.png" for n in ("pd_plane", "rho", "speed_quality", "learning_curves")
                           for l in ("en", "tr"))
    assert all(p.stat().st_size > 10_000 for p in paths)


def test_labels():
    assert Fg.family("espcn_vgg_rgbd") == "vgg" and Fg.input_of("espcn_vgg_rgbd") == "rgbd"
    assert Fg.family("lanczos_usm") == "classical" and Fg.input_of("bicubic") is None
    assert Fg.label("espcn_gan_rgb", "tr") == "L1 → GAN (RGB)"
    assert Fg.label("bicubic", "tr") == "Bikübik"
    assert E.architecture("espcn_vgg_rgbd") == "espcn_rgbd"


def test_depth_modes_are_methods_of_their_own(tmp_path, cache, checkpoint):
    sources = [("bicubic", 0, "bicubic")] + E.checkpoint_sources([checkpoint])
    expanded = E.with_depth_modes(sources, ["real", "zero", "shuffled"])
    assert [m for m, _, _ in expanded] == ["bicubic", "espcn_l1_rgbd", "espcn_l1_rgbd+depth_zero",
                                          "espcn_l1_rgbd+depth_shuffled"]
    assert expanded[2][2] == (checkpoint, "zero")
    assert E.with_depth_modes(sources) == sources
    with pytest.raises(ValueError, match="depth mode"):
        E.with_depth_modes(sources, ["noise"])

    psnr = {m: [r["psnr"] for r in E.score_source(m, s, src, "val", cache, "cpu", with_lpips=False)]
            for m, s, src in expanded[1:]}
    assert psnr["espcn_l1_rgbd+depth_zero"] != psnr["espcn_l1_rgbd"]
    assert psnr["espcn_l1_rgbd+depth_shuffled"] != psnr["espcn_l1_rgbd"]


def test_ablation_methods_take_the_timing_of_their_architecture():
    assert E.architecture("espcn_l1_rgbd_lindepth") == "espcn_rgbd"
    assert E.architecture("espcn_gan_rgbd+depth_shuffled") == "espcn_rgbd"
    assert E.architecture("espcn_vgg_rgb_lam0.1") == "espcn_rgb"
    assert E.architecture("lanczos_usm") == "lanczos_usm"
