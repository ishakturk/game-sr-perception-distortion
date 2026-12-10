from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from gamesr import ablation as A  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def test_lambda_curve_from_the_committed_sweeps(tmp_path):
    sweeps = A.load_sweeps()
    for key, lambdas in (("vgg", [0.0, 0.01, 0.1, 1.0]), ("gan", [0.0, 0.001, 0.01, 0.1])):
        assert sweeps[key]["lambda"].tolist() == lambdas
    # both curves start at the same L1 model
    assert sweeps["vgg"].iloc[0]["val_lpips"] == sweeps["gan"].iloc[0]["val_lpips"]
    for lang in ("en", "tr"):
        path = A.lambda_curve(lang, out_dir=tmp_path)
        assert path.is_file() and path.stat().st_size > 10_000
    assert sorted(p.name for p in tmp_path.iterdir()) == ["lambda_curve.png", "lambda_curve_tr.png"]


def test_turkish_numbers_use_a_decimal_comma():
    assert A._number(0.01, A.TEXT["tr"]["decimal"]) == "0,01"
    assert A._number(1.0, A.TEXT["en"]["decimal"]) == "1"


def test_loss_colours_match_the_main_figures():
    from gamesr import figures

    for loss in ("l1", "vgg", "gan"):
        assert A.COLOURS[loss] == figures.COLORS[loss]


def _depth_per_image():
    rows = []
    for method, shift in (("espcn_gan_rgbd", 0.0), ("espcn_gan_rgbd+depth_zero", 0.2),
                          ("espcn_gan_rgbd+depth_shuffled", -0.03), ("espcn_l1_rgbd", 0.6),
                          ("espcn_l1_rgbd_lindepth", 0.61)):
        for seed in (0, 1, 2):
            for i in range(4):
                rows.append({"split": "test", "method": method, "seed": seed, "frame_id": f"f{i}",
                             "psnr": 29.7 + shift + 0.01 * seed + 0.1 * i, "lpips": 0.12 - shift / 10,
                             "rho": 0.5})
    return pd.DataFrame(rows)


def test_depth_table_deltas_are_per_seed_differences():
    table = A.depth_table(_depth_per_image())
    assert list(zip(table["method"], table["mode"])) == [
        ("espcn_l1_rgbd", "real"), ("espcn_l1_rgbd_lindepth", "real"),
        ("espcn_gan_rgbd", "real"), ("espcn_gan_rgbd", "zero"), ("espcn_gan_rgbd", "shuffled")]
    gan = table.set_index(["method", "mode"])
    assert gan.loc[("espcn_gan_rgbd", "real"), "psnr_mean"] == pytest.approx(29.7 + 0.01 + 0.15)
    assert gan.loc[("espcn_gan_rgbd", "zero"), "psnr_delta"] == pytest.approx(0.2)
    assert gan.loc[("espcn_gan_rgbd", "zero"), "psnr_delta_std"] == pytest.approx(0.0, abs=1e-9)
    assert gan.loc[("espcn_gan_rgbd", "shuffled"), "lpips_delta"] == pytest.approx(0.003)
    assert pd.isna(gan.loc[("espcn_gan_rgbd", "real"), "psnr_delta"])

    md = A.depth_markdown(table, "test")
    assert "Town05 (test)" in md and "Δ +0.200 ± 0.000" in md and "Δ linear − log" in md
    assert "| espcn_gan_rgbd | `zero` |" in md


def test_write_depth_table(tmp_path):
    (tmp_path / "test").mkdir()
    _depth_per_image().to_csv(tmp_path / "test" / "per_image.csv", index=False)
    md = A.write_depth_table("test", tmp_path)
    assert md == tmp_path / "depth_test.md"
    assert len(pd.read_csv(tmp_path / "depth_test.csv")) == 5
