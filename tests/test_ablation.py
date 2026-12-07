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
