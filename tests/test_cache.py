import numpy as np
import pytest

from gamesr import cache as C


@pytest.fixture
def dataset(tmp_path, write_frame):
    """Two train frames (Town01), one val frame (Town07), one test frame (Town05)."""
    root = tmp_path / "data" / "mini_dataset"
    expected = {
        "dynamic_town01_00_00000000": write_frame(root / "train" / "dynamic_town01" / "00", "00000000", seed=1),
        "dynamic_town01_00_00000010": write_frame(root / "train" / "dynamic_town01" / "00", "00000010", seed=2),
        "static_town07_03_00000000": write_frame(root / "train" / "static_town07" / "03", "00000000", seed=3),
        "static_town05_04_00000000": write_frame(root / "test" / "static_town05" / "04", "00000000", seed=4),
    }
    return tmp_path / "data", expected


@pytest.mark.parametrize("workers", [1, 2])
def test_build_and_load_round_trip(tmp_path, dataset, workers):
    data_root, expected = dataset
    cache_dir = tmp_path / "cache"

    C.build(data_root, cache_dir, workers=workers)

    for split, n in (("train", 2), ("val", 1), ("test", 1)):
        assert C.is_complete(cache_dir, split)
        assert not (cache_dir / f"{split}.tmp").exists()
        cached = C.load_split(cache_dir, split)
        assert len(cached["frame_ids"]) == n
        assert set(cached) == {"frame_ids", *C.arrays_for(split)}
        for i, frame_id in enumerate(cached["frame_ids"]):
            exp = expected[frame_id]
            np.testing.assert_array_equal(cached["lr_rgb"][i], exp["lr_rgb"])
            np.testing.assert_array_equal(cached["hr_rgb"][i], exp["hr_rgb"])
            assert cached["lr_depth"].dtype == np.float16
            np.testing.assert_allclose(cached["lr_depth"][i], exp["lr_depth"], rtol=1e-3)
            if split != "train":
                np.testing.assert_allclose(cached["hr_depth"][i], exp["hr_depth"], rtol=1e-3)
                np.testing.assert_array_equal(cached["hr_seg"][i], exp["hr_seg"])


def test_train_split_has_no_eval_arrays():
    assert "hr_seg" not in C.arrays_for("train")
    assert "hr_depth" not in C.arrays_for("train")
    assert {"hr_seg", "hr_depth"} <= set(C.arrays_for("test"))


def test_build_skips_complete_splits(tmp_path, dataset, capsys):
    data_root, _ = dataset
    C.build(data_root, tmp_path / "cache", splits=["val"], workers=1)
    C.build(data_root, tmp_path / "cache", splits=["val"], workers=1)
    assert "val: already cached" in capsys.readouterr().out


def test_incomplete_split_is_rejected(tmp_path):
    (tmp_path / "cache" / "train").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        C.load_split(tmp_path / "cache", "train")
