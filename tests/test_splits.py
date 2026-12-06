import pytest

from gamesr import splits as S
from gamesr.utils import TEST_TOWNS, TRAIN_TOWNS, VAL_TOWNS


def test_write_read_and_check_cache(tmp_path, write_frame, make_cache):
    import numpy as np

    root = tmp_path / "data" / "mini_dataset"
    write_frame(root / "train" / "GameIR-SR" / "GameIR-SR" / "dynamic_town01" / "00", "00000000")
    write_frame(root / "train" / "GameIR-SR" / "GameIR-SR" / "static_town07" / "03", "00000010")
    write_frame(root / "test" / "GameIR-SR" / "GameIR-SR" / "static_town05" / "04", "00000000")
    rows = S.rows_from_data(tmp_path / "data")
    counts = S.write_splits(rows, tmp_path / "splits")
    assert counts == {"train": 1, "val": 1, "test": 1}
    (val,) = S.read_split("val", tmp_path / "splits")
    assert val["frame_id"] == "static_town07_03_00000010" and val["town"] == "Town07"
    assert val["frame_dir"] == "mini_dataset/train/GameIR-SR/GameIR-SR/static_town07/03"
    assert (root / ".." / val["frame_dir"]).resolve().is_dir()

    z = np.zeros((1, 4, 4, 3), np.uint8)
    make_cache(tmp_path / "cache", "val", ["static_town07_03_00000010"], z, np.ones((1, 4, 4)))
    S.check_cache(tmp_path / "cache", ["val"], tmp_path / "splits")
    assert S.rows_from_cache(tmp_path / "cache") == [r for r in rows if r["split"] == "val"]
    make_cache(tmp_path / "cache", "test", ["static_town05_09_00000000"], z, np.ones((1, 4, 4)))
    with pytest.raises(ValueError):
        S.check_cache(tmp_path / "cache", ["test"], tmp_path / "splits")


# --- the committed split files -------------------------------------------------------------

@pytest.fixture(scope="module")
def committed():
    if not all((S.SPLITS_DIR / f"{s}.csv").is_file() for s in S.SPLITS):
        pytest.skip("split files not generated yet (python -m gamesr.splits)")
    return {s: S.read_split(s) for s in S.SPLITS}


def test_committed_splits_follow_the_town_split(committed):
    expected = {"train": set(TRAIN_TOWNS), "val": set(VAL_TOWNS), "test": set(TEST_TOWNS)}
    for split, rows in committed.items():
        assert {r["town"] for r in rows} == expected[split]
        assert all(r["split"] == split for r in rows)


def test_committed_splits_share_no_frame(committed):
    ids = [r["frame_id"] for rows in committed.values() for r in rows]
    assert len(ids) == len(set(ids))


def test_committed_split_sizes(committed):
    # docs/data.md: 1,440 / 240 / 240 frames, 6 per sequence
    assert {s: len(r) for s, r in committed.items()} == {"train": 1440, "val": 240, "test": 240}
