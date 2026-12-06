import numpy as np

from gamesr.utils import TEST_TOWNS, TRAIN_TOWNS, VAL_TOWNS, set_seed


def test_set_seed_is_reproducible():
    set_seed(0)
    a = np.random.rand(5)
    set_seed(0)
    b = np.random.rand(5)
    assert np.array_equal(a, b)


def test_town_split_is_disjoint():
    train, val, test = set(TRAIN_TOWNS), set(VAL_TOWNS), set(TEST_TOWNS)
    assert not (train & val) and not (train & test) and not (val & test)
