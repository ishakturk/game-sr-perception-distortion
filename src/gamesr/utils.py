"""Shared helpers: seeding and reproducibility."""

import os
import random

import numpy as np

SEEDS = (0, 1, 2)
TRAIN_TOWNS = ("Town01", "Town02", "Town03", "Town04", "Town06", "Town08")
VAL_TOWNS = ("Town07",)
TEST_TOWNS = ("Town05",)
SCALE = 2


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and (if installed) PyTorch for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
