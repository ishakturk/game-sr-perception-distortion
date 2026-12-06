"""Decoded-array cache of GameIR-SR mini, built once and kept on Google Drive.

Owner: @ishakturk · Tracking issue: #2

Decoding the PNGs costs ~174 ms per training sample (``docs/data.md``), so every split is
decoded once into ``.npy`` arrays that later sessions copy from Drive and open with
``np.load(mmap_mode="r")``::

    <cache_dir>/<split>/frames.csv       frame_id, kind, town, sequence, stem (row order)
                        lr_rgb.npy       uint8   (N, 720, 960, 3)
                        hr_rgb.npy       uint8   (N, 1440, 1920, 3)
                        lr_depth.npy     float16 (N, 720, 960)    metres
                        hr_depth.npy     float16 (N, 1440, 1920)  metres, val/test only
                        hr_seg.npy       uint8   (N, 1440, 1920)  CARLA 0.9.14+ ids, val/test only
                        manifest.json    written last: a split without it is incomplete

Usage::

    python -m gamesr.cache --data /content/data --out /content/cache [--splits train val test]

float16 keeps depth to a relative precision of 0.05 %, below the 0.1 % LR/HR depth mismatch.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import data as D

CACHE_VERSION = 1
SPLITS = ("train", "val", "test")

# array name "<res>_<modality>" -> (dtype, channel dims, splits that store it)
ARRAYS = {
    "lr_rgb": (np.uint8, (3,), SPLITS),
    "hr_rgb": (np.uint8, (3,), SPLITS),
    "lr_depth": (np.float16, (), SPLITS),
    "hr_depth": (np.float16, (), ("val", "test")),
    "hr_seg": (np.uint8, (), ("val", "test")),
}


def arrays_for(split: str) -> list[str]:
    return [name for name, (_, _, splits) in ARRAYS.items() if split in splits]


def is_complete(cache_dir: str | Path, split: str) -> bool:
    return (Path(cache_dir) / split / "manifest.json").is_file()


def _decode(args: tuple[D.Frame, tuple[str, ...]]) -> dict[str, np.ndarray]:
    frame, names = args
    out = {}
    for name in names:
        res, modality = name.split("_")
        img = D.read_png(frame.path(res, modality))
        if modality == "rgb":
            out[name] = img[..., :3]
        elif modality == "depth":
            out[name] = D.decode_depth(img).astype(np.float16)
        else:
            out[name] = D.decode_seg(img)
    return out


def build_split(frames: list[D.Frame], split_dir: str | Path, split: str,
                workers: int | None = None) -> Path:
    """Decode ``frames`` into ``split_dir``; written to ``<split_dir>.tmp`` and renamed at the end."""
    split_dir = Path(split_dir)
    tmp = split_dir.with_name(split_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    names = arrays_for(split)
    t0 = time.perf_counter()

    with open(tmp / "frames.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frame_id", "kind", "town", "sequence", "stem"])
        writer.writerows([f.frame_id, f.kind, f.town, f.sequence, f.stem] for f in frames)

    # image sizes are read from the first frame (720x960 and 1440x1920 for GameIR-SR)
    hw = {res: D.read_png(frames[0].path(res, "rgb")).shape[:2] for res in D.RESOLUTIONS}
    out = {}
    for name in names:
        dtype, channels, _ = ARRAYS[name]
        shape = (len(frames), *hw[name.split("_")[0]], *channels)
        out[name] = np.lib.format.open_memmap(tmp / f"{name}.npy", mode="w+", dtype=dtype,
                                              shape=shape)

    jobs = [(f, tuple(names)) for f in frames]
    workers = workers or os.cpu_count() or 1
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = pool.map(_decode, jobs, chunksize=4)
            for i, arrays in enumerate(results):
                for name, a in arrays.items():
                    out[name][i] = a
                if (i + 1) % 200 == 0:
                    print(f"  {split}: {i + 1}/{len(frames)} frames")
    else:
        for i, job in enumerate(jobs):
            for name, a in _decode(job).items():
                out[name][i] = a
    while out:  # flush and drop every memmap reference so the folder can be renamed
        out.popitem()[1].flush()

    manifest = {"version": CACHE_VERSION, "split": split, "frames": len(frames),
                "arrays": {n: {"dtype": np.dtype(ARRAYS[n][0]).name} for n in names},
                "depth_unit": "metres", "seg_ids": "CARLA 0.9.14+",
                "build_seconds": round(time.perf_counter() - t0, 1)}
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1))
    shutil.rmtree(split_dir, ignore_errors=True)
    tmp.rename(split_dir)
    return split_dir


def build(data_root: str | Path, cache_dir: str | Path, splits=SPLITS,
          workers: int | None = None) -> None:
    """Build every requested split that is not complete yet."""
    frames = D.scan_frames(data_root)
    for split in splits:
        if is_complete(cache_dir, split):
            print(f"{split}: already cached")
            continue
        fs = [f for f in frames if f.split == split]
        if not fs:
            raise FileNotFoundError(f"no {split} frames under {data_root}")
        t0 = time.perf_counter()
        build_split(fs, Path(cache_dir) / split, split, workers)
        print(f"{split}: {len(fs)} frames cached in {time.perf_counter() - t0:.0f} s")


def load_split(cache_dir: str | Path, split: str, mmap: bool = True) -> dict:
    """Return ``{"frame_ids": [...], "lr_rgb": array, ...}`` for one cached split."""
    split_dir = Path(cache_dir) / split
    if not is_complete(cache_dir, split):
        raise FileNotFoundError(f"{split_dir} is missing or incomplete; build it with gamesr.cache")
    with open(split_dir / "frames.csv", newline="") as fh:
        out = {"frame_ids": [row["frame_id"] for row in csv.DictReader(fh)]}
    for name in arrays_for(split):
        out[name] = np.load(split_dir / f"{name}.npy", mmap_mode="r" if mmap else None)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data", help="extracted dataset root")
    parser.add_argument("--out", default="cache", help="cache directory")
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    build(args.data, args.out, args.splits, args.workers)


if __name__ == "__main__":
    main()
