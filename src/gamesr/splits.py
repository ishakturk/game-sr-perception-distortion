"""Committed town-based split files (``splits/{train,val,test}.csv``).

Owner: @ishakturk · Tracking issue: #3

The split is by town (``gamesr.utils``): train Town01-04, 06, 08 · val Town07 · test Town05.
The files record every frame of each split so that the split is reviewable and fixed in git;
``check_cache`` verifies that a cache holds exactly the committed frames. Generate them from a
built cache (or from the extracted data) with::

    python -m gamesr.splits --cache /content/cache [--out splits]
    python -m gamesr.splits --data /content/data  [--out splits]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from . import data as D

SPLITS = ("train", "val", "test")
SPLITS_DIR = Path(__file__).resolve().parents[2] / "splits"
COLUMNS = ("frame_id", "split", "town", "kind", "sequence", "stem", "frame_dir")


def frame_dir(kind: str, town: str, sequence: str) -> str:
    """Folder of a frame relative to the data root, e.g.
    ``mini_dataset/test/GameIR-SR/GameIR-SR/dynamic_town05/04``."""
    archive = "test" if D.split_of_town(town) == "test" else "train"  # Town07 is in the train tars
    return f"mini_dataset/{archive}/GameIR-SR/GameIR-SR/{kind}_{town.lower()}/{sequence}"


def _row(kind: str, town: str, sequence: str, stem: str) -> dict:
    frame = D.Frame(kind=kind, town=town, sequence=sequence, stem=stem, root=Path("."))
    return {"frame_id": frame.frame_id, "split": frame.split, "town": town, "kind": kind,
            "sequence": sequence, "stem": stem, "frame_dir": frame_dir(kind, town, sequence)}


def rows_from_data(data_root: str | Path) -> list[dict]:
    return [_row(f.kind, f.town, f.sequence, f.stem) for f in D.scan_frames(data_root)]


def rows_from_cache(cache_dir: str | Path, splits=SPLITS) -> list[dict]:
    rows = []
    for split in splits:
        if not (Path(cache_dir) / split / "frames.csv").is_file():
            continue  # e.g. an evaluation-only cache without train
        with open(Path(cache_dir) / split / "frames.csv", newline="") as fh:
            rows += [_row(r["kind"], r["town"], r["sequence"], r["stem"]) for r in csv.DictReader(fh)]
    return rows


def write_splits(rows: list[dict], out_dir: str | Path = SPLITS_DIR) -> dict[str, int]:
    """Write one CSV per split, sorted by frame id; returns the frame count per split."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in SPLITS:
        selected = sorted((r for r in rows if r["split"] == split), key=lambda r: r["frame_id"])
        if not selected:
            continue
        with open(out_dir / f"{split}.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(selected)
        counts[split] = len(selected)
    return counts


def read_split(split: str, splits_dir: str | Path = SPLITS_DIR) -> list[dict]:
    with open(Path(splits_dir) / f"{split}.csv", newline="") as fh:
        return list(csv.DictReader(fh))


def frame_ids(split: str, splits_dir: str | Path = SPLITS_DIR) -> list[str]:
    return [r["frame_id"] for r in read_split(split, splits_dir)]


def check_cache(cache_dir: str | Path, splits=SPLITS, splits_dir: str | Path = SPLITS_DIR) -> None:
    """Raise if a cached split does not hold exactly the committed frames."""
    for split in splits:
        with open(Path(cache_dir) / split / "frames.csv", newline="") as fh:
            cached = {r["frame_id"] for r in csv.DictReader(fh)}
        committed = set(frame_ids(split, splits_dir))
        if cached != committed:
            raise ValueError(f"{split}: cache and splits/{split}.csv differ "
                             f"({len(cached - committed)} only in cache, "
                             f"{len(committed - cached)} only in the split file)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache", help="built cache directory")
    source.add_argument("--data", help="extracted dataset root")
    parser.add_argument("--out", default=str(SPLITS_DIR))
    args = parser.parse_args()
    rows = rows_from_cache(args.cache) if args.cache else rows_from_data(args.data)
    print(write_splits(rows, args.out))


if __name__ == "__main__":
    main()
