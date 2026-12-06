"""Download and extract the GameIR-SR mini split from Hugging Face.

Owner: @ishakturk · Tracking issue: #2

Usage (Colab: ``/content/data``; locally: ``data/``, both git-ignored)::

    python -m gamesr.download --out /content/data [--splits train test] [--keep-tars]

Archives (MIT licence, https://huggingface.co/datasets/LLLebin/GameIR):
``mini_dataset/train/GameIR-SR`` has 4 tars (~11.3 GB, Town01-04 and 06-08) and
``mini_dataset/test/GameIR-SR`` has 1 tar (~1.5 GB, Town05). A ``.extracted-<split>`` marker
makes repeated calls for that split a no-op. Set ``HF_TOKEN`` in the environment to avoid rate limits.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from pathlib import Path

REPO_ID = "LLLebin/GameIR"
SPLITS = ("train", "test")


def download(out_dir: str | Path, splits=SPLITS, delete_tars: bool = True,
             max_workers: int = 8) -> Path:
    """Download the requested splits into ``out_dir`` and extract every tar in place."""
    from huggingface_hub import snapshot_download

    out_dir = Path(out_dir)
    splits = [s for s in splits if not (out_dir / f".extracted-{s}").exists()]
    if not splits:
        print(f"Already extracted: {out_dir}")
        return out_dir

    t0 = time.perf_counter()
    snapshot_download(repo_id=REPO_ID, repo_type="dataset",
                      allow_patterns=[f"mini_dataset/{s}/GameIR-SR/*" for s in splits],
                      local_dir=out_dir, max_workers=max_workers)
    t1 = time.perf_counter()
    print(f"Downloaded in {t1 - t0:.0f} s")

    for split in splits:
        for tar in sorted(out_dir.glob(f"mini_dataset/{split}/GameIR-SR/*.tar")):
            print("Extracting", tar.name, "from", split)
            subprocess.run(["tar", "-xf", str(tar), "-C", str(tar.parent)], check=True)
            if delete_tars:
                tar.unlink()
    t2 = time.perf_counter()
    print(f"Extracted in {t2 - t1:.0f} s")

    cache = out_dir / ".cache"  # huggingface_hub bookkeeping, not needed afterwards
    if delete_tars and cache.is_dir():
        shutil.rmtree(cache)
    for split in splits:
        (out_dir / f".extracted-{split}").write_text(
            f"download_s={t1 - t0:.0f}\nextract_s={t2 - t1:.0f}\n")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data", help="target directory")
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    parser.add_argument("--keep-tars", action="store_true", help="do not delete the tars")
    args = parser.parse_args()
    download(args.out, args.splits, delete_tars=not args.keep_tars)


if __name__ == "__main__":
    main()
