# Contributing

This file is the working agreement for both team members
([@ishakturk](https://github.com/ishakturk) and
[@Burakcanoztolan](https://github.com/Burakcanoztolan)). It applies equally to both of us
and to any AI assistant either of us uses on this repository.

## Language policy

| What | Language |
|---|---|
| Code, identifiers, comments, docstrings | **English** |
| Commit messages, branch names | **English** |
| Issues, pull requests, review comments | **English** |
| README, docs, configs, logs, plot labels used during development | **English** |
| **Course deliverables:** submitted notebook (`.ipynb`), report (`.docx`/`.pdf`), slides, demo video, figures placed in the report/slides | **Turkish** |

Rule of thumb: everything that lives in the development history of this repository is
English; anything we hand in to the instructor is Turkish. Turkish deliverables live
under [`deliverables/`](deliverables/).

## Workflow

1. Every piece of work has an issue. Pick yours from the
   [issue list](https://github.com/ishakturk/game-sr-perception-distortion/issues).
2. Create a branch from `main` named `<issue-number>-<short-slug>`, e.g. `4-metrics`.
3. Commit in small steps using [Conventional Commits](https://www.conventionalcommits.org/):
   `feat: add high-frequency energy ratio`, `fix: crop border before SSIM`,
   `docs: describe depth encoding`, `test: add split leakage test`,
   `exp: L1 runs for seeds 0-2`, `chore: pin lpips version`.
4. Open a pull request whose description contains `Closes #<issue-number>`.
5. **The other team member reviews and merges.** Nobody merges their own PR. Reviewing is
   also how both of us learn every part of the project for the Q&A session.
6. Keep `main` runnable: `pytest` must pass before merging.

## File ownership

To work in parallel without merge conflicts, each module has one owner. Touching the
other person's module is fine, but mention it in the PR and ask for their review.

| Owner | Files |
|---|---|
| @ishakturk (data and training) | `src/gamesr/data.py`, `models.py`, `losses.py`, `train.py`, `configs/`, `splits/` |
| @Burakcanoztolan (metrics and evaluation) | `src/gamesr/metrics.py`, `baselines.py`, `timing.py`, `evaluate.py`, `analysis.py` |
| Shared | `src/gamesr/utils.py`, `tests/`, `README.md`, `deliverables/` |

## Interface contract

The two halves of the project meet in exactly two places:

```text
Data:        gamesr.data.load_pair(frame_id) -> dict(
                 lr     = uint8 array (720, 960, 3),
                 hr     = uint8 array (1440, 1920, 3),
                 depth  = float32 array (720, 960)    # raw depth at render resolution
                 seg    = int array (1440, 1920))     # semantic labels at HR
Predictions: outputs/<method>/<seed>/<frame_id>.png  # 1920x1440 RGB, written by
                                                       # training/baselines, read by evaluation
```

The exact depth encoding and G-buffer resolutions are confirmed in issue #2; until then
the shapes above are the target. Change the contract only through a PR that both of us
approve.

## Experimental hygiene

- Split is by town: **train** Town01-04, 06, 08 · **validation** Town07 · **test** Town05.
  All hyperparameters (λ, USM parameters, checkpoints) are chosen on Town07 only.
  Town05 is evaluated once, after experiments are frozen.
- Every learned model is trained with seeds `0, 1, 2`; results are reported as mean ± std.
- All inference timings are measured on the same GPU (NVIDIA L4), in one session, with no
  other job running on it.
- Data, extracted archives and prediction images are never committed (see `.gitignore`).
  Small model checkpoints (< 5 MB) and result CSVs are committed.
