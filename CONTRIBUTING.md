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
| @ishakturk (data and training) | `src/gamesr/data.py`, `download.py`, `cache.py`, `splits.py`, `models.py`, `losses.py`, `train.py`, `predict.py`, `configs/`, `splits/` |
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

Confirmed on the real data in issue #2 (see [docs/data.md](docs/data.md)): depth is
decoded from the native LR depth file, `seg` holds CARLA 0.9.14+ ids
(`gamesr.data.SEG_CLASSES`; pole 6, traffic light 7, traffic sign 8). `seg` is cached for val
and test frames only (`None` for training frames). Change the contract only
through a PR that both of us approve.

## Colab workflow

All downloading, preprocessing, training and evaluation run on Google Colab (A100 or L4)
to benefit from its bandwidth and GPUs. Code is written locally and reaches Colab through
GitHub.

1. Write code locally on your feature branch, push it.
2. In Colab, open [`notebooks/colab_setup.ipynb`](notebooks/colab_setup.ipynb) and run it
   at the start of **every** session (set `BRANCH` to your branch). It mounts Drive,
   clones/pulls the repo, installs the package, downloads the data and runs the tests.
3. Run your experiments; write checkpoints, histories and results under
   `/content/drive/MyDrive/game-sr/` during training so a disconnect loses nothing.
   Training scripts must be able to resume from the last checkpoint.

| Where | What | Lifetime |
|---|---|---|
| `/content/data` (local disk) | raw dataset, re-downloaded each session (a few minutes) | session |
| `/content/cache` (local disk) | decoded dataset cache, copied from Drive each session | session |
| `MyDrive/game-sr/` (your Drive) | cache, checkpoints, logs, results | permanent |
| GitHub | code, configs, splits, **small** checkpoints, result CSVs/figures | permanent, shared |

**Each person uses their own Google Drive and their own Colab Secrets.** Both are tied to
the Google account running the notebook, so nothing has to be shared:

- `GITHUB_TOKEN` (only if you push from Colab): a fine-grained token limited to this
  repository with *Contents: read/write*.
- `GIT_USER_NAME`, `GIT_USER_EMAIL` (only if you commit from Colab): use your GitHub
  no-reply email.
- `HF_TOKEN` (optional): the dataset is public, a token only avoids rate limits.

Never paste a token into a notebook cell, a commit or an issue.

**Sharing between us goes through GitHub, not Drive.** Checkpoints are small (ESPCN is
~100 KB), so @ishakturk commits them and @Burakcanoztolan evaluates them directly
(`python -m gamesr.predict`, see [docs/training.md](docs/training.md)); large prediction
images are never exchanged. The decoded dataset cache (~27 GB, ~10 GB for
validation and test only) is built by `colab_setup.ipynb` in the first session on each
person's own Drive; set `CACHE_SPLITS` to the splits you need.

## Experimental hygiene

- Split is by town: **train** Town01-04, 06, 08 · **validation** Town07 · **test** Town05.
  All hyperparameters (λ, USM parameters, checkpoints) are chosen on Town07 only.
  Town05 is evaluated once, after experiments are frozen.
- Every learned model is trained with seeds `0, 1, 2`; results are reported as mean ± std.
- All inference timings are measured on the same GPU (NVIDIA L4), in one session, with no
  other job running on it.
- Data, extracted archives and prediction images are never committed (see `.gitignore`).
  Small model checkpoints (< 5 MB) and result CSVs are committed.
