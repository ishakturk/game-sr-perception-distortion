# CLAUDE.md

Instructions for AI coding assistants working in this repository. Both team members
(@ishakturk, @Burakcanoztolan) rely on this file, so it is the single source of truth for
conventions. Full details: [CONTRIBUTING.md](CONTRIBUTING.md).

## Language (strict)

- **English** for everything in the development history: code, comments, docstrings,
  commit messages, branch names, issues, PRs, review comments, README and docs.
- **Turkish** only for course deliverables handed to the instructor: the submitted
  notebook, the report, the slides, the demo, and figures/captions made for them. These
  live in `deliverables/`.
- Talking to a team member in chat in Turkish is fine; what gets written into the repo or
  GitHub follows the rules above.

## Project

Real-time single-frame super-resolution for game frames (GameIR-SR mini, 960x720 ->
1920x1440, x2). Compare Bicubic, Lanczos+USM and ESPCN trained with L1, L1+λ·VGG, and
L1 followed by adversarial fine-tuning, each with and without a log-normalised depth
(G-buffer) input channel. Metrics: PSNR, SSIM, LPIPS, Sobel edge error, high-frequency
energy ratio ρ, GPU inference time.

## Rules that must not be broken

- Town-based split: train Town01-04, 06, 08 / val Town07 / test Town05. Never tune
  anything on Town05.
- Learned models: seeds 0, 1, 2; report mean ± std.
- Timing: same GPU (NVIDIA L4) for every method, warm-up, `torch.cuda.synchronize`/CUDA
  events, batch size 1.
- Never commit data, archives or prediction images.
- Heavy work (download, preprocessing, training, evaluation) runs on Colab via
  `notebooks/colab_setup.ipynb`; each person uses their own Drive and Colab Secrets.
  Shared artefacts go through GitHub. Never write tokens into code or notebooks.
- Branch per issue (`<number>-<slug>`), Conventional Commits, PR with `Closes #<n>`,
  reviewed by the other team member.

## Layout

- `src/gamesr/` – Python package (see module docstrings for ownership).
- `tests/` – pytest unit tests; run `pytest` before opening a PR.
- `configs/` – experiment configs. `splits/` – committed split files.
- `results/` – committed CSVs/figures. `checkpoints/` – small committed weights.
- `deliverables/` – Turkish notebook, report, slides.
