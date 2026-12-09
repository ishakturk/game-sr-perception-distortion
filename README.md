# The Perception–Distortion Tradeoff in Real-Time Game Super-Resolution

**Effect of loss functions and G-buffer depth on blur and hallucination in lightweight
super-resolution for game frames.**

Real-time AI upscalers such as NVIDIA DLSS render a game at a lower resolution and upscale
it, trading image fidelity for speed. Because of the perception–distortion tradeoff,
these methods may either **blur** thin structures or **hallucinate** texture that is not in
the ground truth. This project measures both effects, in a controlled way, on frames
rendered by Unreal Engine 4.

## Research question

In a lightweight convolutional SR network (ESPCN), how does training with

- L1,
- L1 + λ·L_VGG (perceptual loss), and
- L1 pre-training followed by adversarial fine-tuning

change the tendency to blur or hallucinate compared to classical upscaling (Bicubic,
Lanczos + unsharp masking)? And does adding a log-normalised **depth channel from the
G-buffer** reduce these artefacts, and at what cost in inference time?

## Dataset

[GameIR-SR, mini split](https://huggingface.co/datasets/LLLebin/GameIR) (MIT licence):
paired 960×720 → 1920×1440 frames rendered with UE4/CARLA, plus deferred-rendering
G-buffers (depth and semantic segmentation).

| Split | Towns |
|---|---|
| Train | Town01, 02, 03, 04, 06, 08 |
| Validation | Town07 |
| Test | Town05 (matches the dataset's official test split) |

Splitting by town means no scene appears in more than one split.

## Methods

| Family | Variants |
|---|---|
| Classical | Bicubic, Lanczos-3 + unsharp masking |
| ESPCN, RGB input | L1 · L1 + λ·VGG · L1 → adversarial fine-tune |
| ESPCN, RGB + depth input | same three losses |

Every learned model is trained with 3 seeds (0, 1, 2).

## Metrics

- **Fidelity:** PSNR, SSIM
- **Perceptual:** LPIPS
- **Edges:** Sobel edge error
- **Blur vs. hallucination:** high-frequency energy ratio ρ = E_HF(ŷ) / E_HF(y)
  (ρ < 1: blur, ρ > 1: hallucinated detail)
- **Speed:** GPU inference time (ms / FPS), every method on the same NVIDIA L4

Failure analysis uses segmentation masks (poles, traffic signs, traffic lights) and depth
masks (distant regions) to report region-wise errors automatically.

## Repository layout

```text
src/gamesr/      Python package: data, models, losses, training, metrics, evaluation
configs/         experiment configurations
splits/          committed train/val/test frame lists
tests/           pytest unit tests
notebooks/       Colab setup and exploration notebooks (English)
docs/            technical notes, e.g. data format
results/         result tables and figures (committed)
checkpoints/     small trained weights (committed)
deliverables/    course deliverables (in Turkish): notebook, report, slides
data/, outputs/  dataset and prediction images (git-ignored)
```

## Setup

Experiments run on Google Colab: open
[`notebooks/colab_setup.ipynb`](notebooks/colab_setup.ipynb) at the start of each session.
It installs everything, downloads the data and runs the tests. For local development:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest
```

The dataset layout, file formats and download command are documented in
[`docs/data.md`](docs/data.md); training, checkpoints and predictions in
[`docs/training.md`](docs/training.md).

## Team

- [@ishakturk](https://github.com/ishakturk): data pipeline, models, training
- [@Burakcanoztolan](https://github.com/Burakcanoztolan): metrics, baselines, evaluation,
  failure analysis

This is a term project for BİL458 Computer Vision (Fall 2026). See
[CONTRIBUTING.md](CONTRIBUTING.md) for the workflow.
