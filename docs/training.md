# Training, checkpoints and predictions

Owner: @ishakturk · Issues #7 (ESPCN + L1), #8 (L1 + VGG), #9 (adversarial fine-tuning)

## Model

ESPCN (Shi et al., 2016) runs every convolution at LR resolution and upsamples once at the
end with a sub-pixel convolution (`gamesr.models.ESPCN`):

| Layer | Kernel | Channels | Parameters (RGB / RGB-D) |
|---|---|---|---|
| conv + tanh | 5×5 | C_in → 64 | 4,864 / 6,464 |
| conv + tanh | 3×3 | 64 → 32 | 18,464 |
| conv | 3×3 | 32 → 3·r² = 12 | 3,468 |
| PixelShuffle | | 12 → 3, ×2 resolution | 0 |
| **Total** | | | **26,796 / 28,396** |

`C_in` is 3 (RGB) or 4 (RGB + log-normalised depth, `gamesr.data.network_input`).
Per LR pixel the convolutions cost 26,688 (RGB) / 28,288 (RGB-D) multiply-accumulates, i.e.
about 18.4 / 19.6 GMAC for one 960×720 frame. The output is clamped to [0, 1] only at
inference (`ESPCN.upscale`).

## Configs and runs

One run = one config from `configs/` + one seed (0, 1, 2). Keys not set in a config come from
`gamesr.train.DEFAULTS`; `base:` inherits another config, so variants only list what differs
(`espcn_l1_rgbd.yaml` changes only the input).

```bash
python -m gamesr.train --config configs/espcn_l1_rgb.yaml --seed 0 \
    --runs /content/drive/MyDrive/game-sr/runs --cache /content/cache --export
```

| Setting | Value |
|---|---|
| Patches | LR 96×96 / HR 192×192, random aligned crops, horizontal flip |
| Batch | 16 patches; an epoch visits every training frame 16 times (1,440 iterations) |
| Optimiser | Adam (β = 0.9, 0.999), learning rate 1e-3, cosine decay to 1e-5 |
| Iterations | 30,000 (see *Iteration budget*) |
| Validation | all 240 Town07 frames every 1,000 iterations |
| Model selection | best validation PSNR-Y → `best.pt` |

Validation PSNR uses the usual SR protocol: luma Y = (65.481·R + 128.553·G + 24.966·B + 16)/255
(BT.601), 2-pixel border crop, prediction quantised to 8 bits like the evaluated PNGs
(`gamesr.train.psnr_y`). It is only used to select the checkpoint; the reported numbers come
from `gamesr.metrics` (#4) through `gamesr.evaluate` (#10).

A run folder `<runs>/<method>/seed<k>/` holds `last.pt` (full state, every 1,000
iterations), `best.pt`, `history.json` and `config.yaml`. Running the same command again
resumes from `last.pt`; the data order depends only on `(seed, epoch)`, so a resumed run sees
the same batches as an uninterrupted one. A `RUNNING` lock file stops a second process from
training the same run on the same machine.

On Colab, the *Training* section of `notebooks/colab_setup.ipynb` runs the smoke test,
launches all config × seed runs in the background (several processes share the GPU),
plots learning curves and commits the exported files.

## Iteration budget

Rule set before the L1 runs finished: keep 30,000 iterations unless Town07 PSNR-Y still rises
over the last 5,000; otherwise retrain with 100,000. On an NVIDIA L4 with three runs sharing
the GPU, one iteration takes 15.6 ms (RGB) / 14.2 ms (RGB-D), of which 1-2.5 ms is waiting
for data; a full Town07 validation takes 11-14 s. A 30,000-iteration run takes about 15 minutes.

| Run (seeds 0, 1, 2) | Best Town07 PSNR-Y, dB | Spread over iterations 25k-30k, dB |
|---|---|---|
| `espcn_l1_rgb` | 30.327 ± 0.005 | ≤ 0.026 |
| `espcn_l1_rgbd` | 30.330 ± 0.001 | ≤ 0.025 |

PSNR-Y gained 0.02-0.09 dB between 20k and 30k iterations and is flat afterwards, so the
budget stays at 30,000 (the cosine schedule also brings the learning rate to its minimum).
These validation numbers only select checkpoints; reported results come from #10.

## Committed artefacts

`--export` copies the finished run into the repository:

| File | Content |
|---|---|
| `checkpoints/<method>/seed<k>.pt` | best weights (~115 KB) + method, seed, iteration, validation PSNR-Y, config |
| `results/train/<method>/seed<k>/history.json` | training loss every 100 iterations, validation loss/PSNR-Y every 1,000, s/iteration, GPU |

## Using a checkpoint

```python
from gamesr.models import load_model
from gamesr.predict import upscale_frame
from gamesr.data import load_pair

model, meta = load_model("checkpoints/espcn_l1_rgbd/seed0.pt", "cuda")
pair = load_pair("static_town07_12_00000020")
sr = upscale_frame(model, pair["lr"], pair["depth"], meta["config"]["data"]["depth_norm"], "cuda")
# sr: uint8 (1440, 1920, 3)
```

Prediction PNGs of the interface contract (`outputs/<method>/<seed>/<frame_id>.png`):

```bash
python -m gamesr.predict --checkpoint "checkpoints/*/seed*.pt" --split val --out outputs
```

Existing PNGs are skipped unless `--overwrite` is given; `--limit N` writes only the first N
frames. Town05 (`--split test`) is predicted only after the experiment freeze.
