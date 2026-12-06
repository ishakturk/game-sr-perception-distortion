# Data: GameIR-SR mini

Source: [LLLebin/GameIR](https://huggingface.co/datasets/LLLebin/GameIR) on Hugging Face,
`mini_dataset/{train,test}/GameIR-SR` (MIT licence). Frames are rendered with CARLA/UE4.
Tracking issue: [#2](https://github.com/ishakturk/game-sr-perception-distortion/issues/2).

Numbers below come from [`notebooks/01_data_exploration.ipynb`](../notebooks/01_data_exploration.ipynb)
run on Colab (statistics on 40 random frames per split, seed 0) and from the archive headers.

## Download

```bash
python -m gamesr.download --out data            # Colab: --out /content/data
```

[`src/gamesr/download.py`](../src/gamesr/download.py) fetches the tars with `huggingface_hub`,
extracts them in place, deletes them, and writes a `.extracted-<split>` marker (with the
download and extraction times) so that repeated calls do nothing. It is only needed once, to
build the cache below; `notebooks/colab_setup.ipynb` runs it when the cache is not on Drive yet.

| Archive | Size | Content |
|---|---|---|
| `train/GameIR-SR-000000.tar` | 3.00 GB | dynamic Town01-04 |
| `train/GameIR-SR-000001.tar` | 3.00 GB | dynamic Town04, 06, **07**, 08 |
| `train/GameIR-SR-000002.tar` | 3.00 GB | static Town01-04 |
| `train/GameIR-SR-000003.tar` | 2.30 GB | static Town06, **07**, 08 |
| `test/GameIR-SR-000000.tar` | 1.49 GB | dynamic and static Town05 |

Our validation town (Town07) is inside the official *train* archives, split over two tars, so
all four train tars are always needed.

## Layout

```text
<data_root>/mini_dataset/<train|test>/GameIR-SR/GameIR-SR/
    <kind>_town<NN>/<sequence>/<res>/<stem>.rgb.png
                                     <stem>.depth.png
                                     <stem>.seg.png
                                     <stem>.json
```

| Part | Values |
|---|---|
| `kind` | `dynamic` (moving traffic) or `static` |
| `town` | `town01` ... `town08` |
| `sequence` | spawn point, `00` ... `19` (20 per town and kind) |
| `res` | `720p` = LR 960×720, `1440p` = HR 1920×1440 |
| `stem` | every 10th rendered frame: `00000000`, `00000010`, ... `00000050` (6 per sequence) |

Frame id used throughout the code and in `outputs/<method>/<seed>/<frame_id>.png`:
`<kind>_town<NN>_<sequence>_<stem>`, e.g. `dynamic_town05_04_00000010`
(`gamesr.data.Frame.frame_id`).

## Frame counts

8 towns × 2 kinds × 20 sequences × 6 frames = 1,920 frames, none with missing files.

| Split | Towns | Sequences | Frames |
|---|---|---|---|
| train | Town01-04, 06, 08 | 240 | 1,440 |
| val | Town07 | 40 | 240 |
| test | Town05 | 40 | 240 |

Each town has 120 dynamic and 120 static frames.

## Files per frame

Every frame has all three modalities **at both resolutions**; depth therefore exists natively
at the render (LR) resolution and nothing has to be downsampled.

| File | Format | Typical size (HR / LR) | Decoding |
|---|---|---|---|
| `rgb.png` | 8-bit RGBA PNG | 3.3-4.1 MB / 0.9-1.0 MB | drop alpha |
| `depth.png` | 8-bit RGBA PNG, alpha 255 | 1.0 MB / 0.36 MB | CARLA 24-bit depth, see below |
| `seg.png` | 8-bit RGBA PNG, G = B = 0 | 0.1 MB / 0.05 MB | CARLA 0.9.14+ class id in red |
| `json` | camera matrices | 0.9 KB | `extrinsic_matrix` 4×4, `intrinsic_matrix` 3×4 |

Intrinsics: HR fx = fy = 960, cx = 960, cy = 720; LR fx = fy = 480, cx = 480, cy = 360
(90° horizontal field of view). The extrinsics of LR and HR are identical.

### LR vs HR: LR is a separate render

| Comparison (RGB PSNR, 10 val frames) | dB |
|---|---|
| LR vs HR downscaled with area averaging | 29.41 |
| LR vs HR downscaled with bicubic | 28.59 |
| LR vs HR even pixels `[0::2, 0::2]` / odd pixels `[1::2, 1::2]` | 27.56 / 27.43 |
| HR vs LR upscaled with bicubic | 28.10 |

No downscale of HR reproduces LR (a derived LR would give > 40 dB), so **LR is rendered
independently at 960×720**, with its own aliasing and shading. This is the realistic setting
for real-time game upscalers (the engine renders low resolution, the network upscales), and it
means part of the LR/HR difference cannot be recovered by any SR method. Area downscaling
matches best, so LR pixel *i* covers HR pixels *2i* and *2i+1* (consistent with the intrinsics);
no sub-pixel shift has to be corrected.

### Depth

CARLA depth-camera encoding, confirmed; implemented in `gamesr.data.decode_depth`:

```text
d = 1000 · (R + 256·G + 256²·B) / (256³ − 1)   metres
```

| Check | train | val | test |
|---|---|---|---|
| far-plane pixels (d ≥ 999 m, the sky) | 33.8 % | 30.7 % | 27.8 % |
| 1st percentile, sky excluded | 4.0 m | 3.9 m | 4.0 m |
| median, sky excluded | 10.7 m | 10.8 m | 12.2 m |
| 99th percentile, sky excluded | 268 m | 159 m | 175 m |
| median relative difference, LR depth vs HR depth on the same pixels | 0.1 % | 0.1 % | 0.1 % |

The maximum decoded value is 1000 m (the far plane) and the far-plane share matches the sky
class share below. Network input (#3): `d_norm = log(1 + d) / log(1 + 1000)`, so the sky is
1.0 and the median scene depth is about 0.36.

### Segmentation

CARLA **0.9.14+** raw semantic segmentation: class id in the red channel, green and blue zero;
implemented in `gamesr.data.decode_seg`. Confirmed by the sky (id 11) in the top rows, the road
(id 1) at the bottom centre, and by eye on the overlays (notebook section 4).

| Class | id |
|---|---|
| pole | 6 |
| traffic light | 7 |
| traffic sign | 8 |

The full table (0 unlabeled ... 28 guard rail) is `CARLA_0914` in the notebook. LR and HR
segmentation agree on 98.3 % of the corresponding pixels; the rest are object edges, which
differ because LR is its own render.

**Caution for the failure analysis (#11):** the `pole` class is not only thin. It also covers
thick structures such as the elevated-railway girders and pillars in Town03. A "thin structure"
mask should keep only thin parts, e.g. pixels of the pole/sign/light mask removed by a
morphological opening with a small kernel, or pixels whose distance-transform width is below a
few HR pixels.

## Class distribution

Pixel share in % (HR, 40 random frames per split). Classes below 0.02 % in every split
(unlabeled, rider, bus, motorcycle, bicycle) are omitted.

| Class | train | val | test |
|---|---|---|---|
| road | 32.41 | 23.46 | 33.38 |
| sky | 32.29 | 32.23 | 28.36 |
| vegetation | 9.43 | 22.50 | 7.03 |
| building | 8.02 | 5.58 | 13.21 |
| sidewalk | 5.06 | 3.87 | 6.61 |
| other | 3.78 | 2.67 | 0.55 |
| terrain | 1.50 | 6.05 | 0.98 |
| wall | 1.91 | 0.00 | 1.12 |
| guard rail | 0.99 | 0.61 | 0.55 |
| road line | 0.83 | 0.72 | 1.58 |
| fence | 0.26 | 0.77 | 1.72 |
| bridge | 0.19 | 0.01 | 2.92 |
| ground | 0.67 | 0.00 | 0.15 |
| rail track | 0.52 | 0.00 | 0.16 |
| water | 0.32 | 0.02 | 0.00 |
| static | 0.24 | 0.06 | 0.21 |
| car | 0.07 | 0.25 | 0.28 |
| dynamic | 0.05 | 0.22 | 0.15 |
| truck | 0.01 | 0.02 | 0.09 |
| **pole** | 1.31 | 0.71 | 0.80 |
| **traffic light** | 0.04 | 0.02 | 0.15 |
| **traffic sign** | 0.10 | 0.24 | 0.004 |
| **thin structures (sum)** | 1.45 | 0.96 | 0.96 |

Town07 (val) is greener and more rural than the others; Town05 (test) has more buildings and
bridges. Traffic signs are almost absent from Town05, so per-class results on Town05 should be
reported for poles and traffic lights, with signs pooled into "thin structures".

## Decode speed and cache

Measured on the Colab runtime used for the notebook (2 CPU cores):

| File | ms per file |
|---|---|
| HR RGB (OpenCV / PIL) | 124 / 113 |
| HR depth / HR seg | 91 / 45 |
| LR RGB / LR depth / LR seg | 31 / 19 / 11 |

A training sample needs LR RGB + HR RGB + LR depth: about 174 ms of decoding. Decoding on the
fly would make PNG decoding, not the GPU, the bottleneck of ESPCN training. Decoding the whole
training set once takes 1,440 × 174 ms ≈ 4.2 min on one core (≈ 2 min on two), and validation
another ≈ 0.7 min.

**Decision:** decode once, keep the decoded arrays on Google Drive. Decoding on every
session would cost several minutes and a large-RAM runtime, while copying ready arrays from
Drive needs neither. [`src/gamesr/cache.py`](../src/gamesr/cache.py) writes one `.npy` file per
array and split:

```bash
python -m gamesr.cache --data data --out cache    # Colab: --data /content/data --out /content/cache
```

| Array | dtype | train | val | test |
|---|---|---|---|---|
| `lr_rgb` (N, 720, 960, 3) | uint8 | 3.0 GB | 0.5 GB | 0.5 GB |
| `hr_rgb` (N, 1440, 1920, 3) | uint8 | 11.9 GB | 2.0 GB | 2.0 GB |
| `lr_depth` (N, 720, 960), metres | float16 | 2.0 GB | 0.3 GB | 0.3 GB |
| `hr_depth` (N, 1440, 1920), metres | float16 | - | 1.3 GB | 1.3 GB |
| `hr_seg` (N, 1440, 1920), CARLA ids | uint8 | - | 0.7 GB | 0.7 GB |
| **total** | | **16.9 GB** | **4.8 GB** | **4.8 GB** |

Each split folder also holds `frames.csv` (row order and frame ids) and `manifest.json`,
written last so that an interrupted build or upload never looks complete. float16 keeps depth
to 0.05 % relative precision, below the 0.1 % LR/HR depth mismatch. `hr_depth` and `hr_seg`
are only stored for val and test, where the evaluation and failure analysis need them at the
output resolution.

`colab_setup.ipynb` copies the cache from `MyDrive/game-sr/cache` to `/content/cache` at the
start of every session; the first session downloads, builds and uploads it instead.
`gamesr.cache.load_split(cache_dir, split)` opens the arrays with `np.load(mmap_mode="r")`, so
patches are read from disk on demand and the training set does not have to fit in RAM.
Delete `MyDrive/game-sr/cache` when the project is over.

First session on a Colab L4 runtime (`colab_setup.ipynb`, all three splits):

| Step | Time |
|---|---|
| download 12.8 GB from Hugging Face (17-400 MB/s) | 183 s |
| extract the 5 tars | 34 s |
| build the cache: train / val / test | 56 s / 21 s / 22 s |
| upload to Drive: train / val / test (~175 MB/s) | 90 s / 26 s / 27 s |
| **total** | **≈ 7.7 min** |

Cache on disk: 16.9 GB (train), 4.8 GB (val), 4.8 GB (test). Peak local disk use was 62 GB of
236 GB. Later sessions skip everything but copying the cache back from Drive.

## Interface contract

The contract in [CONTRIBUTING.md](../CONTRIBUTING.md#interface-contract) is confirmed as
written: `lr` (720, 960, 3), `hr` (1440, 1920, 3), `depth` (720, 960) float32 metres from the
native LR depth file, `seg` (1440, 1920) CARLA 0.9.14+ ids from the HR segmentation file.
`gamesr.data.load_pair(frame_id)` implements it on top of the cache (float16 depth is cast
to float32) and also returns `hr_depth`. `seg` and `hr_depth` are only cached for val and
test frames and are `None` for training frames.

## Splits and datasets

The committed files `splits/{train,val,test}.csv` list every frame of each split (frame id,
town, kind, sequence, stem, folder relative to the data root). They are generated from the
cache with `python -m gamesr.splits --cache /content/cache`; `colab_setup.ipynb` checks in
every session that the cache holds exactly these frames (`gamesr.splits.check_cache`).

```python
from torch.utils.data import DataLoader
from gamesr import data as D

train = D.PatchDataset("/content/cache", "train", lr_patch=96, use_depth=True, seed=0)
loader = DataLoader(train, batch_size=16, shuffle=True, num_workers=4)
for epoch in range(epochs):
    train.set_epoch(epoch)            # new crops every epoch, independent of the worker count
    for batch in loader:              # batch["lr"]: (B, 4, 96, 96), batch["hr"]: (B, 3, 192, 192)
        ...

val = D.FrameDataset("/content/cache", "val", use_depth=True)   # full frames + frame_id
```

| Item | Value |
|---|---|
| input | RGB / 255, plus `normalize_depth(d)` as a 4th channel when `use_depth` |
| depth normalisation | `log(1 + d) / log(1 + 1000)`, one global `d_max` = far plane, in [0, 1]; `depth_norm="linear"` gives `d / 1000` for the ablation (#12) |
| patches | LR 96×96 at a random position, HR 192×192 at twice the position (grids are aligned) |
| augmentation | horizontal flip with probability 0.5, applied to LR, depth and HR together |
| randomness | crops and flips from `(seed, epoch, index)`; call `set_epoch` each epoch and keep `persistent_workers=False` |
| epoch length | every training frame `patches_per_frame` = 16 times (23,040 patches) |

`gamesr.data.network_input(lr_rgb, lr_depth)` builds the same input from full arrays, for
inference in training, baselines and evaluation.
