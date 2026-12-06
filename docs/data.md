# Data: GameIR-SR mini

Source: [LLLebin/GameIR](https://huggingface.co/datasets/LLLebin/GameIR) on Hugging Face,
`mini_dataset/{train,test}/GameIR-SR` (MIT licence). Frames are rendered with CARLA/UE4.
Tracking issue: [#2](https://github.com/ishakturk/game-sr-perception-distortion/issues/2).

> Rows marked **to verify** are filled from the summary printed by
> [`notebooks/01_data_exploration.ipynb`](../notebooks/01_data_exploration.ipynb) on Colab.
> Everything else was read from the tar and PNG headers of the archives.

## Download

```bash
python -m gamesr.download --out data            # Colab: --out /content/data
```

[`src/gamesr/download.py`](../src/gamesr/download.py) fetches the tars with `huggingface_hub`,
extracts them in place, deletes them, and writes a `.extracted` marker so that repeated calls
do nothing. `notebooks/colab_setup.ipynb` calls it at the start of every session.

| Archive | Size | Content (sampled) |
|---|---|---|
| `train/GameIR-SR-000000.tar` | 3.00 GB | dynamic Town01-04 |
| `train/GameIR-SR-000001.tar` | 3.00 GB | dynamic Town04, 06, **07**, 08 |
| `train/GameIR-SR-000002.tar` | 3.00 GB | static Town01-04 |
| `train/GameIR-SR-000003.tar` | 2.30 GB | static Town06, **07**, 08 |
| `test/GameIR-SR-000000.tar` | 1.49 GB | dynamic and static Town05 |

Our validation town (Town07) is inside the official *train* archives, split over two tars,
so all four train tars are always needed. Download and extraction time on Colab: **to verify**.
Disk use after extraction: **to verify**.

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
| `sequence` | spawn point, `00`, `01`, ... (observed up to `18`) |
| `res` | `720p` = LR 960×720, `1440p` = HR 1920×1440 |
| `stem` | frame number, every 10th rendered frame: `00000000`, `00000010`, ... `00000050` (6 frames per sequence in the sampled sequences) |

Frame id used throughout the code and in `outputs/<method>/<seed>/<frame_id>.png`:
`<kind>_town<NN>_<sequence>_<stem>`, e.g. `dynamic_town05_04_00000010`
(`gamesr.data.Frame.frame_id`).

## Files per frame

Every frame has all three modalities **at both resolutions**, so depth exists natively at the
render (LR) resolution and nothing has to be downsampled.

| File | Format | Typical size (HR / LR) | Decoding |
|---|---|---|---|
| `rgb.png` | 8-bit RGBA PNG | 3.3-4.1 MB / 0.9-1.0 MB | drop alpha |
| `depth.png` | 8-bit RGBA PNG | 1.0 MB / 0.36 MB | CARLA 24-bit depth, see below |
| `seg.png` | 8-bit RGBA PNG | 0.1 MB / 0.05 MB | CARLA class id in red, see below |
| `json` | camera matrices | 0.9 KB | `extrinsic_matrix` 4×4, `intrinsic_matrix` 3×4 |

HR intrinsics: fx = fy = 960, cx = 960, cy = 720, i.e. a 90° horizontal field of view.
LR intrinsics: **to verify** (expected fx = fy = 480, cx = 480, cy = 360).

### LR vs HR

Whether LR is an independent render (its own aliasing) or a downscaled HR, and which pixel grid
it uses: **to verify** (notebook section 2, `lr_vs_hr_psnr_db`). This matters for the report:
an independent render is the realistic setting for real-time upscalers.

### Depth

Hypothesis (CARLA depth camera), implemented in `gamesr.data.decode_depth`:

```text
d = 1000 · (R + 256·G + 256²·B) / (256³ − 1)   metres,  far plane (sky) = 1000 m
```

| Check | Result |
|---|---|
| alpha always 255 | **to verify** |
| far-plane pixels are the sky class | **to verify** |
| depth range and percentiles (sky excluded) | **to verify** |
| LR depth equals HR depth on the same pixels | **to verify** |

Network input (issue #3): `d_norm = log(1 + d) / log(1 + d_max)` with one global
`d_max` = 1000 m (the far plane) unless the check above shows otherwise.

### Segmentation

Hypothesis (CARLA raw semantic segmentation): class id in the red channel, green and blue zero;
implemented in `gamesr.data.decode_seg`. CARLA renumbered its classes in 0.9.14, so the table
is decided on the data:

| Check | Result |
|---|---|
| green and blue channels all zero | **to verify** |
| CARLA label table | **to verify** (`carla_0.9.14+` or `carla_0.9.10-0.9.13`) |
| id of pole / traffic sign / traffic light | **to verify** (6 / 8 / 7 in 0.9.14+, 5 / 12 / 18 before) |
| LR segmentation equals HR segmentation on the same pixels | **to verify** |

## Frame counts

| Split | Towns | Sequences | Frames |
|---|---|---|---|
| train | Town01-04, 06, 08 | **to verify** | **to verify** |
| val | Town07 | **to verify** | **to verify** |
| test | Town05 | **to verify** | **to verify** |

Estimate from the archive sizes (~6.4 MB per frame): about 1,750 frames in the train archives
and about 230 in the test archive.

## Class distribution

Pixel share per split, HR, 40 random frames per split: **to verify** (notebook section 5; table
for report section 3). Thin structures (pole + sign + light): **to verify**.

## Decode speed and cache

| Item | Value |
|---|---|
| decode time per file (HR RGB / LR RGB / LR depth) | **to verify** |
| whole training set, all cores | **to verify** |
| in-memory training set (uint8 RGB + float16 LR depth) | **to verify** |

Decision: **to verify**. If the training set decodes in a few minutes and fits in RAM, the
dataset (#3) decodes it into memory at start-up and no disk cache is needed. A full HR cache would
not fit in the 15 GB of a free Google Drive.

## Interface contract

The contract in [CONTRIBUTING.md](../CONTRIBUTING.md#interface-contract) holds as written:
`lr` (720, 960, 3), `hr` (1440, 1920, 3), `depth` (720, 960) from the native LR depth file,
`seg` (1440, 1920) from the HR segmentation file.
