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
| Model selection (`train.select`) | best Town07 PSNR-Y for L1 runs, lowest Town07 LPIPS for perceptual and adversarial runs → `best.pt` |

Validation PSNR uses the usual SR protocol: luma Y = (65.481·R + 128.553·G + 24.966·B + 16)/255
(BT.601), 2-pixel border crop, prediction quantised to 8 bits like the evaluated PNGs
(`gamesr.train.psnr_y`). Validation LPIPS uses AlexNet features (`lpips` package) on the same 8-bit
prediction, inputs mapped to [-1, 1]. Both only select checkpoints and λ; the reported numbers
come from `gamesr.metrics` (#4) through `gamesr.evaluate` (#10).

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

## Perceptual loss (#8)

L = L1 + λ·L_VGG with L_VGG the mean absolute difference of VGG19 `conv5_4` features (before
the ReLU, as in ESRGAN) of prediction and ground truth, ImageNet weights, frozen, ImageNet
normalisation (`gamesr.losses.VGGLoss`; features in bfloat16 on the GPU, distance in float32). `conv5_4` is the deepest convolution: it compares
textures and structure rather than pixels, which is what the perceptual loss should add on top
of L1. The models train from scratch with the same schedule as the L1 runs; only the loss and
the checkpoint selection (lowest Town07 LPIPS) change. The validation loss stays L1 for every
run: VGG features of all 240 full Town07 frames would cost more than the training between two
validations.

| Config | Runs |
|---|---|
| `configs/sweep/espcn_vgg_rgb_lam{0.01,0.1,1}.yaml` | λ sweep: RGB, seed 0, Town07 only |
| `configs/espcn_vgg_rgb.yaml`, `espcn_vgg_rgbd.yaml` | chosen λ, seeds 0, 1, 2 |

**Selection rule for λ, fixed before the sweep was run:** on Town07, among
λ ∈ {0.01, 0.1, 1}, take the λ with the lowest LPIPS whose PSNR-Y is at most 1 dB below
`espcn_l1_rgb` seed 0 (λ = 0); if no λ qualifies, take the smallest λ. Plain "lowest LPIPS"
would favour the largest λ by construction; the 1 dB budget keeps the chosen model a usable
point on the perception-distortion curve, and every sweep point is reported in #12 anyway.

The sweep summary (`gamesr.train.score_checkpoint`, notebook cell) scores the best checkpoint
of every sweep run and of `espcn_l1_rgb` (λ = 0) on Town07 and writes
`results/sweep/vgg_lambda.csv`; all sweep checkpoints are committed, as they form the
perception-distortion curve of the ablation (#12).

### Sweep result

Town07, RGB, seed 0, best checkpoint of each run (`results/sweep/vgg_lambda.csv`):

| λ | Checkpoint (iteration) | PSNR-Y, dB | LPIPS |
|---|---|---|---|
| 0 (`espcn_l1_rgb`) | 30,000 | 30.322 | 0.1348 |
| 0.01 | 13,000 | 30.065 | 0.1107 |
| **0.1** | 11,000 | 29.834 | **0.1103** |
| 1 | 13,000 | 29.476 | 0.1147 |

All three λ are within 1 dB of L1, and λ = 0.1 has the lowest LPIPS, so the rule selects
**λ = 0.1** for `espcn_vgg_rgb` / `espcn_vgg_rgbd`. Two observations for the report and #12:

- The margin over λ = 0.01 is 0.0004 LPIPS, a practical tie; most of the perceptual gain
  (0.135 → 0.111) already comes with λ = 0.01 at a cost of 0.26 dB.
- Within a run, the checkpoint also moves along the perception-distortion curve: while the
  cosine schedule lowers the learning rate, PSNR-Y rises and LPIPS rises with it (λ = 0.1:
  about 29.7 dB / 0.111 around 10k iterations, 30.0 dB / 0.113 at 30k). Selecting by LPIPS
  therefore picks mid-training checkpoints. With the last checkpoints λ = 0.01 would beat
  λ = 0.1 on both metrics (30.16 dB / 0.1127 vs 30.03 dB / 0.1131); the rule was fixed
  with LPIPS-selected checkpoints and is kept as fixed.

The perceptual runs take 195 ms per iteration on an L4 with three runs sharing the GPU (13×
the L1 runs), about 1 h 50 min per run including validation.

### Runs with λ = 0.1

Town07, seeds 0, 1, 2, mean ± std (`results/train/espcn_vgg_*/seed*/history.json`). The
committed checkpoint is the LPIPS-selected one; the last checkpoint (30k) is listed for
comparison:

| Method | Selected iterations | PSNR-Y, dB | LPIPS | Last: PSNR-Y, dB | Last: LPIPS |
|---|---|---|---|---|---|
| `espcn_vgg_rgb` | 11k, 12k, 13k | 29.812 ± 0.029 | 0.1104 ± 0.0008 | 30.032 ± 0.004 | 0.1129 ± 0.0002 |
| `espcn_vgg_rgbd` | 15k, 11k, 8k | 29.651 ± 0.164 | 0.1111 ± 0.0008 | 30.029 ± 0.010 | 0.1128 ± 0.0001 |

- Seed 0 of `espcn_vgg_rgb` reproduces the sweep run with λ = 0.1 exactly (same checkpoint,
  same PSNR-Y and LPIPS), so a run is fully determined by its config and seed.
- While the learning rate is high (up to ~15k iterations) the validation PSNR-Y of the
  perceptual runs jumps by up to 2.5 dB between two evaluations, and the LPIPS minimum is
  shallow: the selected checkpoint is typically only 0.001 – 0.003 LPIPS better than its
  neighbours. Which mid-training checkpoint wins is therefore close to chance, and its
  PSNR-Y varies across seeds, most visibly for RGB-D (29.53 – 29.84 dB). At the last
  checkpoint all six runs agree to 0.02 dB and 0.0003 LPIPS.
- As with L1, the depth channel does not change the validation numbers.

## Adversarial fine-tuning (#9)

The third loss starts from the L1 model and fine-tunes it against a discriminator
(`configs/espcn_gan_rgb.yaml`, `espcn_gan_rgbd.yaml`):

    L_D = −E[log σ(D(y))] − E[log(1 − σ(D(ŷ)))]
    L_G = L1(ŷ, y) + λ_adv · L_adv,   L_adv = −E[log σ(D(ŷ))]

with ŷ = G(x), D the logits of the discriminator and σ the sigmoid: the non-saturating GAN of
Goodfellow et al. (2014), averaged over all patch logits (`gamesr.losses`).

| Setting | Value |
|---|---|
| Generator start | `checkpoints/espcn_l1_<input>/seed<k>.pt` of the **same seed** (`train.init`) |
| Discriminator | PatchGAN (`gamesr.models.PatchDiscriminator`): three 4×4 stride-2 convolutions (64, 128, 256 channels, LeakyReLU 0.2) and a 3×3 convolution to one logit per 38×38 HR patch; spectral normalisation, 0.66 M parameters; sees only the HR image, so RGB and RGB-D share it |
| Updates | per iteration one generator step, then one discriminator step on the same batch |
| Optimisers | Adam (0.5, 0.999); generator 1e-4 with cosine decay to 1e-6 (10× below L1 training), discriminator 4e-4 constant (two time-scale update rule, Heusel et al. 2017) |
| Length | 5,000 iterations, same patches and batch as the L1 runs |
| Validation | Town07 every 500 iterations and at iteration 0 (the L1 model): L1, PSNR-Y, LPIPS and the high-frequency energy ratio ρ (`gamesr.metrics.hf_energy_ratio`) |
| Model selection | lowest Town07 LPIPS after iteration 0 → `best.pt` |

A PatchGAN judges local texture, which is where a ×2 upscaler differs from the ground truth;
spectral normalisation keeps the discriminator Lipschitz without batch statistics. A
spectrally normalised discriminator learns slowly, hence its 4× learning rate; β₁ = 0.5
(Radford et al. 2016) damps the oscillation of the two-player game (see the first sweep
below). ρ shows what the adversarial term adds: ρ < 1 is
missing detail, ρ > 1 more high-frequency energy than the ground truth (hallucinated detail or
noise). The training log also records D(y) and D(G(x)) (mean sigmoid outputs) every 100
iterations: both near 0.5 means neither network wins; D(G(x)) → 0 means the discriminator has
taken over.

**λ_adv** is chosen like λ of the perceptual loss, with the same rule fixed before the sweep:
on Town07 (RGB, seed 0) among λ_adv ∈ {0.001, 0.01, 0.1}
(`configs/sweep/espcn_gan_rgb_adv*.yaml`), the lowest LPIPS whose PSNR-Y is at most 1 dB below
`espcn_l1_rgb` seed 0; if none qualifies, the smallest λ_adv. The notebook's sweep summary
(`SWEEP = "gan_sweep"`) writes `results/sweep/gan_lambda.csv`.

### First sweep: discriminator collapse

The first sweep (commit `d9e4e8a`, `results/sweep/gan_lambda.csv` there) used Adam (0.9, 0.999)
and learning rate 1e-4 for both networks. Town07, seed 0, RGB; L1 model: 30.32 dB, LPIPS 0.1348,
ρ 0.129.

| λ_adv | it 1,500 | it 2,000 | it 2,500 | it 5,000 |
|---|---|---|---|---|
| 0.001 | 30.30 / 0.1367 / 0.125 | 30.33 / 0.1391 / 0.116 | 30.32 / 0.1385 / 0.117 | 30.33 / 0.1387 / 0.116 |
| 0.01 | 30.29 / 0.1516 / 0.094 | 30.32 / 0.1550 / 0.080 | 30.30 / 0.1502 / 0.085 | 30.32 / 0.1518 / 0.076 |
| 0.1 | 29.83 / 0.1216 / 0.389 | 29.77 / **0.1153** / 0.333 | 30.08 / 0.1206 / 0.222 | 30.23 / 0.1371 / 0.131 |

(PSNR-Y dB / LPIPS / ρ.) The rule chose λ_adv = 0.1 at iteration 2,000, but the run was not a
usable result:

- **The discriminator barely learned.** At λ_adv = 0.1, D(y) stayed at 0.501–0.507 and
  D(G(x)) at 0.495–0.500 for 2,200 iterations; its loss stayed at 1.37–1.39, against ln 4 = 1.386
  for a discriminator at chance. The generator nevertheless drifted: training L1 rose from 0.0137
  to 0.0149, ρ rose to 0.39 and LPIPS fell to 0.115.
- **It then collapsed.** At iterations 2,300–2,400 the generator's training L1 jumped to
  0.037–0.039. From iteration 2,500 to 4,500 the discriminator output exactly 0.500 for every input
  (loss ln 4). A constant discriminator gives no adversarial gradient, so L1 pulled the generator
  back to the L1 model: at iteration 5,000, 30.23 dB, LPIPS 0.1371 and ρ 0.131.
- **Small λ_adv made the output smoother, not sharper.** With λ_adv ≤ 0.01 the discriminator
  separated real from generated patches only slowly, reaching D(y) ≈ 0.55 and D(G(x)) ≈ 0.45 at
  iteration 5,000. The generator answered by removing high frequencies (ρ 0.129 → 0.076 at
  0.01), and LPIPS got worse than the L1 model at every validation.

The configs now train the discriminator 4× faster than the generator and use β₁ = 0.5 for both
networks. The sweep was repeated with the same λ_adv grid and the same rule; the runs are
cheap, at 0.08 s per iteration with three runs in parallel on the L4, about 13 minutes per run
including 11 validations.

### Sweep result

Town07, RGB, seed 0, discriminator lr 4e-4 and β₁ = 0.5 (`results/sweep/gan_lambda.csv`):

| λ_adv | Checkpoint (iteration) | PSNR-Y, dB | LPIPS | ρ | Last checkpoint (5,000) |
|---|---|---|---|---|---|
| 0 (`espcn_l1_rgb`) | 30,000 | 30.322 | 0.1348 | 0.129 | |
| 0.001 | 500 | 30.303 | 0.1355 | 0.128 | 30.33 / 0.1387 / 0.117 |
| 0.01 | 500 | 30.312 | 0.1355 | 0.128 | 30.34 / 0.1599 / 0.064 |
| **0.1** | 2,500 | 29.984 | **0.1272** | 0.239 | 29.99 / 0.1298 / 0.288 |

All three λ_adv are within 1 dB of L1 and λ_adv = 0.1 has the lowest LPIPS, so the rule
selects **λ_adv = 0.1** for `espcn_gan_rgb` / `espcn_gan_rgbd`. Observations for the report
and #12:

- **No collapse.** At λ_adv = 0.1 the discriminator stays engaged to the end (D(y) 0.50–0.52,
  D(G(x)) 0.49–0.50, loss 1.34–1.39), and the generator stays in the adversarial regime:
  ρ rises from 0.13 to 0.24–0.32 from iteration 2,000 on. The last checkpoint is close to the
  selected one, so `best.pt` is no longer a transient. The curves remain noisy (PSNR-Y
  29.84–30.08 dB and LPIPS 0.127–0.139 between iterations 2,500 and 5,000), so the
  seed-to-seed spread is expected to exceed that of the perceptual loss.
- **The gain is smaller than with the perceptual loss**: −0.008 LPIPS for −0.34 dB, against
  −0.025 LPIPS for −0.49 dB with L1 + 0.1·VGG. The first sweep's 0.1153 was a transient
  before the collapse, not a reachable operating point.
- **Weak adversarial terms smooth the output.** With λ_adv ≤ 0.01 the discriminator starts to
  separate only after 1,500–2,500 iterations (D(y) 0.54, D(G(x)) 0.46 at 5,000), and the
  generator answers by removing high frequencies instead of adding them: at λ_adv = 0.01 ρ
  falls to 0.064 and LPIPS rises to 0.160 while PSNR-Y rises slightly. The same happened in
  the first sweep, so it does not depend on the optimiser settings.
- The discriminator does not learn faster than in the first sweep (its loss stays at ln 4 for
  the first 1,000 iterations in all three runs), so which of the two changes, the 4× learning
  rate or β₁ = 0.5, prevents the collapse is not isolated.

### Runs with λ_adv = 0.1

Town07, seeds 0, 1, 2, mean ± std (`results/train/espcn_gan_*/seed*/history.json`). The
committed checkpoint is the LPIPS-selected one; the last checkpoint (5,000) is listed for
comparison. The L1 starting points are at 30.32 – 30.33 dB and LPIPS 0.135 – 0.138.

| Method | Selected iterations | PSNR-Y, dB | LPIPS | ρ | Last: PSNR-Y, dB | Last: LPIPS | Last: ρ |
|---|---|---|---|---|---|---|---|
| `espcn_gan_rgb` | 2.5k, 3k, 2k | 29.875 ± 0.094 | 0.1187 ± 0.0073 | 0.327 ± 0.087 | 29.867 ± 0.106 | 0.1240 ± 0.0052 | 0.389 ± 0.088 |
| `espcn_gan_rgbd` | 2.5k, 3.5k, 3k | 29.709 ± 0.042 | 0.1241 ± 0.0010 | 0.495 ± 0.035 | 29.764 ± 0.036 | 0.1288 ± 0.0033 | 0.488 ± 0.023 |

- Seed 0 of `espcn_gan_rgb` reproduces the sweep run with λ_adv = 0.1 exactly (iteration
  2,500, 29.984 dB, LPIPS 0.1272, ρ 0.239), as the perceptual runs did.
- **No collapse in any run.** D(y) never falls below 0.499 and ends at 0.515 – 0.524, D(G(x))
  at 0.479 – 0.486. The generator's training L1 peaks at 0.0158, against 0.039 in the
  collapsing run of the first sweep. The training loss rises slowly (0.083 → 0.088) as the
  discriminator gets better. The selected and the last checkpoints differ by at most
  0.09 dB and 0.008 LPIPS.
- **Seed 0, on which λ_adv was chosen, is the mildest run.** It gains 0.008 LPIPS over its L1
  start and reaches ρ 0.24, whereas RGB seeds 1 and 2 gain 0.021 and reach ρ 0.33 – 0.41. This
  inflates the RGB standard deviation; it does not change the choice of λ_adv, which was
  already the largest value of the grid.
- **Against the perceptual loss** (LPIPS-selected checkpoints, Town07): at a similar PSNR-Y
  (RGB 29.88 vs 29.81 dB), L1 + 0.1·VGG reaches a lower LPIPS (0.110 vs 0.119), while the
  adversarial runs restore much more high-frequency energy (ρ 0.33 – 0.49, against 0.13 for
  L1). Whether that energy is detail or noise is a question for the test-set evaluation
  and the visual comparison (#10, #12).
- With depth, the selected checkpoints have a higher ρ (0.49 vs 0.33), 0.17 dB lower PSNR-Y
  and a higher LPIPS, and agree more closely across seeds. With three seeds and RGB seed 0 as an outlier,
  this is not yet a depth effect; the test set decides.
- Cost: 80 ms per iteration with three runs sharing the L4, about 13 minutes per run
  including validation (about an eighth of a perceptual run).

## Ablations (#12)

Three ablations of the depth input and the loss weight. Nothing is tuned on them, and their
final numbers come from Town05 through the evaluation (#10) after the experiment freeze.

**Depth normalisation.** `configs/ablation/espcn_l1_rgbd_lindepth.yaml` is `espcn_l1_rgbd`
with linear instead of log depth: d / d_max with the same global d_max = 1000 m
(`gamesr.data.normalize_depth`). Model, loss, iterations and checkpoint selection are
unchanged. The notebook's `STAGE = "depth_norm"` trains it for seeds 0, 1, 2 (about 13 minutes
per run). Linear depth squeezes the nearby scene, where the texture is, into the bottom of
[0, 1]: the first 10 m use 1 % of the range, against 35 % with log depth.

**Does the network use depth?** Each RGB-D checkpoint is run at test time with:

| Mode | Depth channel |
|---|---|
| `real` | the frame's own depth |
| `zero` | 0 everywhere (the normalised channel) |
| `shuffled` | the depth of a frame from another sequence (`gamesr.data.shuffled_depth_index`) |

In `shuffled`, the sequences are put in a random order (seed 0) and each takes its depth from
the next one, frame k from frame k. No frame keeps a depth map from its own sequence, whose
camera and scene are nearly the same. Every depth map is used once because all sequences of
Town07 and Town05 have 6 frames (with unequal lengths, frame k takes frame k modulo the other
sequence's length, so some maps would repeat). If depth matters,
`zero` and `shuffled` lose quality; if they do not, the RGB-D models ignore the fourth channel.

- On Town07, the notebook's depth-usage cell scores every RGB-D checkpoint in the three modes
  and writes `results/ablation/depth_usage_town07.csv`.
- On Town05, the evaluation (#10) scores the three modes with all metrics, each mode as a
  method of its own (`<method>+depth_<mode>`), in a results folder of its own so the main table
  keeps the six methods. It runs in the same session as the main Town05 evaluation, once, after
  the experiment freeze. The whole Town05 session, in this order (`worst` reads the main
  table's `results/test/per_image.csv`):

  ```bash
  # main table (#10)
  python -m gamesr.evaluate run --split test --freeze                    # results/test/
  python -m gamesr.evaluate summarize --split test
  python -m gamesr.figures --split test --lang en tr
  # depth ablation (#12)
  python -m gamesr.evaluate run --split test --freeze --out results/ablation \
      --checkpoints "checkpoints/espcn_*rgbd*/seed*.pt" --depth real zero shuffled
  python -m gamesr.ablation depth-table --split test   # results/ablation/depth_test.{csv,md}
  # failure analysis (#11)
  python -m gamesr.analysis regions --split test --freeze                # results/failure/test/
  python -m gamesr.analysis summarize --split test
  python -m gamesr.analysis worst --split test
  ```

  `depth-table` gives the `real` scores (mean ± std over seeds), the change of `zero` and
  `shuffled` against `real` (mean ± std over seeds of the per-seed differences) and linear
  against log normalisation. `gamesr.predict --depth zero shuffled` writes the same modes as
  PNGs (`outputs/<method>+depth_<mode>/<seed>/`) for visual comparisons.

**Town07 results** (`results/ablation/depth_usage_town07.csv`, the selected checkpoints, seeds
0-2, mean ± std; Δ is the mode minus `real`):

| Method | `real` PSNR-Y / LPIPS / ρ | `zero` Δ PSNR-Y / Δ LPIPS | `shuffled` Δ PSNR-Y / Δ LPIPS |
|---|---|---|---|
| `espcn_l1_rgbd` (log depth) | 30.330 ± 0.001 / 0.1359 ± 0.0017 / 0.130 | −0.030 / +0.0018 | −0.000 / +0.0055 |
| `espcn_l1_rgbd_lindepth` | 30.337 ± 0.006 / 0.1355 ± 0.0012 / 0.130 | +0.001 / +0.0019 | −0.009 / +0.0075 |
| `espcn_vgg_rgbd` | 29.651 ± 0.164 / 0.1111 ± 0.0008 / 0.585 | −0.099 / −0.0008 | +0.000 / +0.0118 |
| `espcn_gan_rgbd` | 29.709 ± 0.042 / 0.1241 ± 0.0010 / 0.495 | +0.233 / −0.0083 | −0.031 / +0.0382 |

The `real` rows reproduce the numbers of the training runs, so the check scores the same
checkpoints the same way.

- **Normalisation does not matter.** Linear depth ends where log depth does (+0.007 dB,
  −0.0004 LPIPS), within the seed spread. Its `zero` mode leaves PSNR-Y unchanged, because with
  linear depth almost the whole scene already sits near 0.
- **Depth hardly moves PSNR-Y.** A wrong depth map (`shuffled`) changes PSNR-Y by at most
  0.03 dB for every loss: depth does not steer the low-frequency content that PSNR measures.
- **The perceptual models rely on depth more.** `shuffled` raises LPIPS by 0.006 (L1), 0.012
  (VGG) and 0.038 (GAN), in every seed: the stronger the perceptual term, the more the network
  uses depth to decide where to put texture, and wrong depth puts it in the wrong place (ρ stays
  the same).
- **The GAN RGB-D model is better without depth.** `zero` makes it better on both axes in all
  three seeds (+0.23 dB, −0.008 LPIPS) and halves ρ (0.495 → 0.268). With depth it adds texture
  that LPIPS does not reward; this is the excess ρ of the RGB-D GAN runs over the RGB ones
  (0.495 against 0.327). A zero channel is a test-time manipulation, not a method of the study,
  so it stays an ablation finding and is not selected.
- `espcn_vgg_rgbd` in `zero` changes PSNR-Y by −0.09, +0.18 and −0.39 dB in seeds 0-2: the
  sign depends on the seed, while its LPIPS is slightly lower in every seed (−0.0005 to
  −0.0012).

**Town05 results** (after the experiment freeze of 11 Dec, commit `91ea0f1`;
`results/ablation/depth_test.md`, all five metrics; evaluated once, nothing selected on them):

| Method | `real` PSNR-Y / LPIPS / ρ | `zero` Δ PSNR-Y / Δ LPIPS | `shuffled` Δ PSNR-Y / Δ LPIPS |
|---|---|---|---|
| `espcn_l1_rgbd` (log depth) | 32.583 ± 0.005 / 0.1199 ± 0.0007 / 0.142 | −0.045 / +0.0018 | −0.006 / +0.0031 |
| `espcn_l1_rgbd_lindepth` | 32.579 ± 0.002 / 0.1202 ± 0.0010 / 0.143 | −0.000 / +0.0020 | −0.015 / +0.0046 |
| `espcn_vgg_rgbd` | 31.807 ± 0.234 / 0.0981 ± 0.0007 / 0.592 | −0.208 / −0.0004 | +0.003 / +0.0064 |
| `espcn_gan_rgbd` | 31.892 ± 0.041 / 0.1096 ± 0.0012 / 0.519 | +0.281 / −0.0052 | −0.053 / +0.0314 |

Every Town07 finding holds on Town05:

- Linear and log depth are the same (−0.003 dB, +0.0003 LPIPS).
- `shuffled` moves PSNR-Y by at most 0.08 dB in any seed and raises LPIPS by 0.003 (L1),
  0.006 (VGG) and 0.031 (GAN), in every seed.
- `espcn_gan_rgbd` with `zero` is better on both axes in all three seeds (+0.21 to +0.38 dB,
  −0.0045 to −0.0058 LPIPS) and its ρ halves (0.519 → 0.261). It then also edges out the
  RGB GAN (32.17 dB / 0.1045 LPIPS against 32.11 / 0.1059). This is a test-time ablation,
  reported as a finding, not a method of the study. The failure analysis (#11,
  `results/failure/test/regions.md`) locates the excess texture: ρ in the sky is 2.83 for the
  RGB-D GAN against 0.53 for the RGB GAN. The discriminator sees only RGB, so it is the
  generator that uses the constant sky depth as a cue to add texture.
- `espcn_vgg_rgbd` with `zero` again changes PSNR-Y with a seed-dependent sign (−0.17, +0.30,
  −0.76 dB) at nearly unchanged LPIPS.

**λ curve.** `python -m gamesr.ablation lambda-curve --lang en tr` draws both λ sweeps (Town07,
RGB, seed 0) in the perception-distortion plane from the committed sweep CSVs:
`results/ablation/lambda_curve.png` (English) and `lambda_curve_tr.png` (Turkish, decimal
comma), in the loss colours of the main figures (`gamesr.figures`: L1 blue, VGG orange, GAN
green).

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
