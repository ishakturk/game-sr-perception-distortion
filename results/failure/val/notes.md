# Failure analysis notes · Town07 (validation)

Source: `regions.md`, `regions.csv`, `depth_bins_*.png`, `worst_*_{lpips,logrho}_*.jpg` in this folder
(`python -m gamesr.analysis regions|summarize|worst --split val`, Colab T4). Town07 is for model
selection only; the numbers for the report come from the same commands on Town05 after the freeze.
Material for report Section 5 (#14).

## 1. Thin structures lose about 6.7 dB, and no method recovers them

| | non-sky | thin (0.4 % of pixels) |
|---|---|---|
| Bicubic PSNR-Y | 28.58 | 21.92 |
| ESPCN L1 (RGB) | 28.66 | 21.98 |
| L1 + VGG / L1 → GAN (RGB) | 28.17 / 28.22 | 21.58 / 21.59 |
| Sobel error, Bicubic / L1 / GAN-RGBD | 0.089 / 0.089 / 0.094 | 0.279 / 0.278 / 0.305 |

Poles, sign posts and light masts narrower than 7 HR px are 3.5 LR px or less: at ×2 they are one or
two LR pixels wide, often broken into dashes by the LR render's aliasing. The L1 network gains only
0.06 dB over Bicubic there (0.08 dB on all non-sky pixels), so it does not reconstruct thin geometry
that the LR frame does not contain. The perceptual models are 0.3–0.4 dB worse on thin structures,
and L1 → GAN with depth input has the largest edge error (0.305): adversarial training adds texture
next to the edges instead of sharpening them. **Cause: information missing in the LR render
(sub-pixel geometry + aliasing), not a training problem.**

## 2. The learned model helps more with distance, the perceptual models less

PSNR-Y gain of ESPCN L1 (RGB) over Bicubic per depth bin (sky excluded):

| 0–5 m | 5–10 | 10–20 | 20–40 | 40–80 | 80–160 | 160+ |
|---|---|---|---|---|---|---|
| −0.05 | 0.00 | +0.05 | +0.09 | +0.12 | +0.14 | +0.07 |

Near the camera the HR content is magnified texture (asphalt grain, grass), which no ×2 model can
infer; far away the frame is dominated by small, aliased geometry (fences, poles, tree edges) whose
structure the network has learned to restore. At the same time ρ of L1 + VGG falls from 0.70
(0–5 m) to 0.42 (160+ m), and ρ of Bicubic / L1 also falls with distance: **distant regions are the
blurriest for every method**, and the perceptual loss adds detail mostly where it is large and
near.

## 3. Worst frames by LPIPS: dense grass close to the camera (all three methods)

All 15 worst frames by LPIPS (L1, VGG, GAN) are the same sequence, `dynamic_town07_17`, frames
10–50: a road through a meadow, crop on the grass at 3–5 m. In the LR input the blades are already
blocky and aliased; Bicubic and L1 return smooth, painted-looking clumps, VGG and GAN add a blade-like
texture that is closer in LPIPS but does not match the ground-truth blades (local log₂ ρ still
−2 … −3: even the perceptual models produce far less high-frequency energy than the real grass).
**Cause: stochastic high-frequency texture beyond the LR Nyquist frequency; the perceptual
models hallucinate a plausible texture, but not enough of it.**

## 4. Worst frames by |log ρ|: road surface in the foreground (blur, not hallucination)

The largest |log ρ| frames are all ρ ≪ 1, never ρ ≫ 1 (frame ρ 0.08–0.10 for L1, 0.37–0.44 for
VGG, 0.20–0.24 for GAN; no RGB frame of any method exceeds ρ = 0.96). For L1 and VGG they are
`static_town07_13/10_00000050` and `dynamic_town07_01`, `_06`, `_08`, `_11`; GAN shares the two static
frames and otherwise picks the grass of `dynamic_town07_17` (section 3). The crop is the asphalt right
in front of the camera, whose
fine grain exists in the HR render but is averaged away in the LR one (bright, low-contrast
texture). All methods, including VGG with the highest global ρ, output an almost flat surface
(local log₂ ρ ≈ −3 over the whole crop). **Cause: the texture is below the LR sampling rate, so it
is absent from the input; it is the clearest case of "the information is not there".**

## 5. Depth input + GAN hallucinates texture in the sky

ρ in the sky: L1 0.15 (RGB) / 0.22 (RGB-D), VGG 0.60 / 0.71, GAN 0.48 (RGB) / **2.73 ± 0.55
(RGB-D)**. Only the GAN with depth input puts almost three times the ground truth's high-frequency
energy into the sky; its sky PSNR is 3.1 dB below L1 (38.33 vs 41.41 dB), and its whole-frame ρ
(0.44) is inflated by the sky alone (non-sky 0.35). The sky is the one region where the depth
channel is constant (far plane = 1.0 after the log normalisation) and the discriminator seems to
have learned to use that flat input as a cue to add texture. **This is a GAN-specific artefact of
the depth channel**, consistent with RGB-D not helping anywhere else (main table). Worth a visual
check in #12 (depth ablation); the worst-frame crops exclude the sky by design, so they do not show
it.

## Summary for the report

- Missing information in the LR render (thin structures, foreground texture) is the dominant
  failure for every method; no loss function recovers it.
- ESPCN-L1 improves most where the LR render is most aliased (distant structures), by up to
  0.14 dB, and does nothing for magnified near textures.
- Perceptual losses trade PSNR for texture mainly in the near field; they still produce far too
  little high-frequency energy in grass and road (local ρ ≈ 0.1–0.25).
- The depth channel gives no gain and, with the GAN, creates sky artefacts.
