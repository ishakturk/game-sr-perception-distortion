| Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Sobel error ↓ | ρ (→ 1) | ms (L4) ↓ | FPS ↑ |
|---|---|---|---|---|---|---|---|
| bicubic † | 32.52 ± 1.40 | 0.9236 ± 0.0222 | 0.1353 ± 0.0358 | 0.0471 ± 0.0090 | 0.078 ± 0.009 | 0.98 | 1017 |
| lanczos_usm † | 32.29 ± 1.40 | 0.9213 ± 0.0234 | 0.1300 ± 0.0340 | 0.0473 ± 0.0088 | 0.114 ± 0.013 | 3.69 | 271 |
| espcn_l1_rgb | 32.582 ± 0.001 | 0.92424 ± 0.00004 | 0.1196 ± 0.0004 | 0.04682 ± 0.00006 | 0.140 ± 0.002 | 8.54 | 117 |
| espcn_l1_rgbd | 32.583 ± 0.005 | 0.92422 ± 0.00004 | 0.1199 ± 0.0007 | 0.04680 ± 0.00006 | 0.142 ± 0.004 | 9.01 | 111 |
| espcn_vgg_rgb | 31.99 ± 0.11 | 0.9161 ± 0.0011 | 0.0974 ± 0.0011 | 0.04735 ± 0.00002 | 0.546 ± 0.033 | 8.54 | 117 |
| espcn_vgg_rgbd | 31.81 ± 0.23 | 0.9148 ± 0.0010 | 0.0981 ± 0.0007 | 0.0477 ± 0.0004 | 0.592 ± 0.046 | 9.01 | 111 |
| espcn_gan_rgb | 32.11 ± 0.07 | 0.9118 ± 0.0020 | 0.1059 ± 0.0059 | 0.0515 ± 0.0005 | 0.319 ± 0.059 | 8.54 | 117 |
| espcn_gan_rgbd | 31.89 ± 0.04 | 0.9103 ± 0.0002 | 0.1096 ± 0.0012 | 0.0521 ± 0.0002 | 0.519 ± 0.040 | 9.01 | 111 |

Town05 (test), 240 frames, ×2 (960×720 → 1920×1440). Learned methods: mean ± std over seeds 0, 1, 2 of the per-seed mean over images. † Classical methods are deterministic (one seed): ± is the std over images. ρ is the high-frequency energy ratio (1 = as much detail energy as the ground truth). Time: FP32 median on one NVIDIA L4, batch size 1, from `results/timing.csv`.
