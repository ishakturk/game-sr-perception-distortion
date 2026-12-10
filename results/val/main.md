| Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Sobel error ↓ | ρ (→ 1) | ms (L4) ↓ | FPS ↑ |
|---|---|---|---|---|---|---|---|
| bicubic † | 30.25 ± 2.01 | 0.8894 ± 0.0327 | 0.1548 ± 0.0371 | 0.0623 ± 0.0164 | 0.078 ± 0.012 | 0.98 | 1017 |
| lanczos_usm † | 29.96 ± 2.04 | 0.8859 ± 0.0335 | 0.1502 ± 0.0350 | 0.0632 ± 0.0166 | 0.116 ± 0.016 | 3.69 | 271 |
| espcn_l1_rgb | 30.327 ± 0.005 | 0.88987 ± 0.00003 | 0.1360 ± 0.0004 | 0.06225 ± 0.00003 | 0.128 ± 0.002 | 8.54 | 117 |
| espcn_l1_rgbd | 30.330 ± 0.001 | 0.88983 ± 0.00004 | 0.1367 ± 0.0017 | 0.06227 ± 0.00003 | 0.130 ± 0.004 | 9.01 | 111 |
| espcn_vgg_rgb | 29.81 ± 0.03 | 0.8791 ± 0.0013 | 0.1111 ± 0.0008 | 0.06349 ± 0.00007 | 0.549 ± 0.032 | 8.54 | 117 |
| espcn_vgg_rgbd | 29.65 ± 0.16 | 0.8777 ± 0.0016 | 0.1118 ± 0.0009 | 0.0639 ± 0.0007 | 0.585 ± 0.049 | 9.01 | 111 |
| espcn_gan_rgb | 29.88 ± 0.09 | 0.8746 ± 0.0038 | 0.1188 ± 0.0074 | 0.0677 ± 0.0010 | 0.327 ± 0.087 | 8.54 | 117 |
| espcn_gan_rgbd | 29.71 ± 0.04 | 0.8727 ± 0.0004 | 0.1247 ± 0.0010 | 0.0682 ± 0.0002 | 0.495 ± 0.035 | 9.01 | 111 |

Town07 (validation), 240 frames, ×2 (960×720 → 1920×1440). Learned methods: mean ± std over seeds 0, 1, 2 of the per-seed mean over images. † Classical methods are deterministic (one seed): ± is the std over images. ρ is the high-frequency energy ratio (1 = as much detail energy as the ground truth). Time: FP32 median on one NVIDIA L4, batch size 1, from `results/timing.csv`.
