### Does the network use depth? Town05 (test)

| Method | Depth | PSNR (dB) | SSIM | LPIPS | Sobel error | ρ |
|---|---|---|---|---|---|---|
| espcn_l1_rgbd | `real` | 32.583 ± 0.005 | 0.9242 ± 0.0000 | 0.1199 ± 0.0007 | 0.04680 ± 0.00006 | 0.142 ± 0.004 |
| espcn_l1_rgbd | `zero` | Δ -0.045 ± 0.010 | Δ +0.0001 ± 0.0000 | Δ +0.0018 ± 0.0001 | Δ -0.00002 ± 0.00002 | Δ -0.008 ± 0.000 |
| espcn_l1_rgbd | `shuffled` | Δ -0.006 ± 0.004 | Δ -0.0002 ± 0.0000 | Δ +0.0031 ± 0.0003 | Δ +0.00014 ± 0.00001 | Δ -0.006 ± 0.000 |
| espcn_l1_rgbd_lindepth | `real` | 32.579 ± 0.002 | 0.9242 ± 0.0001 | 0.1202 ± 0.0010 | 0.04683 ± 0.00011 | 0.143 ± 0.004 |
| espcn_l1_rgbd_lindepth | `zero` | Δ -0.000 ± 0.005 | Δ +0.0001 ± 0.0000 | Δ +0.0020 ± 0.0001 | Δ +0.00002 ± 0.00001 | Δ -0.008 ± 0.001 |
| espcn_l1_rgbd_lindepth | `shuffled` | Δ -0.015 ± 0.013 | Δ -0.0003 ± 0.0000 | Δ +0.0046 ± 0.0004 | Δ +0.00019 ± 0.00002 | Δ -0.006 ± 0.001 |
| espcn_vgg_rgbd | `real` | 31.807 ± 0.234 | 0.9148 ± 0.0010 | 0.0981 ± 0.0007 | 0.04766 ± 0.00044 | 0.592 ± 0.046 |
| espcn_vgg_rgbd | `zero` | Δ -0.208 ± 0.531 | Δ +0.0000 ± 0.0004 | Δ -0.0004 ± 0.0005 | Δ -0.00002 ± 0.00004 | Δ -0.005 ± 0.002 |
| espcn_vgg_rgbd | `shuffled` | Δ +0.003 ± 0.014 | Δ -0.0008 ± 0.0001 | Δ +0.0064 ± 0.0003 | Δ +0.00036 ± 0.00005 | Δ +0.000 ± 0.003 |
| espcn_gan_rgbd | `real` | 31.892 ± 0.041 | 0.9103 ± 0.0002 | 0.1096 ± 0.0012 | 0.05205 ± 0.00016 | 0.519 ± 0.040 |
| espcn_gan_rgbd | `zero` | Δ +0.281 ± 0.084 | Δ +0.0044 ± 0.0009 | Δ -0.0052 ± 0.0007 | Δ -0.00221 ± 0.00050 | Δ -0.258 ± 0.065 |
| espcn_gan_rgbd | `shuffled` | Δ -0.053 ± 0.031 | Δ -0.0072 ± 0.0006 | Δ +0.0314 ± 0.0020 | Δ +0.00311 ± 0.00041 | Δ +0.022 ± 0.020 |

`real`: mean ± std over seeds. `zero` (depth channel 0) and `shuffled` (the depth of a frame from another sequence): Δ = mode − `real` of the same seed, mean ± std over seeds.

### Depth normalisation (L1, RGB-D), Town05 (test)

| Depth input | PSNR (dB) | SSIM | LPIPS | Sobel error | ρ |
|---|---|---|---|---|---|
| log(1 + d) / log(1001) | 32.583 ± 0.005 | 0.9242 ± 0.0000 | 0.1199 ± 0.0007 | 0.04680 ± 0.00006 | 0.142 ± 0.004 |
| d / 1000 | 32.579 ± 0.002 | 0.9242 ± 0.0001 | 0.1202 ± 0.0010 | 0.04683 ± 0.00011 | 0.143 ± 0.004 |
| Δ linear − log | -0.003 | +0.0000 | +0.0003 | +0.00003 | +0.001 |

Mean ± std over seeds; the seeds of the two runs are separate trainings, so Δ is the difference of the means.
