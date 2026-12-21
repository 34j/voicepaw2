# voicepaw2 Quality-Gate + Nonlinear Anime F0 Validation (`qgate_v1`)
- Model: Clean Textbook 32-step Direct-v U-ViT CFM (`77.5M`, 100-bin per-channel mel norm, `t: 0.0 -> 1.0` exact, `kotoba-whisper-v2.0` + `TorchFCPE` + `BigVGAN-v2 24k`)

| Tier | System | flat 1-4k ↓ | flat 4-10k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | DNSMOS (Bak) | F0r |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tier0_same_fem` | `bigvgan_gt` | **0.019** | 0.070 | 0.601 | -0.163 | 0.786 | 0.949 | 14.0% | 2.88 (3.88) | 1.00 |
| `tier0_same_fem` | `modeA_linear_f0_singing` | **0.025** | 0.096 | 0.580 | -0.055 | 0.783 | 0.839 | 12.6% | 2.88 (3.95) | 1.00 |
| `tier0_same_fem` | `modeB_f0_free_talking` | **0.030** | 0.092 | 0.561 | -0.033 | 0.784 | 0.816 | 18.2% | 2.95 (4.01) | 0.96 |
| `tier0_same_fem` | `modeC_neural_anime_f0` | **0.025** | 0.096 | 0.580 | -0.055 | 0.783 | 0.839 | 12.6% | 2.88 (3.95) | 1.00 |
| `tier0_same_fem` | `orig_gt` | **0.019** | 0.065 | 0.601 | -0.211 | 0.789 | 1.000 | 14.0% | 2.82 (3.82) | 1.00 |
| `tier1_normal_male` | `modeA_linear_f0_singing` | **0.041** | 0.150 | 0.514 | 0.398 | 0.611 | 0.212 | 131.1% | 2.94 (3.77) | 0.99 |
| `tier1_normal_male` | `modeB_f0_free_talking` | **0.079** | 0.199 | 0.486 | 0.279 | 0.557 | 0.278 | 130.4% | 3.08 (3.92) | 0.90 |
| `tier1_normal_male` | `modeC_neural_anime_f0` | **0.045** | 0.153 | 0.508 | 0.404 | 0.611 | 0.207 | 131.9% | 2.97 (3.85) | 0.95 |
| `tier1_normal_male` | `modeC_neural_f0_prelift` | **0.043** | 0.148 | 0.515 | 0.432 | 0.615 | 0.183 | 132.5% | 2.87 (3.72) | 0.95 |
| `tier2_extreme_male` | `modeA_linear_f0_singing` | **0.083** | 0.145 | 0.439 | 0.471 | 0.619 | 0.148 | 7.3% | 3.00 (3.82) | 0.97 |
| `tier2_extreme_male` | `modeB_f0_free_talking` | **0.166** | 0.322 | 0.349 | -0.138 | 0.235 | 0.372 | 5.7% | 3.18 (4.09) | 0.84 |
| `tier2_extreme_male` | `modeC_neural_anime_f0` | **0.084** | 0.143 | 0.435 | 0.482 | 0.642 | 0.160 | 7.3% | 2.88 (3.63) | 0.94 |
| `tier2_extreme_male` | `modeC_neural_f0_prelift` | **0.094** | 0.152 | 0.433 | 0.502 | 0.649 | 0.147 | 9.2% | 2.94 (3.76) | 0.94 |
