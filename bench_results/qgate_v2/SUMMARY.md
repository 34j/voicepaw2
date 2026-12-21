# voicepaw2 qgate_v2: Strong Anime Prosody + Clean-Generator 5-Encoder Shootout (CSS10 Tokyo Narration)
- Prosody Verification (`f0_corr` vs source male): `freedom=0.0`: **0.997** | `freedom=0.5`: **0.866** | `freedom=1.0`: **0.510**

## Tab 1: Anime Prosody Strength (0.0 Linear vs 0.5 Balanced vs 1.0 Full Native Anime)
| Tier | System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) | RTF ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tier0_same_fem` | `bigvgan_gt` | **0.025** | 0.578 | -0.152 | 0.785 | 0.938 | 5.6% | 302 (1.00) | 0.000 |
| `tier0_same_fem` | `orig_gt` | **0.026** | 0.575 | -0.239 | 0.761 | 1.000 | 5.6% | 302 (1.00) | 0.000 |
| `tier0_same_fem` | `prosody_00_linear_singing` | **0.029** | 0.572 | -0.001 | 0.766 | 0.767 | 8.3% | 303 (1.00) | 0.512 |
| `tier0_same_fem` | `prosody_05_anime_balanced` | **0.032** | 0.540 | -0.040 | 0.711 | 0.751 | 11.1% | 321 (0.89) | 0.347 |
| `tier0_same_fem` | `prosody_10_anime_full` | **0.021** | 0.582 | 0.033 | 0.772 | 0.739 | 13.9% | 362 (0.77) | 0.348 |
| `tier1_normal_male` | `prosody_00_linear_singing` | **0.042** | 0.502 | 0.500 | 0.667 | 0.166 | 18.6% | 384 (0.99) | 0.306 |
| `tier1_normal_male` | `prosody_05_anime_balanced` | **0.046** | 0.485 | 0.518 | 0.672 | 0.154 | 27.1% | 395 (0.85) | 0.300 |
| `tier1_normal_male` | `prosody_10_anime_full` | **0.058** | 0.499 | 0.525 | 0.672 | 0.148 | 21.7% | 331 (0.39) | 0.294 |
| `tier1_normal_male` | `prosody_10_anime_full_prelift` | **0.059** | 0.499 | 0.520 | 0.688 | 0.168 | 22.1% | 331 (0.39) | 0.304 |
| `tier2_extreme_male` | `prosody_00_linear_singing` | **0.074** | 0.464 | 0.571 | 0.678 | 0.107 | 9.3% | 314 (0.99) | 0.269 |
| `tier2_extreme_male` | `prosody_05_anime_balanced` | **0.073** | 0.468 | 0.511 | 0.672 | 0.161 | 9.8% | 283 (0.87) | 0.265 |
| `tier2_extreme_male` | `prosody_10_anime_full` | **0.067** | 0.475 | 0.561 | 0.692 | 0.131 | 12.2% | 293 (0.68) | 0.264 |
| `tier2_extreme_male` | `prosody_10_anime_full_prelift` | **0.071** | 0.475 | 0.564 | 0.688 | 0.124 | 14.5% | 294 (0.68) | 0.265 |

## Tab 2: Clean-Generator 5-Encoder Shootout (32-step, Strong Anime F0)
| Tier | System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) | RTF ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tier0_same_fem` | `enc_beatrice_v4_ctc_logits_32step` | **0.046** | 0.557 | 0.031 | 0.763 | 0.732 | 23.8% | 302 (1.00) | 0.545 |
| `tier0_same_fem` | `enc_beatrice_v4_last_ctc_32step` | **0.030** | 0.564 | -0.010 | 0.786 | 0.796 | 8.3% | 301 (1.00) | 0.539 |
| `tier0_same_fem` | `enc_hubert_xlarge_ll60k_last_32step` | **0.030** | 0.556 | -0.016 | 0.763 | 0.779 | 8.3% | 304 (1.00) | 0.498 |
| `tier0_same_fem` | `enc_kotoba_heavy_168m_32step` | **0.026** | 0.572 | -0.035 | 0.751 | 0.786 | 8.3% | 304 (1.00) | 0.499 |
| `tier0_same_fem` | `enc_kotoba_whisper_v2_last_32step` | **0.029** | 0.572 | -0.001 | 0.766 | 0.767 | 8.3% | 303 (1.00) | 0.341 |
| `tier0_same_fem` | `enc_omniasr_ctc_1b_last_32step` | **0.031** | 0.552 | -0.036 | 0.763 | 0.799 | 0.0% | 302 (1.00) | 0.501 |
| `tier1_normal_male` | `enc_beatrice_v4_ctc_logits_32step` | **0.071** | 0.476 | 0.569 | 0.724 | 0.155 | 27.7% | 331 (0.37) | 0.307 |
| `tier1_normal_male` | `enc_beatrice_v4_last_ctc_32step` | **0.066** | 0.505 | 0.373 | 0.590 | 0.218 | 20.4% | 328 (0.38) | 0.303 |
| `tier1_normal_male` | `enc_hubert_xlarge_ll60k_last_prelift_32step` | **0.063** | 0.496 | 0.477 | 0.642 | 0.165 | 25.8% | 329 (0.40) | 0.295 |
| `tier1_normal_male` | `enc_kotoba_heavy_168m_prelift_32step` | **0.060** | 0.495 | 0.517 | 0.687 | 0.170 | 21.3% | 331 (0.38) | 0.305 |
| `tier1_normal_male` | `enc_kotoba_whisper_v2_last_prelift_32step` | **0.059** | 0.499 | 0.520 | 0.688 | 0.168 | 22.1% | 331 (0.39) | 0.285 |
| `tier1_normal_male` | `enc_omniasr_ctc_1b_last_prelift_32step` | **0.061** | 0.489 | 0.444 | 0.617 | 0.173 | 20.2% | 328 (0.39) | 0.293 |
| `tier2_extreme_male` | `enc_beatrice_v4_ctc_logits_32step` | **0.094** | 0.440 | 0.620 | 0.736 | 0.116 | 15.3% | 295 (0.67) | 0.283 |
| `tier2_extreme_male` | `enc_beatrice_v4_last_ctc_32step` | **0.066** | 0.468 | 0.381 | 0.536 | 0.154 | 8.6% | 293 (0.68) | 0.271 |
| `tier2_extreme_male` | `enc_hubert_xlarge_ll60k_last_prelift_32step` | **0.073** | 0.459 | 0.551 | 0.653 | 0.102 | 10.7% | 295 (0.69) | 0.267 |
| `tier2_extreme_male` | `enc_kotoba_heavy_168m_prelift_32step` | **0.061** | 0.470 | 0.573 | 0.702 | 0.128 | 13.7% | 296 (0.68) | 0.300 |
| `tier2_extreme_male` | `enc_kotoba_whisper_v2_last_prelift_32step` | **0.071** | 0.475 | 0.564 | 0.688 | 0.124 | 14.5% | 294 (0.68) | 0.261 |
| `tier2_extreme_male` | `enc_omniasr_ctc_1b_last_prelift_32step` | **0.060** | 0.459 | 0.490 | 0.639 | 0.149 | 11.8% | 294 (0.68) | 0.271 |

## Tab 3: Fast Inference Speed Shootout (8-step vs 32-step)
| Tier | System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) | RTF ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tier1_normal_male` | `speed_beatrice_v4_last_ctc_32step` | **0.066** | 0.505 | 0.373 | 0.590 | 0.218 | 20.4% | 328 (0.38) | 0.303 |
| `tier1_normal_male` | `speed_beatrice_v4_last_ctc_8step` | **0.063** | 0.497 | 0.359 | 0.582 | 0.224 | 19.8% | 328 (0.39) | 0.083 |
| `tier1_normal_male` | `speed_kotoba_whisper_v2_last_32step` | **0.059** | 0.499 | 0.520 | 0.688 | 0.168 | 22.1% | 331 (0.39) | 0.285 |
| `tier1_normal_male` | `speed_kotoba_whisper_v2_last_8step` | **0.059** | 0.491 | 0.511 | 0.674 | 0.164 | 21.4% | 331 (0.39) | 0.079 |
| `tier2_extreme_male` | `speed_beatrice_v4_last_ctc_32step` | **0.066** | 0.468 | 0.381 | 0.536 | 0.154 | 8.6% | 293 (0.68) | 0.271 |
| `tier2_extreme_male` | `speed_beatrice_v4_last_ctc_8step` | **0.065** | 0.463 | 0.370 | 0.529 | 0.159 | 9.1% | 293 (0.67) | 0.075 |
| `tier2_extreme_male` | `speed_kotoba_whisper_v2_last_32step` | **0.071** | 0.475 | 0.564 | 0.688 | 0.124 | 14.5% | 294 (0.68) | 0.261 |
| `tier2_extreme_male` | `speed_kotoba_whisper_v2_last_8step` | **0.070** | 0.473 | 0.578 | 0.683 | 0.105 | 13.4% | 294 (0.68) | 0.074 |

## Additional Objective Controls (Raw No-Prelift & 16-step)
| Tier | System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) | RTF ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tier1_normal_male` | `enc_hubert_xlarge_ll60k_last_raw_32step` | **0.061** | 0.496 | 0.423 | 0.594 | 0.171 | 20.7% | 328 (0.40) | 0.293 |
| `tier1_normal_male` | `enc_kotoba_heavy_168m_raw_32step` | **0.058** | 0.497 | 0.515 | 0.672 | 0.157 | 20.1% | 331 (0.39) | 0.301 |
| `tier1_normal_male` | `enc_kotoba_whisper_v2_last_raw_32step` | **0.058** | 0.499 | 0.525 | 0.672 | 0.148 | 21.7% | 331 (0.39) | 0.285 |
| `tier1_normal_male` | `enc_omniasr_ctc_1b_last_raw_32step` | **0.068** | 0.483 | 0.400 | 0.575 | 0.175 | 23.1% | 328 (0.39) | 0.289 |
| `tier1_normal_male` | `speed_beatrice_v4_last_ctc_16step` | **0.065** | 0.504 | 0.370 | 0.583 | 0.213 | 20.9% | 328 (0.38) | 0.154 |
| `tier1_normal_male` | `speed_kotoba_whisper_v2_last_16step` | **0.059** | 0.497 | 0.518 | 0.689 | 0.171 | 21.4% | 331 (0.40) | 0.147 |
| `tier2_extreme_male` | `enc_hubert_xlarge_ll60k_last_raw_32step` | **0.066** | 0.457 | 0.518 | 0.641 | 0.123 | 10.3% | 296 (0.68) | 0.262 |
| `tier2_extreme_male` | `enc_kotoba_heavy_168m_raw_32step` | **0.057** | 0.474 | 0.567 | 0.697 | 0.129 | 11.9% | 295 (0.68) | 0.296 |
| `tier2_extreme_male` | `enc_kotoba_whisper_v2_last_raw_32step` | **0.067** | 0.475 | 0.561 | 0.692 | 0.131 | 12.2% | 293 (0.68) | 0.261 |
| `tier2_extreme_male` | `enc_omniasr_ctc_1b_last_raw_32step` | **0.069** | 0.449 | 0.471 | 0.620 | 0.149 | 9.9% | 295 (0.69) | 0.266 |
| `tier2_extreme_male` | `speed_beatrice_v4_last_ctc_16step` | **0.067** | 0.468 | 0.383 | 0.540 | 0.157 | 7.5% | 293 (0.67) | 0.141 |
| `tier2_extreme_male` | `speed_kotoba_whisper_v2_last_16step` | **0.070** | 0.475 | 0.557 | 0.678 | 0.121 | 14.5% | 294 (0.68) | 0.135 |
