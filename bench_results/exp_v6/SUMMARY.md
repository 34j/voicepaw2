# voicepaw2 `exp_v6` — Hard Speaker-Free Phoneme+`<breath>` Firewall + Decoupled 1-to-1 Source LoRA + `WordAccentFlowF0 v2`
- **Serialization:** 100% pickle-free `.safetensors` + `.meta.json` (including rolling optimizer states & 58k Viterbi alignments!).
- **Core Innovations:** Viterbi 46-class Phoneme+`<breath>` Top-4 Simplex (`tau=0.5`), Decoupled Source LoRA (`34j_2023`, `34j_2026`, `34j_joint` DTW) keeping Target Decoders on 100% REAL studio clips, Speaker-Free Breath-Group `WordAccentFlowF0 v2`, Pure-`p_tilde` vs `p_tilde`+4-bit FSQ at 25k DDP steps, and `Urhythmic` duration warping.

## Tab 1: `34j_2026` (Womanly Voice) — Hard Phoneme Firewall + Source LoRA (`Nahida` & `Furina`)
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_expv4_cont_flowf0v2` | **0.032** | 0.564 | +0.720 | 0.833 | 0.113 | 10.2% | 266 (0.86) |
| `02_pure_phon_zeroshot` | **0.041** | 0.550 | +0.753 | 0.846 | 0.093 | 9.8% | 269 (0.86) |
| `03_pure_phon_1to1_lora` | **0.038** | 0.540 | +0.764 | 0.858 | 0.094 | 8.3% | 271 (0.86) |
| `04_pure_phon_1to1_joint_lora` | **0.037** | 0.546 | +0.765 | 0.856 | 0.091 | 9.4% | 271 (0.87) |
| `05_phon_fsq4_1to1_lora` | **0.038** | 0.542 | +0.766 | 0.864 | 0.098 | 9.6% | 273 (0.86) |
| `06_pure_phon_1to1_urhythmic` | **0.046** | 0.536 | +0.724 | 0.838 | 0.114 | 9.2% | 272 (0.86) |

## Tab 2: `34j_2023` (Low Voice) — Hard Phoneme Firewall + Joint DTW LoRA (`Nahida` & `Furina`)
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_expv4_cont_flowf0v2` | **0.055** | 0.534 | +0.730 | 0.788 | 0.058 | 11.7% | 246 (0.69) |
| `02_pure_phon_zeroshot` | **0.066** | 0.531 | +0.756 | 0.814 | 0.058 | 15.2% | 251 (0.68) |
| `03_pure_phon_1to1_lora` | **0.068** | 0.535 | +0.739 | 0.802 | 0.062 | 12.9% | 251 (0.69) |
| `04_pure_phon_1to1_joint_lora` | **0.068** | 0.534 | +0.758 | 0.808 | 0.050 | 14.3% | 249 (0.68) |
| `05_phon_fsq4_1to1_lora` | **0.068** | 0.530 | +0.755 | 0.811 | 0.056 | 14.3% | 250 (0.68) |
| `06_pure_phon_1to1_urhythmic` | **0.074** | 0.521 | +0.771 | 0.803 | 0.032 | 17.6% | 251 (0.66) |

## Tab 3: Deep Genshin Males (`Neuvillette 127Hz` & `Dainsleif 93Hz`) -> 4 Diverse Females
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_expv4_cont_flowf0v2` | **0.089** | 0.447 | +0.678 | 0.768 | 0.090 | 7.6% | 266 (0.74) |
| `02_pure_phon_base` | **0.077** | 0.454 | +0.712 | 0.788 | 0.076 | 4.8% | 266 (0.74) |
| `03_pure_phon_specialist` | **0.086** | 0.442 | +0.688 | 0.771 | 0.083 | 6.9% | 266 (0.74) |
| `04_phon_fsq4_base` | **0.080** | 0.449 | +0.697 | 0.785 | 0.088 | 8.0% | 265 (0.73) |
| `05_pure_phon_urhythmic` | **0.091** | 0.444 | +0.686 | 0.752 | 0.066 | 9.5% | 265 (0.75) |

## Tab 4: `WordAccentFlowF0 v2` vs `Fujisaki-0.5` + `<breath>` Toggle + Tier-0 Ceiling
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_bigvgan_gt` | **0.052** | 0.529 | -0.285 | 0.715 | 1.000 | 4.2% | 363 (1.00) |
| `01_fujisaki_05` | **0.048** | 0.500 | +0.718 | 0.820 | 0.101 | 21.8% | 283 (0.99) |
| `02_flowf0_v2_keep_breath` | **0.060** | 0.482 | +0.750 | 0.825 | 0.076 | 14.3% | 263 (0.79) |
| `02_pure_phon_specialist` | **0.067** | 0.508 | -0.050 | 0.776 | 0.826 | 4.2% | 361 (1.00) |
| `03_flowf0_v2_mute_breath` | **0.061** | 0.461 | +0.753 | 0.833 | 0.080 | 19.3% | 263 (0.78) |
| `03_phon_fsq4_specialist` | **0.067** | 0.505 | -0.066 | 0.755 | 0.821 | 12.5% | 363 (1.00) |
