# Controlled Local CUDA Lab — Anti-Male Encoder Showdown (Fixed Clean F0) & Simple Zero-Neural F0 Methods

## Experiment A: Anti-Male Encoder Showdown (IDENTICAL Clean F0, ZERO Broken Pitch Generator)
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_expv4_cont_base` | **0.034** | 0.573 | **+0.643** | 0.740 | 0.097 | **15.2%** | 275 (0.60) |
| `02_expv4_cont_specialist` | **0.034** | 0.571 | **+0.626** | 0.712 | 0.086 | **14.4%** | 275 (0.60) |
| `03_expv5_fsq1000_base` | **0.040** | 0.561 | **+0.659** | 0.754 | 0.095 | **28.3%** | 274 (0.60) |
| `04_expv5_fsq1000_1to1` | **0.047** | 0.541 | **+0.693** | 0.770 | 0.077 | **31.3%** | 275 (0.58) |
| `05_expv6_pure_phon_zeroshot` | **0.041** | 0.562 | **+0.674** | 0.766 | 0.093 | **19.6%** | 276 (0.61) |
| `06_expv6_pure_phon_1to1_lora` | **0.040** | 0.562 | **+0.674** | 0.761 | 0.087 | **17.6%** | 276 (0.59) |
| `07_expv6_phon_fsq4_1to1_lora` | **0.039** | 0.559 | **+0.684** | 0.769 | 0.086 | **16.9%** | 276 (0.59) |

## Experiment B: 7 Simple Zero-Neural F0 Methods (Fixed Best Encoder `06_expv6_pure_phon_1to1_lora` -> Nahida)
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `f0_01_const_shift_plus13st` | **0.065** | 0.537 | **+0.672** | 0.787 | 0.115 | **19.6%** | 261 (0.73) |
| `f0_02_mean_std_match` | **0.056** | 0.535 | **+0.697** | 0.789 | 0.092 | **18.9%** | 292 (0.72) |
| `f0_03_compressed_swing_065` | **0.051** | 0.546 | **+0.686** | 0.795 | 0.109 | **18.5%** | 285 (0.80) |
| `f0_04_decl_undo_tail_lift` | **0.053** | 0.551 | **+0.667** | 0.774 | 0.107 | **19.8%** | 283 (0.56) |
| `f0_05_decl_undo_soft_clamp` | **0.053** | 0.550 | **+0.682** | 0.785 | 0.102 | **22.5%** | 282 (0.59) |
| `f0_06_mora_2level_spline` | **0.057** | 0.542 | **+0.685** | 0.774 | 0.088 | **22.7%** | 275 (0.67) |
| `f0_07_hybrid_mora_55_tempo` | **0.062** | 0.539 | **+0.662** | 0.773 | 0.111 | **33.6%** | 274 (0.68) |

### Experiment A Breakdown — `34j_2026` Only (Fixed Clean F0)
| System | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | flat 1-4k ↓ |
|---|---:|---:|---:|---:|---:|
| `01_expv4_cont_base` | **+0.651** | 0.780 | 0.128 | **14.1%** | 0.030 |
| `02_expv4_cont_specialist` | **+0.635** | 0.756 | 0.121 | **12.0%** | 0.028 |
| `03_expv5_fsq1000_base` | **+0.672** | 0.797 | 0.125 | **27.0%** | 0.038 |
| `04_expv5_fsq1000_1to1` | **+0.719** | 0.807 | 0.088 | **30.5%** | 0.043 |
| `05_expv6_pure_phon_zeroshot` | **+0.661** | 0.780 | 0.119 | **16.5%** | 0.037 |
| `06_expv6_pure_phon_1to1_lora` | **+0.673** | 0.788 | 0.114 | **11.4%** | 0.036 |
| `07_expv6_phon_fsq4_1to1_lora` | **+0.686** | 0.795 | 0.109 | **11.1%** | 0.036 |

### Experiment A Breakdown — `34j_2023` Only (Fixed Clean F0)
| System | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | flat 1-4k ↓ |
|---|---:|---:|---:|---:|---:|
| `01_expv4_cont_base` | **+0.635** | 0.700 | 0.065 | **16.2%** | 0.038 |
| `02_expv4_cont_specialist` | **+0.617** | 0.667 | 0.050 | **16.7%** | 0.040 |
| `03_expv5_fsq1000_base` | **+0.645** | 0.711 | 0.065 | **29.6%** | 0.042 |
| `04_expv5_fsq1000_1to1` | **+0.667** | 0.733 | 0.066 | **32.1%** | 0.051 |
| `05_expv6_pure_phon_zeroshot` | **+0.687** | 0.753 | 0.066 | **22.7%** | 0.045 |
| `06_expv6_pure_phon_1to1_lora` | **+0.675** | 0.734 | 0.059 | **23.8%** | 0.044 |
| `07_expv6_phon_fsq4_1to1_lora` | **+0.681** | 0.743 | 0.062 | **22.7%** | 0.042 |
