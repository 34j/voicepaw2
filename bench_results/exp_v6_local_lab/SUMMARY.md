# Controlled Local CUDA Lab — Anti-Male Encoder Showdown (Fixed Clean F0) & Simple Zero-Neural F0 Methods

## Experiment A: Anti-Male Encoder Showdown (IDENTICAL Clean F0, ZERO Broken Pitch Generator)
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_expv4_cont_base` | **0.035** | 0.566 | **+0.647** | 0.739 | 0.092 | **13.1%** | 280 (0.83) |
| `02_expv4_cont_specialist` | **0.033** | 0.564 | **+0.627** | 0.713 | 0.086 | **13.7%** | 280 (0.83) |
| `03_expv5_fsq1000_base` | **0.042** | 0.548 | **+0.642** | 0.746 | 0.104 | **24.0%** | 280 (0.82) |
| `04_expv5_fsq1000_1to1` | **0.047** | 0.532 | **+0.681** | 0.767 | 0.086 | **29.6%** | 280 (0.83) |
| `05_expv6_pure_phon_zeroshot` | **0.043** | 0.553 | **+0.676** | 0.764 | 0.088 | **16.7%** | 282 (0.82) |
| `06_expv6_pure_phon_1to1_lora` | **0.042** | 0.553 | **+0.676** | 0.769 | 0.093 | **16.7%** | 282 (0.81) |
| `07_expv6_phon_fsq4_1to1_lora` | **0.043** | 0.550 | **+0.683** | 0.775 | 0.092 | **15.8%** | 281 (0.82) |

## Experiment B: 7 Simple Zero-Neural F0 Methods (Fixed Best Encoder `06_expv6_pure_phon_1to1_lora` -> Nahida)
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `f0_01_const_shift_plus13st` | **0.065** | 0.537 | **+0.672** | 0.787 | 0.115 | **19.6%** | 261 (0.73) |
| `f0_02_mean_std_match` | **0.056** | 0.535 | **+0.697** | 0.789 | 0.092 | **18.9%** | 292 (0.72) |
| `f0_03_compressed_swing_065` | **0.052** | 0.540 | **+0.676** | 0.773 | 0.096 | **15.8%** | 285 (0.80) |
| `f0_04_decl_undo_tail_lift` | **0.053** | 0.541 | **+0.685** | 0.779 | 0.094 | **20.6%** | 282 (0.61) |
| `f0_05_decl_undo_soft_clamp` | **0.052** | 0.542 | **+0.684** | 0.782 | 0.098 | **19.4%** | 281 (0.67) |
| `f0_06_mora_2level_spline` | **0.064** | 0.538 | **+0.681** | 0.782 | 0.101 | **19.2%** | 277 (0.68) |
| `f0_07_hybrid_mora_55_tempo` | **0.060** | 0.542 | **+0.673** | 0.773 | 0.100 | **17.6%** | 276 (0.70) |

### Experiment A Breakdown — `34j_2026` Only (Fixed Clean F0)
| System | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | flat 1-4k ↓ |
|---|---:|---:|---:|---:|---:|
| `01_expv4_cont_base` | **+0.661** | 0.786 | 0.125 | **10.0%** | 0.027 |
| `02_expv4_cont_specialist` | **+0.635** | 0.765 | 0.130 | **10.0%** | 0.027 |
| `03_expv5_fsq1000_base` | **+0.658** | 0.796 | 0.138 | **16.1%** | 0.035 |
| `04_expv5_fsq1000_1to1` | **+0.696** | 0.797 | 0.101 | **28.6%** | 0.039 |
| `05_expv6_pure_phon_zeroshot` | **+0.679** | 0.789 | 0.110 | **10.0%** | 0.034 |
| `06_expv6_pure_phon_1to1_lora` | **+0.679** | 0.798 | 0.119 | **14.3%** | 0.033 |
| `07_expv6_phon_fsq4_1to1_lora` | **+0.681** | 0.805 | 0.124 | **12.9%** | 0.033 |

### Experiment A Breakdown — `34j_2023` Only (Fixed Clean F0)
| System | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | flat 1-4k ↓ |
|---|---:|---:|---:|---:|---:|
| `01_expv4_cont_base` | **+0.633** | 0.692 | 0.059 | **16.2%** | 0.044 |
| `02_expv4_cont_specialist` | **+0.619** | 0.660 | 0.042 | **17.5%** | 0.040 |
| `03_expv5_fsq1000_base` | **+0.626** | 0.696 | 0.071 | **32.0%** | 0.049 |
| `04_expv5_fsq1000_1to1` | **+0.667** | 0.738 | 0.071 | **30.6%** | 0.055 |
| `05_expv6_pure_phon_zeroshot` | **+0.672** | 0.739 | 0.067 | **23.4%** | 0.052 |
| `06_expv6_pure_phon_1to1_lora` | **+0.673** | 0.740 | 0.067 | **19.2%** | 0.052 |
| `07_expv6_phon_fsq4_1to1_lora` | **+0.685** | 0.745 | 0.060 | **18.7%** | 0.053 |
