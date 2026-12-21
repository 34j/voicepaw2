# voicepaw2 `exp_v5` — Hard Discrete Abstraction (`FSQ-1000 25Hz` & `KMeans-256`) + `WordAccentFlowF0` + 2-Pass + `34j` (2023 vs 2026)
- **Core Innovation:** Zero-residual hard discrete bottlenecks (4,000x tighter than continuous Kotoba), zero source RMS, 5-level word-accent Flow-Matching F0 generator, and 2-Pass Re-Encoded Purification.
- **User Voices:** `437aewuh/jvs-34j-2023` (low voice) & `437aewuh/jvs-34j-2026` (womanly attempt), 75Hz HPF + active-speech -20dBFS RMS normalized, parallel held-out `1..3.wav`.

## Tab 1: `34j_2023` (Low Voice) 1-to-1 & Abstraction (`Nahida` & `Furina`)
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_expv4_cont_fujisaki_droprms` | **0.050** | 0.542 | +0.707 | 0.751 | 0.044 | 12.8% | 268 (0.70) |
| `02_fsq1000_25hz_zeroshot` | **0.047** | 0.548 | +0.716 | 0.796 | 0.079 | 36.1% | 267 (0.71) |
| `03_kmeans256_zeroshot` | **0.053** | 0.550 | +0.774 | 0.813 | 0.038 | 84.8% | 268 (0.68) |
| `04_fsq1000_1to1_revbt` | **0.060** | 0.523 | +0.721 | 0.789 | 0.067 | 33.5% | 268 (0.73) |
| `05_kmeans256_1to1_revbt` | **0.061** | 0.539 | +0.770 | 0.804 | 0.033 | 80.2% | 268 (0.69) |
| `06_fsq1000_1to1_2pass` | **0.051** | 0.537 | +0.741 | 0.817 | 0.077 | 46.6% | 268 (0.72) |

## Tab 2: `34j_2026` (Womanly Voice) 1-to-1 & Abstraction (`Nahida` & `Furina`)
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_expv4_cont_fujisaki_droprms` | **0.027** | 0.574 | +0.721 | 0.819 | 0.097 | 11.8% | 300 (0.99) |
| `02_fsq1000_25hz_zeroshot` | **0.032** | 0.571 | +0.779 | 0.859 | 0.080 | 23.1% | 301 (0.99) |
| `03_kmeans256_zeroshot` | **0.037** | 0.572 | +0.789 | 0.864 | 0.075 | 81.3% | 301 (0.99) |
| `04_fsq1000_1to1_revbt` | **0.034** | 0.557 | +0.776 | 0.847 | 0.071 | 24.0% | 303 (0.99) |
| `05_kmeans256_1to1_revbt` | **0.041** | 0.560 | +0.786 | 0.843 | 0.057 | 78.0% | 302 (0.99) |
| `06_fsq1000_1to1_2pass` | **0.031** | 0.567 | +0.770 | 0.854 | 0.085 | 27.8% | 301 (0.99) |

## Tab 3: Pitch Abstraction (`Linear` vs `Fujisaki 0.5` vs `WordAccentFlowF0`)
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pitch_00_linear` | **0.046** | 0.519 | +0.813 | 0.838 | 0.025 | 18.0% | 326 (0.96) |
| `pitch_05_fujisaki` | **0.046** | 0.516 | +0.806 | 0.827 | 0.021 | 21.6% | 326 (0.95) |
| `pitch_word_accent_flow_gen` | **0.063** | 0.493 | +0.739 | 0.786 | 0.047 | 18.0% | 246 (0.91) |

## Tab 4: Deep Genshin Males (`Neuvillette 127Hz` & `Dainsleif 93Hz`)
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_expv4_cont_fujisaki_droprms` | **0.090** | 0.445 | +0.700 | 0.775 | 0.075 | 3.8% | 298 (0.99) |
| `02_fsq1000_25hz_fujisaki` | **0.082** | 0.445 | +0.725 | 0.778 | 0.053 | 5.0% | 297 (0.99) |
| `03_kmeans256_fujisaki` | **0.077** | 0.461 | +0.731 | 0.780 | 0.049 | 65.3% | 293 (0.99) |
| `04_fsq1000_word_accent_flow_f0` | **0.105** | 0.428 | +0.732 | 0.777 | 0.045 | 10.2% | 221 (0.94) |
| `05_fsq1000_2pass` | **0.090** | 0.436 | +0.732 | 0.799 | 0.067 | 12.2% | 297 (0.99) |
