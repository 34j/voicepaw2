# voicepaw2 `exp_v3` — Fixed Kotoba-168M + BigVGAN-v2 (Single-GPU Bold Exploration)
- **Legal Boundary:** `jvs_ver1` was strictly **EVAL-ONLY** (zero training/adaptation/GRL).
- **Weights:** All checkpoints uploaded immediately to `437aewuh/voicepaw2-checkpoints/exp_v3/checkpoints/`.

## Tab 1: Pitch Physics on Untouched JVS Males (All Furina-Specialist-168M)
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) | RTF ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pitch_00_linear` | **0.091** | 0.485 | +0.485 | 0.660 | 0.175 | 3.7% | 320 (1.00) | 0.203 |
| `pitch_05_fujisaki_balanced` | **0.089** | 0.485 | +0.506 | 0.668 | 0.162 | 3.7% | 320 (0.99) | 0.155 |
| `pitch_10_fujisaki_full` | **0.087** | 0.482 | +0.477 | 0.659 | 0.182 | 5.6% | 330 (0.89) | 0.151 |
| `pitch_longctx_neural_refiner` | **0.093** | 0.482 | +0.522 | 0.688 | 0.166 | 3.7% | 326 (0.99) | 0.151 |

## Tab 2: Any-Man-to-One & Anti-Male CFG on Untouched JVS Males (Fujisaki 0.5 Pitch)
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) | RTF ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_demasc_168m` | **0.073** | 0.484 | +0.479 | 0.642 | 0.163 | 3.0% | 318 (0.97) | 0.153 |
| `base_demasc_antimale_cfg045` | **0.080** | 0.475 | +0.471 | 0.640 | 0.168 | 3.0% | 322 (0.99) | 0.226 |
| `furina_specialist_168m_16step` | **0.089** | 0.485 | +0.506 | 0.668 | 0.162 | 3.7% | 320 (0.99) | 0.152 |
| `furina_specialist_168m_8step` | **0.089** | 0.480 | +0.509 | 0.672 | 0.163 | 3.7% | 319 (0.99) | 0.081 |
| `furina_specialist_prelift` | **0.093** | 0.483 | +0.511 | 0.666 | 0.155 | 6.4% | 318 (0.99) | 0.153 |

## Tab 3: One-to-One Input Specialization (`Dainsleif` & `Childe`, Zero Parallel, Zero JVS)
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) | RTF ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_zeroshot_raw` | **0.057** | 0.525 | +0.555 | 0.750 | 0.196 | 12.1% | 340 (0.99) | 0.139 |
| `02_zeroshot_prelift` | **0.059** | 0.524 | +0.536 | 0.742 | 0.206 | 12.8% | 339 (0.99) | 0.136 |
| `03_coral_ot_1sec_raw` | **0.056** | 0.525 | +0.544 | 0.743 | 0.198 | 12.1% | 340 (0.99) | 0.137 |
| `04_cycle_1to1_adapter_raw` | **0.056** | 0.528 | +0.551 | 0.748 | 0.196 | 12.8% | 341 (0.99) | 0.160 |
| `05_cycle_1to1_plus_coral_raw` | **0.055** | 0.526 | +0.556 | 0.743 | 0.187 | 12.8% | 341 (0.99) | 0.160 |

## Tab 4: Tier 0 Sanity Gate (`Furina -> Furina`)
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) | RTF ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_demasc_168m` | **0.042** | 0.533 | -0.054 | 0.737 | 0.792 | 2.4% | 335 (0.99) | 0.136 |
| `bigvgan_gt` | **0.046** | 0.540 | -0.206 | 0.754 | 0.960 | 1.2% | 336 (0.99) | 0.000 |
| `furina_specialist_168m` | **0.041** | 0.527 | -0.079 | 0.758 | 0.837 | 1.2% | 335 (0.99) | 0.135 |
| `orig_gt` | **0.044** | 0.536 | -0.221 | 0.779 | 1.000 | 1.2% | 335 (1.00) | 0.000 |
