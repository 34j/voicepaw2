# voicepaw2 `exp_v4` — Massive 95-Speaker Genshin + VIB-DeMasc + Harmonic Sharpness + Reverse-Parallel 1-to-1
- **Dataset:** 100% Japanese Genshin `501-plus` (97 major characters, 58,199 train clips, deepest males in base, zero JVS).
- **Targets:** `Nahida`, `Furina`, `Klee`, `Navia` (with Target Reference audio in Web UI).
- **Weights:** All checkpoints uploaded immediately to `437aewuh/voicepaw2-checkpoints/exp_v4/checkpoints/`.

## Tab 1: Reverse-Parallel Back-Translation 1-to-1 vs Zero-Shot (`Neuvillette` & `Childe` -> `Nahida` & `Furina`)
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `01_massive_base_zeroshot` | **0.082** | 0.453 | +0.614 | 0.813 | 0.199 | 8.3% | 318 (0.98) |
| `02_target_specialist_zeroshot` | **0.086** | 0.447 | +0.606 | 0.804 | 0.197 | 7.3% | 320 (0.98) |
| `03_revbt_1to1_full177m` | **0.092** | 0.445 | +0.611 | 0.804 | 0.193 | 9.3% | 319 (0.98) |
| `04_revbt_1to1_plus_coral` | **0.088** | 0.443 | +0.604 | 0.805 | 0.201 | 9.7% | 318 (0.98) |
| `05_revbt_1to1_drop_src_rms` | **0.087** | 0.444 | +0.619 | 0.804 | 0.185 | 10.4% | 319 (0.98) |

## Tab 2: Multi-Target Zero-Shot (`Nahida`, `Furina`, `Klee`, `Navia`)
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `massive_base_95spk_16step` | **0.067** | 0.457 | +0.628 | 0.747 | 0.119 | 5.6% | 347 (0.98) |
| `massive_base_95spk_8step` | **0.067** | 0.451 | +0.628 | 0.743 | 0.115 | 5.9% | 347 (0.98) |
| `massive_base_drop_rms` | **0.065** | 0.463 | +0.622 | 0.743 | 0.121 | 6.4% | 346 (0.98) |
| `target_specialist_16step` | **0.078** | 0.456 | +0.653 | 0.774 | 0.121 | 3.7% | 308 (0.98) |

## Tab 3: Pitch & Prosody (`Linear` vs `Fujisaki 0.5` vs `LongCtx-64fem`)
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pitch_00_linear` | **0.066** | 0.459 | +0.635 | 0.740 | 0.105 | 7.5% | 340 (0.99) |
| `pitch_05_fujisaki` | **0.069** | 0.457 | +0.627 | 0.742 | 0.115 | 7.0% | 343 (0.99) |
| `pitch_longctx_64fem_060` | **0.067** | 0.450 | +0.617 | 0.722 | 0.105 | 6.8% | 356 (0.98) |

## Tab 4: Tier 0 Sanity Gate (`Nahida`, `Furina`, `Klee`, `Navia`)
| System | flat 1-4k ↓ | mel dF ↑ | Anti-Male ↑ | Sim Tgt ↑ | Sim Src ↓ | JA CER ↓ | F0 Hz (r) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bigvgan_gt` | **0.037** | 0.532 | -0.227 | 0.715 | 0.942 | 2.1% | 369 (0.99) |
| `massive_base_95spk` | **0.052** | 0.526 | -0.062 | 0.743 | 0.805 | 2.1% | 363 (0.99) |
| `orig_gt` | **0.036** | 0.528 | -0.287 | 0.713 | 1.000 | 2.1% | 369 (1.00) |
| `target_specialist` | **0.067** | 0.514 | -0.050 | 0.781 | 0.831 | 4.2% | 361 (0.99) |
