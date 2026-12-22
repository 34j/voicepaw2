# Crazy Ideas Lab — Local RTX 4070 SUPER Results (Zero Training!)

All systems tested on **identical clean lung-air sculpted F0** (except `09_crazy_franken_nahida_f0` which grafts real Nahida micro-F0 curves).

## Overall (34j_2026 + 34j_2023 -> Nahida)

| System | Sim Tgt (↑) | Sim Src (↓) | Anti-Male Margin (↑) | CER % (↓) | flat 1-4k (↓) | 2026 Tgt / Margin / CER | 2023 Tgt / Margin / CER |
|---|---:|---:|---:|---:|---:|---|---|
| `00_base_expv4_specialist` | **0.691** | 0.094 | **+0.596** | **15.1%** | 0.046 | 0.749 / +0.612 / 11.4% | 0.633 / +0.581 / 18.7% |
| `01_base_expv6_phon_fsq4_lora` | **0.789** | 0.106 | **+0.684** | **18.3%** | 0.055 | 0.833 / +0.701 / 12.9% | 0.745 / +0.667 / 23.8% |
| `02_crazy_franken_kotoba_knn` | **0.745** | 0.109 | **+0.636** | **13.2%** | 0.066 | 0.783 / +0.622 / 9.4% | 0.707 / +0.651 / 17.0% |
| `03_crazy_viterbi_utau_kotoba` | **0.742** | 0.087 | **+0.655** | **16.1%** | 0.058 | 0.804 / +0.666 / 15.2% | 0.680 / +0.644 / 17.0% |
| `04_crazy_franken_mel_sdedit` | **0.787** | 0.079 | **+0.708** | **16.6%** | 0.097 | 0.815 / +0.692 / 14.8% | 0.760 / +0.724 / 18.4% |
| `05_crazy_neg_prompt_cfg` | **0.656** | 0.119 | **+0.537** | **11.0%** | 0.042 | 0.795 / +0.685 / 8.6% | 0.517 / +0.390 / 13.3% |
| `06_crazy_coarse_to_fine_ode` | **0.760** | 0.084 | **+0.676** | **11.3%** | 0.064 | 0.803 / +0.656 / 9.7% | 0.717 / +0.696 / 13.0% |
| `07_crazy_2pass_telephone` | **0.776** | 0.094 | **+0.682** | **24.7%** | 0.050 | 0.823 / +0.694 / 14.4% | 0.728 / +0.669 / 34.9% |
| `08_crazy_franken_negcfg_mix` | **0.795** | 0.074 | **+0.721** | **20.1%** | 0.054 | 0.833 / +0.733 / 14.0% | 0.757 / +0.708 / 26.2% |
| `09_crazy_franken_nahida_f0` | **0.729** | 0.076 | **+0.653** | **18.1%** | 0.061 | 0.781 / +0.647 / 17.8% | 0.677 / +0.660 / 18.4% |

## Franken-Nahida Viterbi Stitch Statistics

- `34j_2026_utt01`: {'phon_exact_pct': 100.0, 'triphone_exact_pct': 72.7, 'num_chunks': 89, 'mean_chunk_frames': 8.89, 'mean_chunk_ms': 94.8, 'max_chunk_frames': 35, 'unique_nahida_clips': 59, 'retrieve_ms': 290.7}
- `34j_2026_utt02`: {'phon_exact_pct': 98.8, 'triphone_exact_pct': 59.2, 'num_chunks': 101, 'mean_chunk_frames': 7.33, 'mean_chunk_ms': 78.2, 'max_chunk_frames': 28, 'unique_nahida_clips': 66, 'retrieve_ms': 93.6}
- `34j_2023_utt01`: {'phon_exact_pct': 100.0, 'triphone_exact_pct': 74.8, 'num_chunks': 74, 'mean_chunk_frames': 8.22, 'mean_chunk_ms': 87.6, 'max_chunk_frames': 30, 'unique_nahida_clips': 49, 'retrieve_ms': 68.9}
- `34j_2023_utt02`: {'phon_exact_pct': 98.6, 'triphone_exact_pct': 46.4, 'num_chunks': 97, 'mean_chunk_frames': 7.11, 'mean_chunk_ms': 75.9, 'max_chunk_frames': 18, 'unique_nahida_clips': 70, 'retrieve_ms': 76.0}
