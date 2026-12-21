# voicepaw2 Exhaustive Vast.ai Benchmark Report

## Phase 0: Dataset & 4-Judge Ground-Truth Ceiling
- Clips: **1463 train**, **77 val**, **126 strictly unseen deep males**
- GT Female Ceiling: `sim_tgt=0.801`, `UTMOS22=1.88`, `DNSMOS=2.81` (bak=`3.84`), `CER=7.0%`, `GT Unseen Male CER=6.4%`

## Phase 1: Exhaustive F0 Extractor Benchmark

| Method | Syn Clean | Syn Fry | Syn 12dB | Real M Cons | Real M OctErr | Real F Cons | Real M 20dB | Chunk200 | ms/200ms | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `swiftf0` | 88.2% | 87.3% | 61.5% | 81.3% | 0.0% | 82.1% | 81.3% | 35.2% | 1.2 | 0.0018 |
| `torchfcpe_gpu` | 99.9% | 99.6% | 85.4% | 90.1% | 0.1% | 95.0% | 62.6% | 27.5% | 1.4 | 0.0004 |
| `torchfcpe_cpu` | 99.9% | 99.7% | 85.4% | 90.1% | 0.1% | 95.0% | 62.7% | 27.5% | 6.8 | 0.0045 |
| `torchcrepe_tiny` | 99.3% | 99.5% | 70.9% | 82.4% | 4.5% | 84.4% | 59.5% | 33.0% | 2.6 | 0.0060 |
| `torchcrepe_full` | 99.9% | 99.8% | 91.4% | 86.4% | 1.6% | 87.2% | 69.0% | 32.3% | 6.1 | 0.0120 |
| `pyworld_harvest` | 97.3% | 47.8% | 59.3% | 84.6% | 0.5% | 83.2% | 52.4% | 23.8% | 26.5 | 0.1265 |
| `pyworld_dio` | 99.0% | 83.4% | 7.7% | 84.2% | 0.8% | 84.5% | 56.6% | 27.3% | 1.1 | 0.0073 |
| `librosa_pyin` | 99.9% | 99.9% | 90.8% | 85.8% | 0.8% | 82.0% | 70.8% | 31.6% | 16.8 | 0.0218 |
| `voicepaw_yin` | 80.5% | 54.8% | 58.4% | 54.0% | 0.4% | 50.8% | 73.9% | 36.7% | 0.7 | 0.0001 |

## Phase 2: Stage-1 Content Encoder Battery (6 Orthogonal Axes + Pre-Lift)

| Encoder | Lic | Hz | Dim | VTLP Cos | Gender LOSO | PreLift LOSO | Phoneme | Para F1 | Noisy20 | Chk200 | GPU ms/200 | CPU ms/200 | Stage1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `beatrice_v4_ctc_logits` | Apache-2.0 | 50.0 | 48 | 0.876 | 54.4% | 54.4% | 95.0% | 56.7% | 0.732 | 0.992 | 2.6 | 19.2 | **83.2** |
| `beatrice_v5_ctc_logits` | Apache-2.0* | 50.0 | 48 | 0.856 | 52.5% | 55.6% | 90.0% | 53.3% | 0.724 | 0.990 | 2.7 | 20.6 | **82.0** |
| `beatrice_v4_ctc_probs` | Apache-2.0 | 50.0 | 48 | 0.917 | 58.1% | 54.4% | 95.7% | 44.6% | 0.794 | 0.830 | 2.6 | 18.8 | **81.6** |
| `kotoba_whisper_v2_last` | Apache-2.0 | 50.0 | 1280 | 0.927 | 78.1% | 77.5% | 85.1% | 64.7% | 0.778 | 0.239 | 23.3 | 2847.7 | **72.5** |
| `reazonspeech_k2_zipformer` | Apache-2.0 | 25.0 | 512 | 0.891 | 67.5% | 67.5% | 80.8% | 34.0% | 0.836 | 0.060 | 19.4 | 19.4 | **72.3** |
| `hubert_xlarge_ll60k_last` | Apache-2.0 | 50.0 | 1280 | 0.861 | 71.2% | 63.1% | 86.2% | 69.1% | 0.585 | 0.469 | 8.0 | 161.2 | **72.3** |
| `omniasr_ctc_1b_last` | Apache-2.0 | 50.0 | 1280 | 0.923 | 82.5% | 61.3% | 86.4% | 67.3% | 0.823 | 0.291 | 7.8 | 154.1 | **71.5** |
| `beatrice_v4_last` | Apache-2.0 | 50.0 | 768 | 0.904 | 84.4% | 78.8% | 96.1% | 67.5% | 0.772 | 0.536 | 2.6 | 18.4 | **71.3** |
| `beatrice_v4_last_ctc` | Apache-2.0 | 50.0 | 816 | 0.903 | 84.4% | 78.1% | 96.3% | 67.1% | 0.769 | 0.541 | 2.6 | 18.9 | **71.3** |
| `beatrice_v5_last` | Apache-2.0* | 50.0 | 768 | 0.842 | 76.9% | 70.6% | 91.8% | 62.1% | 0.694 | 0.457 | 3.1 | 18.6 | **70.7** |
| `omniasr_ctc_300m_last` | Apache-2.0 | 50.0 | 1024 | 0.900 | 86.9% | 64.4% | 86.1% | 68.6% | 0.760 | 0.266 | 4.4 | 55.2 | **68.0** |
| `whisper_small_last` | Apache-2.0 | 50.0 | 768 | 0.900 | 90.0% | 80.0% | 85.5% | 65.5% | 0.726 | 0.312 | 6.5 | 406.4 | **65.3** |
| `yardstick_contentvec` | CC-BY-SA-3.0 (yardstick) | 50.0 | 768 | 0.847 | 83.8% | 76.2% | 83.7% | 67.4% | 0.567 | 0.335 | 3.2 | 20.2 | **64.7** |
| `hubert_xlarge_ll60k_mid` | Apache-2.0 | 50.0 | 1280 | 0.796 | 90.0% | 85.0% | 85.8% | 73.4% | 0.555 | 0.546 | 8.4 | 196.7 | **61.4** |
| `beatrice_v4_mid` | Apache-2.0 | 50.0 | 768 | 0.841 | 98.8% | 95.6% | 89.4% | 73.2% | 0.662 | 0.410 | 2.8 | 18.7 | **60.4** |
| `whisper_small_mid` | Apache-2.0 | 50.0 | 768 | 0.850 | 99.4% | 99.4% | 85.4% | 74.5% | 0.703 | 0.749 | 6.1 | 400.3 | **60.4** |
| `kotoba_whisper_v2_mid` | Apache-2.0 | 50.0 | 1280 | 0.836 | 100.0% | 100.0% | 85.4% | 77.6% | 0.667 | 0.970 | 23.1 | 2798.0 | **59.6** |
| `cosyvoice3_s3tok_v3` | Apache-2.0 | 25.0 | 32 | 0.777 | 93.8% | 90.6% | 81.8% | 63.8% | 0.661 | 0.659 | 22.5 | 23.8 | **58.4** |
| `hubert_large_ll60k_mid` | Apache-2.0 | 50.0 | 1024 | 0.805 | 99.4% | 96.9% | 86.4% | 72.6% | 0.586 | 0.497 | 4.6 | 65.7 | **57.4** |
| `cosyvoice2_s3tok_v2` | Apache-2.0 | 25.0 | 32 | 0.760 | 96.9% | 90.0% | 81.9% | 63.3% | 0.660 | 0.695 | 12.5 | 12.4 | **56.3** |
| `yardstick_wavlm` | MS/CC-BY-SA (yardstick) | 50.0 | 768 | 0.787 | 100.0% | 93.1% | 84.2% | 71.3% | 0.553 | 0.425 | 4.3 | 23.2 | **55.5** |
| `kyutai_mimi` | CC-BY-4.0 | 12.5 | 512 | 0.663 | 96.9% | 95.6% | 79.3% | 69.7% | 0.572 | 0.568 | 3.8 | 13.9 | **53.0** |
| `w2v_bert_2_mid` | MIT | 50.0 | 1024 | 0.579 | 95.6% | 87.5% | 85.6% | 73.1% | 0.495 | 0.401 | 12.8 | 136.9 | **52.2** |

## Vocoder Initial Quality Assessment (so-vits-svc-fork G_0 & RVC v2 f0G48k vs BigVGAN-v2 24k)

| Vocoder | Dec Params | Sim Self | JA CER ↓ | UTMOS22 | DNSMOS (Bak) | F0 Corr | Flatness | GPU RTF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig_gt` | 0.0M | 1.000 | 6.7% | 2.18 | 2.91 (3.89) | 1.00 | 0.058 | 0.0000 |
| `bigvgan_v2_24k` | 112.4M | 0.918 | 7.4% | 2.10 | 2.96 (3.95) | 0.99 | 0.063 | 0.0249 |
| `sovits4_default_44k` | 14.5M | 0.520 | 13.2% | 1.66 | 2.66 (3.48) | 0.98 | 0.052 | 0.0113 |
| `rvc_v2_default_48k` | 15.7M | 0.474 | 12.2% | 2.24 | 2.94 (3.88) | 0.99 | 0.066 | 0.0083 |

## Phase 3: Controlled Downstream Mini-VC Content Encoder Shootout

| Trial | Mode | Enc | Params | VC Score | Anti-Male Margin | Sim Tgt | Sim Src | JA CER ↓ | UTMOS22 | DNSMOS (Bak) | F0 Corr | Flatness |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p3_enc_beatrice_v4_ctc_logits` | `studio_4step` | `beatrice_v4_ctc_logits` | 24.6M | **67.2** | 0.552 | 0.678 | 0.126 | 23.7% | 1.28 | 2.79 (3.84) | 0.99 | 0.166 |
| `p3_enc_beatrice_v4_last` | `studio_4step` | `beatrice_v4_last` | 24.7M | **60.8** | 0.349 | 0.529 | 0.180 | 13.4% | 1.29 | 2.75 (3.84) | 0.99 | 0.178 |
| `p3_enc_cosyvoice3_s3tok_v3` | `studio_4step` | `cosyvoice3_s3tok_v3` | 24.6M | **68.2** | 0.555 | 0.680 | 0.125 | 20.4% | 1.33 | 2.80 (3.87) | 0.99 | 0.171 |
| `p3_enc_hubert_xlarge_ll60k_mid` | `studio_4step` | `hubert_xlarge_ll60k_mid` | 24.8M | **60.2** | 0.338 | 0.543 | 0.206 | 11.6% | 1.32 | 2.60 (3.71) | 0.98 | 0.179 |
| `p3_enc_kotoba_whisper_v2_last` | `studio_4step` | `kotoba_whisper_v2_last` | 24.8M | **70.2** | 0.564 | 0.694 | 0.130 | 12.5% | 1.34 | 2.76 (3.85) | 0.99 | 0.148 |
| `p3_enc_omniasr_ctc_1b_last` | `studio_4step` | `omniasr_ctc_1b_last` | 24.8M | **67.4** | 0.492 | 0.649 | 0.157 | 10.6% | 1.35 | 2.71 (3.79) | 0.99 | 0.172 |
| `p3_enc_reazonspeech_k2_zipformer` | `studio_4step` | `reazonspeech_k2_zipformer` | 24.7M | **51.9** | 0.533 | 0.655 | 0.122 | 90.2% | 1.27 | 2.79 (3.86) | 0.99 | 0.185 |

## Phase 4: Objective, Dynamic-Chunk Streaming, Anti-Manliness & 65M Swappability Ablations

| Trial | Mode | Enc | Params | VC Score | Anti-Male Margin | Sim Tgt | Sim Src | JA CER ↓ | UTMOS22 | DNSMOS (Bak) | F0 Corr | Flatness |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p4_anti_male_full` | `studio_4step` | `kotoba_whisper_v2_last` | 24.8M | **70.6** | 0.579 | 0.699 | 0.120 | 13.8% | 1.33 | 2.80 (3.91) | 0.99 | 0.161 |
| `p4_heavy_155m_meanflow_swappable` | `studio_4step` | `kotoba_whisper_v2_last` | 163.5M | **65.5** | 0.486 | 0.579 | 0.093 | 12.7% | 1.25 | 2.72 (3.84) | 0.99 | 0.225 |
| `p4_heavy_155m_meanflow_swappable` | `studio_8step` | `kotoba_whisper_v2_last` | 163.5M | **64.1** | 0.501 | 0.616 | 0.115 | 16.8% | 1.25 | 2.43 (3.70) | 0.99 | 0.192 |
| `p4_heavy_155m_meanflow_swappable` | `realtime_1step` | `kotoba_whisper_v2_last` | 163.5M | **37.3** | 0.055 | 0.088 | 0.034 | 19.4% | 1.26 | 1.70 (3.19) | 0.95 | 0.441 |
| `p4_heavy_155m_meanflow_swappable` | `stream_42ms_4step` | `kotoba_whisper_v2_last` | 163.5M | **64.5** | 0.494 | 0.601 | 0.107 | 18.3% | 1.25 | 2.66 (3.77) | 0.99 | 0.204 |
| `p4_heavy_155m_meanflow_swappable` | `causal_student_42ms` | `kotoba_whisper_v2_last` | 163.5M | **56.2** | 0.395 | 0.515 | 0.120 | 34.4% | 1.25 | 2.62 (3.75) | 0.99 | 0.259 |
| `p4_heavy_155m_meanflow_swappable` | `elastic_8of12_layers` | `kotoba_whisper_v2_last` | 163.5M | **65.5** | 0.507 | 0.604 | 0.098 | 14.0% | 1.26 | 2.62 (3.74) | 0.99 | 0.192 |
| `p4_heavy_155m_rf_best` | `studio_4step` | `kotoba_whisper_v2_last` | 161.9M | **71.8** | 0.579 | 0.704 | 0.125 | 11.5% | 1.44 | 2.90 (3.91) | 0.99 | 0.172 |
| `p4_heavy_155m_rf_best` | `studio_8step` | `kotoba_whisper_v2_last` | 161.9M | **70.7** | 0.576 | 0.715 | 0.139 | 12.5% | 1.38 | 2.74 (3.81) | 0.99 | 0.163 |
| `p4_incontext_65m` | `studio_4step` | `kotoba_whisper_v2_last` | 72.4M | **69.9** | 0.552 | 0.681 | 0.129 | 12.1% | 1.34 | 2.79 (3.87) | 0.99 | 0.161 |
| `p4_incontext_65m` | `elastic_8of12_layers` | `kotoba_whisper_v2_last` | 72.4M | **67.5** | 0.548 | 0.677 | 0.129 | 12.5% | 1.31 | 2.46 (3.64) | 0.99 | 0.156 |
| `p4_multi_encoder_swappable_rf` | `studio_4step` | `kotoba_whisper_v2_last` | 26.4M | **66.9** | 0.557 | 0.676 | 0.120 | 20.8% | 1.28 | 2.62 (3.80) | 0.99 | 0.161 |
| `p4_multi_encoder_swappable_rf` | `stream_42ms_4step` | `kotoba_whisper_v2_last` | 26.4M | **68.7** | 0.598 | 0.698 | 0.100 | 19.3% | 1.28 | 2.67 (3.76) | 0.99 | 0.141 |
| `p4_multi_encoder_swappable_rf` | `causal_student_42ms` | `kotoba_whisper_v2_last` | 26.4M | **61.3** | 0.511 | 0.638 | 0.127 | 37.6% | 1.28 | 2.63 (3.78) | 0.99 | 0.175 |
| `p4_obj_meanflow` | `studio_4step` | `kotoba_whisper_v2_last` | 24.8M | **69.6** | 0.533 | 0.647 | 0.115 | 11.0% | 1.37 | 2.91 (3.95) | 0.99 | 0.180 |
| `p4_obj_meanflow` | `realtime_1step` | `kotoba_whisper_v2_last` | 24.8M | **59.9** | 0.395 | 0.495 | 0.100 | 12.5% | 1.25 | 2.48 (3.72) | 0.96 | 0.246 |
| `p4_unified_dynchunk` | `studio_4step` | `kotoba_whisper_v2_last` | 24.8M | **19.8** | 0.019 | 0.095 | 0.076 | 89.9% | 1.26 | 1.76 (3.44) | 0.66 | 0.005 |
| `p4_unified_dynchunk` | `realtime_1step` | `kotoba_whisper_v2_last` | 24.8M | **26.6** | 0.101 | 0.152 | 0.051 | 78.2% | 1.26 | 1.62 (3.47) | 0.93 | 0.021 |
| `p4_unified_dynchunk` | `stream_42ms_4step` | `kotoba_whisper_v2_last` | 24.8M | **22.8** | 0.047 | 0.122 | 0.075 | 86.7% | 1.27 | 1.73 (3.48) | 0.76 | 0.007 |
| `p4_unified_dynchunk_rf` | `studio_4step` | `kotoba_whisper_v2_last` | 24.8M | **69.0** | 0.555 | 0.678 | 0.123 | 11.6% | 1.30 | 2.62 (3.78) | 0.99 | 0.166 |
| `p4_unified_dynchunk_rf` | `stream_42ms_4step` | `kotoba_whisper_v2_last` | 24.8M | **69.7** | 0.574 | 0.693 | 0.119 | 12.3% | 1.29 | 2.67 (3.77) | 0.99 | 0.131 |
