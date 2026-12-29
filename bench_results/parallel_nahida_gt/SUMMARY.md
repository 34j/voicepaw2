# Parallel Nahida Ground-Truth Forensic Autopsy & Overfit Ladder (27 Parallel Pairs)

## 1. Acoustic Ground-Truth Autopsy (All 27 Exact-Sentence Parallel Pairs)
- **Headphone Bleed Check:** Mean active-speech vs pre-lag SNR = **`+20.4 dB`** (clean mic capture!)
- **DTW Alignment & Phoneme Agreement:** Non-silence exact 46-class phoneme match = **`98.3%`** (`89.9%` all frames).
- **Exact Same-Sentence F0 Physics:**
  - Median pitch gap: Nahida is **`+15.86 st`** above your shadowing voice.
  - Pitch swing (p90−p10): Real Nahida **`9.04 st`** vs Your Shadowing **`7.79 st`** (ratio = **`1.16×`**).
  - Lung-air depletion F0 drop: Real Nahida **`-2.36 st/clip`** vs Your Shadowing **`-2.58 st/clip`**.
  - Instantaneous RMS→F0 slope: Real Nahida **`+0.022 st/dB`** vs Your Shadowing **`+0.108 st/dB`**.
- **Kotoba-v2 Content Gap (Cosine Sim to Real Nahida on Exact Aligned Frames):**
  - **Held-Out 7 Unseen Clips:** Raw `0.782` → +Global Shift `0.787` → +Phoneme Shift `0.790` → **Ridge `0.758`** → **Conv-MLP `0.827`** → LOCO Stitch `0.696`.
  - **Train 20 Clips (Overfit):** Raw `0.757` → **Ridge `0.916`** → **Conv-MLP `0.919`**.
- **F0 MAE vs Exact Ground-Truth Nahida F0 (Held-Out 7 Unseen Clips):** Median-Shift `2.98 st` → Lung-Air `3.08 st` → **Parallel Conv-MLP `2.96 st`**!

## 2. 9-Rung Ground-Truth Synthesis & Overfit Ladder (Unseen vs Overfit-Train)

| Rung / System | UNSEEN Sim Tgt (↑) | UNSEEN Anti-Male (↑) | UNSEEN CER % (↓) | OVERFIT Sim Tgt (↑) | OVERFIT Anti-Male (↑) | OVERFIT CER % (↓) | flat 1-4k (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `00_gt_real_nahida` | **0.647** | **+0.569** | **0.0%** | **0.459** | **+0.453** | **3.1%** | 0.085 |
| `01_oracle_vocoder_gt_mel` | **0.741** | **+0.666** | **0.0%** | **0.631** | **+0.582** | **3.1%** | 0.085 |
| `02_oracle_nahida_c_and_f0` | **0.708** | **+0.684** | **3.1%** | **0.779** | **+0.709** | **3.1%** | 0.085 |
| `03_probe_user_c_plus_oracle_f0` | **0.666** | **+0.586** | **6.2%** | **0.639** | **+0.498** | **11.5%** | 0.050 |
| `04_probe_oracle_c_plus_sculpted_f0` | **0.754** | **+0.667** | **3.1%** | **0.684** | **+0.615** | **3.1%** | 0.080 |
| `05_parallel_ridge_kotoba` | **0.700** | **+0.575** | **3.1%** | **0.640** | **+0.509** | **0.0%** | 0.065 |
| `06_parallel_convmlp_kotoba_and_f0` | **0.706** | **+0.650** | **0.0%** | **0.699** | **+0.516** | **3.1%** | 0.071 |
| `07_loco_franken_stitch_plus_mlp_f0` | **0.689** | **+0.543** | **0.0%** | **0.634** | **+0.454** | **3.1%** | 0.064 |
| `08_direct_parallel_uvit_overfit` | **0.797** | **+0.690** | **0.0%** | **0.722** | **+0.668** | **3.1%** | 0.092 |
