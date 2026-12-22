#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
mkdir -p /workspace/hf_cache /workspace/torch_cache /workspace/tmp /workspace/exp_v6_out/checkpoints /workspace/exp_v6_out/logs /workspace/exp_v4_ckpts
export HF_HOME=/workspace/hf_cache
export TORCH_HOME=/workspace/torch_cache
export TMPDIR=/workspace/tmp
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

if [ -f /workspace/.bench_env ]; then
  set -a
  # shellcheck disable=SC1091
  source /workspace/.bench_env
  set +a
fi

echo "=== [1/4] System Packages & UV Python 3.12 Environment ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
df -h /workspace
nproc

apt-get update -qq
apt-get install -y -qq --no-install-recommends git tmux curl ca-certificates libsndfile1 ffmpeg >/dev/null
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

cd /workspace/voicepaw2
if [ ! -d /workspace/.venv ]; then
  uv venv --python 3.12 /workspace/.venv
fi
export VIRTUAL_ENV=/workspace/.venv
export PATH="/workspace/.venv/bin:$PATH"

uv pip install --python /workspace/.venv/bin/python \
  --index-url https://download.pytorch.org/whl/cu124 \
  "torch>=2.6" "torchaudio>=2.6"

uv pip install --python /workspace/.venv/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  --index-strategy unsafe-best-match \
  -e ".[full]" \
  "transformers>=5.0" "einops" "pyworld-prebuilt" \
  "torchfcpe" "resampy" "munch" "pyyaml" "scikit-learn" \
  "safetensors>=0.4" "pyopenjtalk-plus"

# Clean single onnxruntime-gpu wheel (prevents mixed onnxruntime _pybind_state ImportError!)
uv pip uninstall --python /workspace/.venv/bin/python onnxruntime onnxruntime-gpu 2>/dev/null || true
uv pip install --python /workspace/.venv/bin/python --no-deps "onnxruntime-gpu"

echo "=== [2/4] 4-GPU Hardware, Clean ORT, SafeTensors, PyOpenJTalk & ForcedAlign Sanity Gate ==="
/workspace/.venv/bin/python -c '
import os, torch, torchaudio, transformers, pyworld, torchfcpe, speechmos, onnxruntime, safetensors, pyopenjtalk
import scripts.vast_bench.exp_v6
assert torch.cuda.device_count() >= 1 and torch.cuda.is_bf16_supported()
assert hasattr(onnxruntime, "InferenceSession"), "Broken onnxruntime!"
assert hasattr(torchaudio.functional, "forced_align"), "Missing torchaudio.functional.forced_align!"
assert os.environ.get("HF_TOKEN"), "Missing HF_TOKEN!"
g = pyopenjtalk.g2p("ニューイングランド風は牛乳をベースとした", kana=False)
assert len(g.split()) > 10, f"Bad G2P: {g}"
print(f"SANITY OK: {torch.cuda.device_count()} GPUs | ORT {onnxruntime.__version__} | safetensors {safetensors.__version__} | g2p={g[:40]}...")
'

echo "=== [3/4] Arming Independent OS Dead-Man Switch (${DEADMAN_SECONDS:-12600}s = 3.5h) ==="
cat >/workspace/deadman_destroy.sh <<'EOF'
#!/usr/bin/env bash
set +e
sleep "${DEADMAN_SECONDS:-12600}"
echo "[DEADMAN] Hard cap reached at $(date -u +%FT%TZ)! Uploading ALL safe checkpoints & logs BEFORE destroying..."
export HF_HOME=/workspace/hf_cache
export PATH="/workspace/.venv/bin:$HOME/.local/bin:$PATH"
cd /workspace/voicepaw2
/workspace/.venv/bin/python -c '
from pathlib import Path
from scripts.vast_bench.common import hf_push_folder, hf_push_file
out = Path("/workspace/exp_v6_out")
if (out / "checkpoints").exists(): hf_push_folder(out / "checkpoints", "exp_v6/checkpoints")
if (out / "logs").exists(): hf_push_folder(out / "logs", "exp_v6/logs")
if (out / "SUMMARY.md").exists(): hf_push_file(out / "SUMMARY.md", "exp_v6/SUMMARY.md")
if (out / "results.json").exists(): hf_push_file(out / "results.json", "exp_v6/results.json")
if (out / "gallery").exists(): hf_push_folder(out / "gallery", "exp_v6/gallery")
' || true
if [ -n "${VAST_INSTANCE_ID:-}" ] && [ -n "${VAST_DESTROY_KEY:-}" ]; then
  curl -sS -X DELETE "https://console.vast.ai/api/v0/instances/${VAST_INSTANCE_ID}/" \
    -H "Authorization: Bearer ${VAST_DESTROY_KEY}" \
    -H "Accept: application/json" || true
fi
EOF
chmod +x /workspace/deadman_destroy.sh
tmux kill-session -t deadman 2>/dev/null || true
tmux new-session -d -s deadman "set -a; source /workspace/.bench_env; set +a; exec /workspace/deadman_destroy.sh >> /workspace/deadman.log 2>&1"

echo "=== [4/4] Launching 4-GPU Option-B exp_v6 in tmux 'exp_v6' ==="
cat >/workspace/run_exp_v6.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/workspace/hf_cache
export TORCH_HOME=/workspace/torch_cache
export TMPDIR=/workspace/tmp
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PATH="/workspace/.venv/bin:$HOME/.local/bin:$PATH"
set -a
source /workspace/.bench_env
set +a

OUT=/workspace/exp_v6_out
V4=/workspace/exp_v4_ckpts
LOG=$OUT/logs
mkdir -p "$LOG" "$V4"
PY=/workspace/.venv/bin/python
TORCHRUN=/workspace/.venv/bin/torchrun
NGPUS=$(nvidia-smi -L | wc -l)
SAVE_MIN="${SAVE_EVERY_MINUTES:-12}"
cd /workspace/voicepaw2

cleanup() {
  local rc=$?
  echo "[CLEANUP] exp_v6 exited with rc=${rc} at $(date -u +%FT%TZ). Syncing ALL safe checkpoints, logs & outputs to HF BEFORE destroy..." | tee -a "$LOG/master.log"
  $PY -c '
from pathlib import Path
from scripts.vast_bench.common import hf_push_folder, hf_push_file
out = Path("/workspace/exp_v6_out")
if (out / "checkpoints").exists(): hf_push_folder(out / "checkpoints", "exp_v6/checkpoints")
if (out / "logs").exists(): hf_push_folder(out / "logs", "exp_v6/logs")
if (out / "SUMMARY.md").exists(): hf_push_file(out / "SUMMARY.md", "exp_v6/SUMMARY.md")
if (out / "results.json").exists(): hf_push_file(out / "results.json", "exp_v6/results.json")
if (out / "gallery").exists(): hf_push_folder(out / "gallery", "exp_v6/gallery")
' >> "$LOG/master.log" 2>&1 || true
  if [ -n "${VAST_INSTANCE_ID:-}" ] && [ -n "${VAST_DESTROY_KEY:-}" ]; then
    echo "[CLEANUP] Self-destroying Vast instance ${VAST_INSTANCE_ID}..." | tee -a "$LOG/master.log"
    curl -sS -X DELETE "https://console.vast.ai/api/v0/instances/${VAST_INSTANCE_ID}/" \
      -H "Authorization: Bearer ${VAST_DESTROY_KEY}" \
      -H "Accept: application/json" || true
  fi
}
trap cleanup EXIT

wait_all() {
  local fail=0
  for pid in "$@"; do
    if ! wait "$pid"; then
      echo "[ERROR] Worker PID $pid failed!" | tee -a "$LOG/master.log"
      fail=1
    fi
  done
  return $fail
}

echo "=== STAGE 0a: Parallel Pull (69GB Kotoba Cache + exp_v4 Warm-Start + exp_v6 Resume + 34j 2023/2026 Prep) ===" | tee -a "$LOG/master.log"
PIDS=()
$PY -c '
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download
from scripts.vast_bench.common import DEFAULT_HF_REPO, hf_token
tok = hf_token()
dst = Path("/workspace/exp_v4_ckpts")
for fn in ("massive_base_95spk.pt", "nahida_specialist_168m.pt", "furina_specialist_168m.pt"):
    p = hf_hub_download(DEFAULT_HF_REPO, f"exp_v4/checkpoints/{fn}", repo_type="model", token=tok)
    shutil.copy2(p, dst / fn)
    print("Pulled", fn)
' > "$LOG/pull_v4.log" 2>&1 &
PIDS+=($!)

$PY -c '
from pathlib import Path
from scripts.vast_bench.common import hf_pull_state
hf_pull_state(Path("/workspace/exp_v6_out"), prefix="exp_v6")
' > "$LOG/pull_v6.log" 2>&1 &
PIDS+=($!)

$PY -u -m scripts.vast_bench.exp_v6 --stage pull_cache --out-dir "$OUT" > "$LOG/pull_cache.log" 2>&1 &
PIDS+=($!)

CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v6 --stage prep_users --out-dir "$OUT" > "$LOG/prep_users.log" 2>&1 &
PIDS+=($!)
wait_all "${PIDS[@]}"

echo "=== STAGE 0b: Japanese G2P + CTC Aligner + 58k Viterbi Forced Alignment + <breath> Auto-Label ===" | tee -a "$LOG/master.log"
CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v6 --stage align_phonemes --out-dir "$OUT" --ctc-steps 1500 > "$LOG/align_phonemes.log" 2>&1

echo "=== STAGE 1a: 4-GPU DDP Speaker-Free 46-Class Phoneme+Breath Frontend (E_phon, 6k steps) ===" | tee -a "$LOG/master.log"
$TORCHRUN --standalone --nproc_per_node="$NGPUS" --master_port=29601 \
  -m scripts.vast_bench.exp_v6 --stage train_ephon --out-dir "$OUT" \
  --ephon-steps 6000 --batch-size 32 --save-every-minutes "$SAVE_MIN" > "$LOG/train_ephon.log" 2>&1

echo "=== STAGE 1b: 3-GPU Parallel Decoupled 1-to-1 Source LoRAs (34j_2023 | 34j_2026 | 34j_joint DTW) ===" | tee -a "$LOG/master.log"
PIDS=()
CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v6 --stage train_source_lora --out-dir "$OUT" --lora-mode 34j_2023 --lora-steps 800 > "$LOG/lora_2023.log" 2>&1 &
PIDS+=($!)
CUDA_VISIBLE_DEVICES=$((1 % NGPUS)) $PY -u -m scripts.vast_bench.exp_v6 --stage train_source_lora --out-dir "$OUT" --lora-mode 34j_2026 --lora-steps 800 > "$LOG/lora_2026.log" 2>&1 &
PIDS+=($!)
CUDA_VISIBLE_DEVICES=$((2 % NGPUS)) $PY -u -m scripts.vast_bench.exp_v6 --stage train_source_lora --out-dir "$OUT" --lora-mode 34j_joint --lora-steps 1000 > "$LOG/lora_joint.log" 2>&1 &
PIDS+=($!)
wait_all "${PIDS[@]}"

echo "=== STAGE 2a: Dual 2-GPU DDP Converged Bases (25k Pure-p_tilde on GPU 0,1 || 25k p_tilde+4bit-FSQ on GPU 2,3) ===" | tee -a "$LOG/master.log"
PIDS=()
CUDA_VISIBLE_DEVICES=0,1 $TORCHRUN --standalone --nproc_per_node=2 --master_port=29611 \
  -m scripts.vast_bench.exp_v6 --stage train_phon_vc --out-dir "$OUT" --v4-ckpt-dir "$V4" \
  --run-name pure_phon_base --vc-steps 25000 --batch-size 32 --lr 2.5e-4 \
  --save-every-minutes "$SAVE_MIN" > "$LOG/train_pure_base.log" 2>&1 &
PIDS+=($!)

CUDA_VISIBLE_DEVICES=2,3 $TORCHRUN --standalone --nproc_per_node=2 --master_port=29612 \
  -m scripts.vast_bench.exp_v6 --stage train_phon_vc --out-dir "$OUT" --v4-ckpt-dir "$V4" \
  --run-name phon_fsq4_base --use-fsq4 --vc-steps 25000 --batch-size 32 --lr 2.5e-4 \
  --save-every-minutes "$SAVE_MIN" > "$LOG/train_fsq4_base.log" 2>&1 &
PIDS+=($!)
wait_all "${PIDS[@]}"

echo "=== STAGE 2b: 4-GPU Parallel WordAccentFlowF0-v2 (20k) + 6 Real-Clip Specialists (Nahida/Furina/Klee/Navia) ===" | tee -a "$LOG/master.log"
PIDS=()
# GPU 0: Speaker-Free Breath-Group WordAccentFlowF0 v2 (20k steps)
CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v6 --stage train_flow_f0_v2 --out-dir "$OUT" \
  --f0-steps 20000 --save-every-minutes "$SAVE_MIN" > "$LOG/train_flow_f0_v2.log" 2>&1 &
PIDS+=($!)

# GPU 1: 100% Real-Clip Pure-Phoneme Specialists (Nahida -> Klee, 5k steps each)
(
  CUDA_VISIBLE_DEVICES=1 $PY -u -m scripts.vast_bench.exp_v6 --stage train_phon_vc --out-dir "$OUT" \
    --run-name pure_phon_spec_nahida --target-only Nahida --init-safe-base "$OUT/checkpoints/pure_phon_base" \
    --vc-steps 5000 --batch-size 24 --lr 1.0e-4 --save-every-minutes "$SAVE_MIN"
  CUDA_VISIBLE_DEVICES=1 $PY -u -m scripts.vast_bench.exp_v6 --stage train_phon_vc --out-dir "$OUT" \
    --run-name pure_phon_spec_klee --target-only Klee --init-safe-base "$OUT/checkpoints/pure_phon_base" \
    --vc-steps 5000 --batch-size 24 --lr 1.0e-4 --save-every-minutes "$SAVE_MIN"
) > "$LOG/spec_gpu1.log" 2>&1 &
PIDS+=($!)

# GPU 2: 100% Real-Clip Pure-Phoneme Specialists (Furina -> Navia, 5k steps each)
(
  CUDA_VISIBLE_DEVICES=2 $PY -u -m scripts.vast_bench.exp_v6 --stage train_phon_vc --out-dir "$OUT" \
    --run-name pure_phon_spec_furina --target-only Furina --init-safe-base "$OUT/checkpoints/pure_phon_base" \
    --vc-steps 5000 --batch-size 24 --lr 1.0e-4 --save-every-minutes "$SAVE_MIN"
  CUDA_VISIBLE_DEVICES=2 $PY -u -m scripts.vast_bench.exp_v6 --stage train_phon_vc --out-dir "$OUT" \
    --run-name pure_phon_spec_navia --target-only Navia --init-safe-base "$OUT/checkpoints/pure_phon_base" \
    --vc-steps 5000 --batch-size 24 --lr 1.0e-4 --save-every-minutes "$SAVE_MIN"
) > "$LOG/spec_gpu2.log" 2>&1 &
PIDS+=($!)

# GPU 3: 100% Real-Clip Phon+4bitFSQ Specialists (Nahida -> Furina, 5k steps each)
(
  CUDA_VISIBLE_DEVICES=3 $PY -u -m scripts.vast_bench.exp_v6 --stage train_phon_vc --out-dir "$OUT" \
    --run-name phon_fsq4_spec_nahida --use-fsq4 --target-only Nahida --init-safe-base "$OUT/checkpoints/phon_fsq4_base" \
    --vc-steps 5000 --batch-size 24 --lr 1.0e-4 --save-every-minutes "$SAVE_MIN"
  CUDA_VISIBLE_DEVICES=3 $PY -u -m scripts.vast_bench.exp_v6 --stage train_phon_vc --out-dir "$OUT" \
    --run-name phon_fsq4_spec_furina --use-fsq4 --target-only Furina --init-safe-base "$OUT/checkpoints/phon_fsq4_base" \
    --vc-steps 5000 --batch-size 24 --lr 1.0e-4 --save-every-minutes "$SAVE_MIN"
) > "$LOG/spec_gpu3.log" 2>&1 &
PIDS+=($!)
wait_all "${PIDS[@]}"

echo "=== STAGE 3: 4-Tab Synthesis + Urhythmic + <breath> Toggle + FourJudgeEvaluator + Blind Web UI ===" | tee -a "$LOG/master.log"
CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v6 --stage eval --out-dir "$OUT" --v4-ckpt-dir "$V4" 2>&1 | tee "$LOG/eval.log"

echo "=== ALL EXP_V6 STAGES COMPLETED SUCCESSFULLY AT $(date -u +%FT%TZ) ===" | tee -a "$LOG/master.log"
EOF
chmod +x /workspace/run_exp_v6.sh
tmux kill-session -t exp_v6 2>/dev/null || true
tmux new-session -d -s exp_v6 "/workspace/run_exp_v6.sh"
sleep 3
tmux ls
echo "4-GPU EXP_V6 OPTION-B LAUNCHED SUCCESSFULLY!"
