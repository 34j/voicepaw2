#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
mkdir -p /workspace/hf_cache /workspace/torch_cache /workspace/tmp /workspace/exp_v5_out/checkpoints /workspace/exp_v5_out/logs /workspace/exp_v4_ckpts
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
  "torchfcpe" "resampy" "munch" "pyyaml" "scikit-learn"

# Clean single onnxruntime-gpu wheel (prevents mixed onnxruntime _pybind_state ImportError!)
uv pip uninstall --python /workspace/.venv/bin/python onnxruntime onnxruntime-gpu 2>/dev/null || true
uv pip install --python /workspace/.venv/bin/python --no-deps "onnxruntime-gpu"

echo "=== [2/4] 4-GPU Hardware, Clean ORT & HF Token Sanity Gate ==="
/workspace/.venv/bin/python -c '
import os, torch, transformers, pyworld, torchfcpe, speechmos, onnxruntime, sklearn
import scripts.vast_bench.exp_v5
assert torch.cuda.device_count() >= 1 and torch.cuda.is_bf16_supported()
assert hasattr(onnxruntime, "InferenceSession"), "Broken onnxruntime!"
assert os.environ.get("HF_TOKEN"), "Missing HF_TOKEN!"
print(f"SANITY OK: {torch.cuda.device_count()} GPUs | ORT {onnxruntime.__version__} | sklearn {sklearn.__version__}")
'

echo "=== [3/4] Arming Independent OS Dead-Man Switch (${DEADMAN_SECONDS:-3300}s) ==="
cat >/workspace/deadman_destroy.sh <<'EOF'
#!/usr/bin/env bash
set +e
sleep "${DEADMAN_SECONDS:-3300}"
echo "[DEADMAN] Hard cap reached at $(date -u +%FT%TZ)! Uploading ALL checkpoints & logs BEFORE destroying..."
export HF_HOME=/workspace/hf_cache
export PATH="/workspace/.venv/bin:$HOME/.local/bin:$PATH"
cd /workspace/voicepaw2
/workspace/.venv/bin/python -c '
from pathlib import Path
from scripts.vast_bench.common import hf_push_folder, hf_push_file
out = Path("/workspace/exp_v5_out")
if (out / "checkpoints").exists(): hf_push_folder(out / "checkpoints", "exp_v5/checkpoints")
if (out / "logs").exists(): hf_push_folder(out / "logs", "exp_v5/logs")
if (out / "SUMMARY.md").exists(): hf_push_file(out / "SUMMARY.md", "exp_v5/SUMMARY.md")
if (out / "results.json").exists(): hf_push_file(out / "results.json", "exp_v5/results.json")
if (out / "gallery").exists(): hf_push_folder(out / "gallery", "exp_v5/gallery")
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

echo "=== [4/4] Launching 4-GPU Parallel exp_v5 in tmux 'exp_v5' ==="
cat >/workspace/run_exp_v5.sh <<'EOF'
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

OUT=/workspace/exp_v5_out
V4=/workspace/exp_v4_ckpts
LOG=$OUT/logs
mkdir -p "$LOG" "$V4"
PY=/workspace/.venv/bin/python
NGPUS=$(nvidia-smi -L | wc -l)
SAVE_MIN="${SAVE_EVERY_MINUTES:-12}"
cd /workspace/voicepaw2

cleanup() {
  local rc=$?
  echo "[CLEANUP] exp_v5 exited with rc=${rc} at $(date -u +%FT%TZ). Syncing ALL checkpoints, logs & outputs to HF BEFORE destroy..." | tee -a "$LOG/master.log"
  $PY -c '
from pathlib import Path
from scripts.vast_bench.common import hf_push_folder, hf_push_file
out = Path("/workspace/exp_v5_out")
if (out / "checkpoints").exists(): hf_push_folder(out / "checkpoints", "exp_v5/checkpoints")
if (out / "logs").exists(): hf_push_folder(out / "logs", "exp_v5/logs")
if (out / "SUMMARY.md").exists(): hf_push_file(out / "SUMMARY.md", "exp_v5/SUMMARY.md")
if (out / "results.json").exists(): hf_push_file(out / "results.json", "exp_v5/results.json")
if (out / "gallery").exists(): hf_push_folder(out / "gallery", "exp_v5/gallery")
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

echo "=== STAGE 0: Parallel Pull (69GB Kotoba Cache + exp_v4 Base Checkpoints + 34j 2023/2026 Prep) ===" | tee -a "$LOG/master.log"
PIDS=()
# Pull exp_v4 base + specialists from HF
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

# Pull any existing exp_v5 checkpoints (crash recovery)
$PY -c '
from pathlib import Path
from scripts.vast_bench.common import hf_pull_state
hf_pull_state(Path("/workspace/exp_v5_out"), prefix="exp_v5")
' > "$LOG/pull_v5.log" 2>&1 &
PIDS+=($!)

# Pull 69GB 97-speaker Kotoba-v2 cache
$PY -u -m scripts.vast_bench.exp_v5 --stage pull_cache --out-dir "$OUT" > "$LOG/pull_cache.log" 2>&1 &
PIDS+=($!)

# Simultaneously download, normalize (75Hz HPF + -20dBFS RMS), & extract 34j_2023 + 34j_2026 on GPU 0!
CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v5 --stage prep_users --out-dir "$OUT" > "$LOG/prep_users.log" 2>&1 &
PIDS+=($!)

wait_all "${PIDS[@]}"

echo "=== STAGE 1: 4-GPU Parallel Novel Abstraction Training (FSQ-1000 | KMeans-256 | WordAccentFlowF0 | RevBT Pairs) ===" | tee -a "$LOG/master.log"
PIDS=()
CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v5 --stage train_fsq --out-dir "$OUT" --v4-ckpt-dir "$V4" --base-steps 4000 --batch-size 24 --save-every-minutes "$SAVE_MIN" > "$LOG/train_fsq.log" 2>&1 &
PIDS+=($!)
CUDA_VISIBLE_DEVICES=$((1 % NGPUS)) $PY -u -m scripts.vast_bench.exp_v5 --stage train_kmeans --out-dir "$OUT" --v4-ckpt-dir "$V4" --base-steps 4000 --batch-size 24 --save-every-minutes "$SAVE_MIN" > "$LOG/train_kmeans.log" 2>&1 &
PIDS+=($!)
CUDA_VISIBLE_DEVICES=$((2 % NGPUS)) $PY -u -m scripts.vast_bench.exp_v5 --stage train_flow_f0 --out-dir "$OUT" --f0-steps 6000 --save-every-minutes "$SAVE_MIN" > "$LOG/train_flow_f0.log" 2>&1 &
PIDS+=($!)
CUDA_VISIBLE_DEVICES=$((3 % NGPUS)) $PY -u -m scripts.vast_bench.exp_v5 --stage synth_user_pairs --out-dir "$OUT" --v4-ckpt-dir "$V4" --rev-steps 800 --n-synth-pairs 180 > "$LOG/synth_user_pairs.log" 2>&1 &
PIDS+=($!)
wait_all "${PIDS[@]}"

echo "=== STAGE 2: 4-GPU Parallel Discrete 1-to-1 Specialization (34j_2023 & 34j_2026 x FSQ-1000 & KMeans-256) ===" | tee -a "$LOG/master.log"
PIDS=()
CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v5 --stage train_1to1 --out-dir "$OUT" --bottleneck fsq_25hz --user-spk 34j_2023 --fwd-steps 1500 > "$LOG/1to1_fsq_2023.log" 2>&1 &
PIDS+=($!)
CUDA_VISIBLE_DEVICES=$((1 % NGPUS)) $PY -u -m scripts.vast_bench.exp_v5 --stage train_1to1 --out-dir "$OUT" --bottleneck fsq_25hz --user-spk 34j_2026 --fwd-steps 1500 > "$LOG/1to1_fsq_2026.log" 2>&1 &
PIDS+=($!)
CUDA_VISIBLE_DEVICES=$((2 % NGPUS)) $PY -u -m scripts.vast_bench.exp_v5 --stage train_1to1 --out-dir "$OUT" --bottleneck kmeans_256 --user-spk 34j_2023 --fwd-steps 1500 > "$LOG/1to1_km_2023.log" 2>&1 &
PIDS+=($!)
CUDA_VISIBLE_DEVICES=$((3 % NGPUS)) $PY -u -m scripts.vast_bench.exp_v5 --stage train_1to1 --out-dir "$OUT" --bottleneck kmeans_256 --user-spk 34j_2026 --fwd-steps 1500 > "$LOG/1to1_km_2026.log" 2>&1 &
PIDS+=($!)
wait_all "${PIDS[@]}"

echo "=== STAGE 3: 4-Tab Synthesis + 2-Pass Purification + FourJudgeEvaluator + Blind Web UI ===" | tee -a "$LOG/master.log"
CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v5 --stage eval --out-dir "$OUT" --v4-ckpt-dir "$V4" 2>&1 | tee "$LOG/eval.log"

echo "=== ALL EXP_V5 STAGES COMPLETED SUCCESSFULLY AT $(date -u +%FT%TZ) ===" | tee -a "$LOG/master.log"
EOF
chmod +x /workspace/run_exp_v5.sh
tmux kill-session -t exp_v5 2>/dev/null || true
tmux new-session -d -s exp_v5 "/workspace/run_exp_v5.sh"
sleep 3
tmux ls
echo "4-GPU EXP_V5 LAUNCHED SUCCESSFULLY!"
