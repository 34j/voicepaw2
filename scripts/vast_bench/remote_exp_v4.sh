#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
mkdir -p /workspace/hf_cache /workspace/torch_cache /workspace/tmp /workspace/exp_v4_out/checkpoints /workspace/exp_v4_out/logs /workspace/data
export HF_HOME=/workspace/hf_cache
export TORCH_HOME=/workspace/torch_cache
export TMPDIR=/workspace/tmp
export PYTHONUNBUFFERED=1

if [ -f /workspace/.bench_env ]; then
  set -a
  # shellcheck disable=SC1091
  source /workspace/.bench_env
  set +a
fi

echo "=== [1/4] System Packages & UV Python 3.12 Environment ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv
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
  "torchfcpe" "resampy" "munch" "pyyaml"

# Ensure clean single onnxruntime-gpu wheel (avoid mixed onnxruntime + onnxruntime-gpu _pybind_state conflict!)
uv pip uninstall --python /workspace/.venv/bin/python onnxruntime onnxruntime-gpu 2>/dev/null || true
uv pip install --python /workspace/.venv/bin/python --no-deps "onnxruntime-gpu"

echo "=== [2/4] Single-Node Multi-GPU Hardware, Imports & HF Token Sanity Gate ==="
/workspace/.venv/bin/python -c '
import os, time, torch, transformers, pyworld, torchfcpe, speechmos, onnxruntime
import voicepaw2.data.genshin
import scripts.vast_bench.exp_v4
assert hasattr(onnxruntime, "InferenceSession"), "Broken onnxruntime!"
n = torch.cuda.device_count()
assert n >= 1 and torch.cuda.is_bf16_supported()
assert os.environ.get("HF_TOKEN"), "Missing HF_TOKEN!"
for i in range(n):
    t0 = time.perf_counter()
    a = torch.randn(4096, 4096, device=f"cuda:{i}", dtype=torch.bfloat16)
    for _ in range(10): b = a @ a
    torch.cuda.synchronize(i)
    print(f"GPU {i} OK: {torch.cuda.get_device_name(i)} | VRAM={torch.cuda.get_device_properties(i).total_memory/1e9:.1f}GB | 10x4k={((time.perf_counter()-t0)*1000):.1f}ms")
'

echo "=== [3/4] Arming Independent OS Dead-Man Switch (${DEADMAN_SECONDS:-18000}s) ==="
cat >/workspace/deadman_destroy.sh <<'EOF'
#!/usr/bin/env bash
set +e
sleep "${DEADMAN_SECONDS:-18000}"
echo "[DEADMAN] Hard cap reached at $(date -u +%FT%TZ)! Uploading ALL checkpoints & logs BEFORE destroying..."
export HF_HOME=/workspace/hf_cache
export PATH="/workspace/.venv/bin:$HOME/.local/bin:$PATH"
cd /workspace/voicepaw2
/workspace/.venv/bin/python -c '
from pathlib import Path
from scripts.vast_bench.common import hf_push_folder, hf_push_file
out = Path("/workspace/exp_v4_out")
if (out / "checkpoints").exists(): hf_push_folder(out / "checkpoints", "exp_v4/checkpoints")
if (out / "logs").exists(): hf_push_folder(out / "logs", "exp_v4/logs")
if (out / "SUMMARY.md").exists(): hf_push_file(out / "SUMMARY.md", "exp_v4/SUMMARY.md")
if (out / "gallery").exists(): hf_push_folder(out / "gallery", "exp_v4/gallery")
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

echo "=== [4/4] Launching Single-Node 2-GPU exp_v4 in tmux 'exp_v4' ==="
cat >/workspace/run_exp_v4.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/workspace/hf_cache
export TORCH_HOME=/workspace/torch_cache
export TMPDIR=/workspace/tmp
export PYTHONUNBUFFERED=1
export PATH="/workspace/.venv/bin:$HOME/.local/bin:$PATH"
set -a
source /workspace/.bench_env
set +a

OUT=/workspace/exp_v4_out
LOG=$OUT/logs
mkdir -p "$LOG"
PY=/workspace/.venv/bin/python
NGPUS=$(nvidia-smi -L | wc -l)
cd /workspace/voicepaw2

cleanup() {
  local rc=$?
  echo "[CLEANUP] exp_v4 exited with rc=${rc} at $(date -u +%FT%TZ). Syncing ALL checkpoints, logs & outputs to HF BEFORE destroy..." | tee -a "$LOG/master.log"
  $PY -c '
from pathlib import Path
from scripts.vast_bench.common import hf_push_folder, hf_push_file
out = Path("/workspace/exp_v4_out")
if (out / "checkpoints").exists(): hf_push_folder(out / "checkpoints", "exp_v4/checkpoints")
if (out / "logs").exists(): hf_push_folder(out / "logs", "exp_v4/logs")
if (out / "SUMMARY.md").exists(): hf_push_file(out / "SUMMARY.md", "exp_v4/SUMMARY.md")
if (out / "results.json").exists(): hf_push_file(out / "results.json", "exp_v4/results.json")
if (out / "gallery").exists(): hf_push_folder(out / "gallery", "exp_v4/gallery")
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

echo "=== STAGE -1: Restore Any Existing Checkpoints & Feature Cache from HF (<=15m Recomputable Limit) ===" | tee -a "$LOG/master.log"
$PY -c '
from pathlib import Path
from scripts.vast_bench.common import hf_pull_state
hf_pull_state(Path("/workspace/exp_v4_out"), prefix="exp_v4")
' 2>&1 | tee "$LOG/pull_state.log" || true

if [ ! -f "$OUT/meta.pt" ]; then
  if $PY -u -m scripts.vast_bench.exp_v4 --stage pull_cache --out-dir "$OUT" 2>&1 | tee "$LOG/pull_cache.log"; then
    echo "=== STAGE 0 SKIPPED: Restored full 97-speaker Kotoba-v2 cache from HF! ===" | tee -a "$LOG/master.log"
  else
    echo "=== STAGE 0a: Download ALL ~95 Major Japanese Genshin Characters (501-plus) ===" | tee -a "$LOG/master.log"
    $PY -u -m scripts.vast_bench.exp_v4 --stage prep_data --data-dir /workspace/data/exp_v4_genshin --out-dir "$OUT" --max-clips-default 750 2>&1 | tee "$LOG/prep_data.log"

    echo "=== STAGE 0b: ${NGPUS}-GPU Parallel Batched Feature Extraction ===" | tee -a "$LOG/master.log"
    PIDS=()
    for ((r=0; r<NGPUS; r++)); do
      CUDA_VISIBLE_DEVICES=$r $PY -u -m scripts.vast_bench.exp_v4 --stage extract_shard --out-dir "$OUT" --shard-rank "$r" --num-shards "$NGPUS" > "$LOG/extract_shard_${r}.log" 2>&1 &
      PIDS+=($!)
    done
    wait_all "${PIDS[@]}"

    echo "=== STAGE 0c: Merge Metadata ===" | tee -a "$LOG/master.log"
    $PY -u -m scripts.vast_bench.exp_v4 --stage merge_meta --out-dir "$OUT" --num-shards "$NGPUS" 2>&1 | tee "$LOG/merge_meta.log"
  fi
else
  echo "=== STAGE 0 SKIPPED: Local meta.pt & clips already present! ===" | tee -a "$LOG/master.log"
fi

SAVE_MIN="${SAVE_EVERY_MINUTES:-15}"
echo "=== STAGE 1: ${NGPUS}-GPU DDP MassiveBase-95spk-168M (22,000 steps, global bsz=$((32*NGPUS)), rolling HF ckpt every ${SAVE_MIN}m) ===" | tee -a "$LOG/master.log"
if [ "$NGPUS" -gt 1 ]; then
  /workspace/.venv/bin/torchrun --standalone --nproc_per_node="$NGPUS" \
    -m scripts.vast_bench.exp_v4 --stage train_base --out-dir "$OUT" --base-steps 22000 --batch-size 32 --save-every-minutes "$SAVE_MIN" 2>&1 | tee -a "$LOG/train_base.log"
else
  CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v4 --stage train_base --out-dir "$OUT" --base-steps 22000 --batch-size 32 --save-every-minutes "$SAVE_MIN" 2>&1 | tee -a "$LOG/train_base.log"
fi

echo "=== STAGE 2a: Parallel Specialists (Nahida on GPU 0, Furina on GPU 1) ===" | tee -a "$LOG/master.log"
if [ "$NGPUS" -gt 1 ]; then
  PIDS=()
  CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v4 --stage train_specialist --out-dir "$OUT" --target Nahida --spec-steps 5000 --batch-size 24 --save-every-minutes "$SAVE_MIN" > "$LOG/spec_nahida.log" 2>&1 &
  PIDS+=($!)
  CUDA_VISIBLE_DEVICES=1 $PY -u -m scripts.vast_bench.exp_v4 --stage train_specialist --out-dir "$OUT" --target Furina --spec-steps 5000 --batch-size 24 --save-every-minutes "$SAVE_MIN" > "$LOG/spec_furina.log" 2>&1 &
  PIDS+=($!)
  wait_all "${PIDS[@]}"
else
  CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v4 --stage train_specialist --out-dir "$OUT" --target Nahida --spec-steps 5000 --batch-size 24 --save-every-minutes "$SAVE_MIN" 2>&1 | tee -a "$LOG/spec_nahida.log"
  CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v4 --stage train_specialist --out-dir "$OUT" --target Furina --spec-steps 5000 --batch-size 24 --save-every-minutes "$SAVE_MIN" 2>&1 | tee -a "$LOG/spec_furina.log"
fi

echo "=== STAGE 2b+2c: Parallel LongCtx-F0-64fem + Reverse-Parallel 1-to-1 (Neuvillette & Childe) ===" | tee -a "$LOG/master.log"
if [ "$NGPUS" -gt 1 ]; then
  PIDS=()
  # GPU 0: Neuvillette Reverse-Parallel 1-to-1 -> Nahida & Furina
  CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v4 --stage train_revbt --out-dir "$OUT" --src-male Neuvillette --rev-steps 1500 --fwd-steps 3500 --n-synth-pairs 500 --save-every-minutes "$SAVE_MIN" > "$LOG/revbt_neuvillette.log" 2>&1 &
  PIDS+=($!)
  # GPU 1: LongCtx-F0-64fem -> then Childe Reverse-Parallel 1-to-1 -> Nahida & Furina
  (
    CUDA_VISIBLE_DEVICES=1 $PY -u -m scripts.vast_bench.exp_v4 --stage train_f0 --out-dir "$OUT" --f0-steps 10000 --save-every-minutes "$SAVE_MIN" > "$LOG/train_f0.log" 2>&1
    CUDA_VISIBLE_DEVICES=1 $PY -u -m scripts.vast_bench.exp_v4 --stage train_revbt --out-dir "$OUT" --src-male Childe --rev-steps 1500 --fwd-steps 3500 --n-synth-pairs 500 --save-every-minutes "$SAVE_MIN" > "$LOG/revbt_childe.log" 2>&1
  ) &
  PIDS+=($!)
  wait_all "${PIDS[@]}"
else
  CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v4 --stage train_f0 --out-dir "$OUT" --f0-steps 10000 --save-every-minutes "$SAVE_MIN" 2>&1 | tee -a "$LOG/train_f0.log"
  CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v4 --stage train_revbt --out-dir "$OUT" --src-male Neuvillette --rev-steps 1500 --fwd-steps 3500 --n-synth-pairs 500 --save-every-minutes "$SAVE_MIN" 2>&1 | tee -a "$LOG/revbt_neuvillette.log"
  CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v4 --stage train_revbt --out-dir "$OUT" --src-male Childe --rev-steps 1500 --fwd-steps 3500 --n-synth-pairs 500 --save-every-minutes "$SAVE_MIN" 2>&1 | tee -a "$LOG/revbt_childe.log"
fi

echo "=== STAGE 3: Full 4-Tab Synthesis, 4-Judge Scoring & Blind Web UI (with Target Reference Audio!) ===" | tee -a "$LOG/master.log"
CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v4 --stage eval --out-dir "$OUT" 2>&1 | tee "$LOG/eval.log"

echo "=== ALL EXP_V4 STAGES COMPLETED SUCCESSFULLY AT $(date -u +%FT%TZ) ===" | tee -a "$LOG/master.log"
EOF
chmod +x /workspace/run_exp_v4.sh
tmux kill-session -t exp_v4 2>/dev/null || true
tmux new-session -d -s exp_v4 "/workspace/run_exp_v4.sh"
sleep 3
tmux ls
echo "SINGLE-NODE EXP_V4 LAUNCHED SUCCESSFULLY!"
