#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
mkdir -p /workspace/hf_cache /workspace/torch_cache /workspace/tmp /workspace/qgate_v2_out/logs /workspace/data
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
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
df -h /workspace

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
  "transformers>=5.0" "einops" "onnxruntime-gpu" "pyworld-prebuilt" \
  "torchfcpe" "resampy" "pyarrow" "munch" "pyyaml"

echo "=== [2/4] 5-GPU Hardware Sanity Gate ==="
/workspace/.venv/bin/python -c '
import time, torch, transformers, pyworld, torchfcpe, speechmos, pyarrow
n = torch.cuda.device_count()
assert n >= 5, f"Need >=5 GPUs, got {n}"
for i in range(5):
    t0 = time.perf_counter()
    a = torch.randn(4096, 4096, device=f"cuda:{i}", dtype=torch.bfloat16)
    for _ in range(10): b = a @ a
    torch.cuda.synchronize(i)
    print(f"GPU {i} OK: {torch.cuda.get_device_name(i)} | VRAM={torch.cuda.get_device_properties(i).total_memory/1e9:.1f}GB | 10x4k={((time.perf_counter()-t0)*1000):.1f}ms")
'

echo "=== [3/4] Arming Independent OS Dead-Man Switch (${DEADMAN_SECONDS:-4500}s) ==="
cat >/workspace/deadman_destroy.sh <<'EOF'
#!/usr/bin/env bash
set +e
sleep "${DEADMAN_SECONDS:-4500}"
echo "[DEADMAN] Hard cap reached at $(date -u +%FT%TZ)! Uploading logs & wavs before destroying..."
export HF_HOME=/workspace/hf_cache
export PATH="/workspace/.venv/bin:$HOME/.local/bin:$PATH"
cd /workspace/voicepaw2
/workspace/.venv/bin/python -c '
from pathlib import Path
from scripts.vast_bench.common import hf_push_folder, hf_push_file
out = Path("/workspace/qgate_v2_out")
if (out / "logs").exists(): hf_push_folder(out / "logs", "qgate_v2/logs")
if (out / "SUMMARY.md").exists(): hf_push_file(out / "SUMMARY.md", "qgate_v2/SUMMARY.md")
if (out / "gallery").exists(): hf_push_folder(out / "gallery", "qgate_v2/gallery")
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

echo "=== [4/4] Launching 5-GPU Parallel qgate_v2 in tmux 'qgate_v2' ==="
cat >/workspace/run_qgate_v2_mgpu.sh <<'EOF'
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

OUT=/workspace/qgate_v2_out
LOGDIR=$OUT/logs
mkdir -p "$LOGDIR"
PY=/workspace/.venv/bin/python
cd /workspace/voicepaw2

cleanup() {
  local rc=$?
  echo "[CLEANUP] Pipeline exited with rc=${rc} at $(date -u +%FT%TZ). Pushing logs & artifacts to HF BEFORE destroy..." | tee -a "$LOGDIR/master.log"
  $PY -c '
from pathlib import Path
from scripts.vast_bench.common import hf_push_folder, hf_push_file
out = Path("/workspace/qgate_v2_out")
if (out / "logs").exists(): hf_push_folder(out / "logs", "qgate_v2/logs")
if (out / "SUMMARY.md").exists(): hf_push_file(out / "SUMMARY.md", "qgate_v2/SUMMARY.md")
if (out / "results.json").exists(): hf_push_file(out / "results.json", "qgate_v2/results.json")
if (out / "gallery").exists(): hf_push_folder(out / "gallery", "qgate_v2/gallery")
' >> "$LOGDIR/master.log" 2>&1 || true
  if [ -n "${VAST_INSTANCE_ID:-}" ] && [ -n "${VAST_DESTROY_KEY:-}" ]; then
    echo "[CLEANUP] Self-destroying Vast instance ${VAST_INSTANCE_ID}..." | tee -a "$LOGDIR/master.log"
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
      echo "[ERROR] Worker PID $pid failed!" | tee -a "$LOGDIR/master.log"
      fail=1
    fi
  done
  return $fail
}

echo "=== STAGE 1a: Download Genshin JA + CSS10 Tokyo Narration ===" | tee -a "$LOGDIR/master.log"
CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.qgate_v2 --stage prep_data --data-dir /workspace/data/qgate_ja --out-dir "$OUT" 2>&1 | tee "$LOGDIR/prep_data.log"

echo "=== STAGE 1b: 5-GPU Parallel Base Feature Extraction ===" | tee -a "$LOGDIR/master.log"
PIDS=()
for r in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=$r $PY -u -m scripts.vast_bench.qgate_v2 --stage prep_shard --out-dir "$OUT" --shard-rank "$r" --num-shards 5 > "$LOGDIR/prep_shard_${r}.log" 2>&1 &
  PIDS+=($!)
done
wait_all "${PIDS[@]}"

echo "=== STAGE 1c: Merge Base Cache + Tier 0 GT ===" | tee -a "$LOGDIR/master.log"
CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.qgate_v2 --stage prep_merge --out-dir "$OUT" --num-shards 5 2>&1 | tee "$LOGDIR/prep_merge.log"

echo "=== STAGE 2: Overlapped StrongAnimeProsody (GPU 0) + 4 Encoder Extractions (GPUs 1-4) ===" | tee -a "$LOGDIR/master.log"
PIDS=()
CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.qgate_v2 --stage prosody --out-dir "$OUT" --f0-steps 10000 --hf-prefix qgate_v2 > "$LOGDIR/prosody.log" 2>&1 &
PIDS+=($!)
CUDA_VISIBLE_DEVICES=1 $PY -u -m scripts.vast_bench.qgate_v2 --stage extract --out-dir "$OUT" --encoder kotoba_whisper_v2_last > "$LOGDIR/extract_kotoba.log" 2>&1 &
PIDS+=($!)
CUDA_VISIBLE_DEVICES=2 $PY -u -m scripts.vast_bench.qgate_v2 --stage extract --out-dir "$OUT" --encoder beatrice_v4_last_ctc > "$LOGDIR/extract_beatrice_last_ctc.log" 2>&1 &
PIDS+=($!)
CUDA_VISIBLE_DEVICES=3 $PY -u -m scripts.vast_bench.qgate_v2 --stage extract --out-dir "$OUT" --encoder omniasr_ctc_1b_last > "$LOGDIR/extract_omniasr.log" 2>&1 &
PIDS+=($!)
CUDA_VISIBLE_DEVICES=4 $PY -u -m scripts.vast_bench.qgate_v2 --stage extract --out-dir "$OUT" --encoder hubert_xlarge_ll60k_last > "$LOGDIR/extract_hubert_xl.log" 2>&1 &
PIDS+=($!)
wait_all "${PIDS[@]}"
grep "Prosody Verification" "$LOGDIR/prosody.log" | tee -a "$LOGDIR/master.log" || true

echo "=== STAGE 3: 5-GPU Simultaneous Training (20,000 steps each) + Per-Encoder HF WAV Push ===" | tee -a "$LOGDIR/master.log"
PIDS=()
CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.qgate_v2 --stage train_one --out-dir "$OUT" --encoder kotoba_whisper_v2_last --steps 20000 --is-prosody-anchor --hf-prefix qgate_v2 > "$LOGDIR/train_kotoba.log" 2>&1 &
PIDS+=($!)
CUDA_VISIBLE_DEVICES=1 $PY -u -m scripts.vast_bench.qgate_v2 --stage train_one --out-dir "$OUT" --encoder beatrice_v4_last_ctc --steps 20000 --hf-prefix qgate_v2 > "$LOGDIR/train_beatrice_last_ctc.log" 2>&1 &
PIDS+=($!)
CUDA_VISIBLE_DEVICES=2 $PY -u -m scripts.vast_bench.qgate_v2 --stage train_one --out-dir "$OUT" --encoder beatrice_v4_ctc_logits --steps 20000 --hf-prefix qgate_v2 > "$LOGDIR/train_beatrice_ctc.log" 2>&1 &
PIDS+=($!)
CUDA_VISIBLE_DEVICES=3 $PY -u -m scripts.vast_bench.qgate_v2 --stage train_one --out-dir "$OUT" --encoder omniasr_ctc_1b_last --steps 20000 --hf-prefix qgate_v2 > "$LOGDIR/train_omniasr.log" 2>&1 &
PIDS+=($!)
CUDA_VISIBLE_DEVICES=4 $PY -u -m scripts.vast_bench.qgate_v2 --stage train_one --out-dir "$OUT" --encoder hubert_xlarge_ll60k_last --steps 20000 --hf-prefix qgate_v2 > "$LOGDIR/train_hubert_xl.log" 2>&1 &
PIDS+=($!)
wait_all "${PIDS[@]}"

echo "=== STAGE 4: 5-GPU Parallel 4-Judge Scoring + Finalize + HF Push ===" | tee -a "$LOGDIR/master.log"
PIDS=()
for r in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=$r $PY -u -m scripts.vast_bench.qgate_v2 --stage score_shard --out-dir "$OUT" --shard-rank "$r" --num-shards 5 > "$LOGDIR/score_shard_${r}.log" 2>&1 &
  PIDS+=($!)
done
wait_all "${PIDS[@]}"

CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.qgate_v2 --stage finalize --out-dir "$OUT" --num-shards 5 --hf-prefix qgate_v2 2>&1 | tee "$LOGDIR/finalize.log"
echo "=== ALL 4 STAGES COMPLETED SUCCESSFULLY AT $(date -u +%FT%TZ) ===" | tee -a "$LOGDIR/master.log"
EOF
chmod +x /workspace/run_qgate_v2_mgpu.sh
tmux kill-session -t qgate_v2 2>/dev/null || true
tmux new-session -d -s qgate_v2 "/workspace/run_qgate_v2_mgpu.sh"
sleep 3
tmux ls
echo "5-GPU QGATE_V2 LAUNCHED SUCCESSFULLY!"
