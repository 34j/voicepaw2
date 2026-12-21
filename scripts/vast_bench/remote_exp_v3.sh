#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
mkdir -p /workspace/hf_cache /workspace/torch_cache /workspace/tmp /workspace/exp_v3_out/checkpoints /workspace/data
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
  "transformers>=5.0" "einops" "onnxruntime-gpu" "pyworld-prebuilt" \
  "torchfcpe" "resampy" "munch" "pyyaml"

echo "=== [2/4] Single-GPU Hardware, Imports & HF Token Sanity Gate ==="
/workspace/.venv/bin/python -c '
import os, time, torch, transformers, pyworld, torchfcpe, speechmos
import voicepaw2.data.genshin
import scripts.vast_bench.exp_v3
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
assert os.environ.get("HF_TOKEN"), "Missing HF_TOKEN!"
t0 = time.perf_counter()
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
for _ in range(20): b = a @ a
torch.cuda.synchronize()
print(f"GPU OK: {torch.cuda.get_device_name(0)} | VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB | 20x4k={((time.perf_counter()-t0)*1000):.1f}ms")
'

echo "=== [3/4] Arming Independent OS Dead-Man Switch (${DEADMAN_SECONDS:-10800}s) ==="
cat >/workspace/deadman_destroy.sh <<'EOF'
#!/usr/bin/env bash
set +e
sleep "${DEADMAN_SECONDS:-10800}"
echo "[DEADMAN] Hard wall-clock cap reached at $(date -u +%FT%TZ)! Uploading ALL checkpoints & logs BEFORE destroying..."
export HF_HOME=/workspace/hf_cache
export PATH="/workspace/.venv/bin:$HOME/.local/bin:$PATH"
cd /workspace/voicepaw2
/workspace/.venv/bin/python -c '
from pathlib import Path
from scripts.vast_bench.common import hf_push_folder, hf_push_file
out = Path("/workspace/exp_v3_out")
if (out / "checkpoints").exists(): hf_push_folder(out / "checkpoints", "exp_v3/checkpoints")
if (out / "exp_v3.log").exists(): hf_push_file(out / "exp_v3.log", "exp_v3/exp_v3_deadman.log")
if (out / "SUMMARY.md").exists(): hf_push_file(out / "SUMMARY.md", "exp_v3/SUMMARY.md")
if (out / "gallery").exists(): hf_push_folder(out / "gallery", "exp_v3/gallery")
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

echo "=== [4/4] Launching Single-GPU exp_v3 in tmux 'exp_v3' ==="
cat >/workspace/run_exp_v3.sh <<'EOF'
#!/usr/bin/env bash
set -uo pipefail
export HF_HOME=/workspace/hf_cache
export TORCH_HOME=/workspace/torch_cache
export TMPDIR=/workspace/tmp
export PYTHONUNBUFFERED=1
export PATH="/workspace/.venv/bin:$HOME/.local/bin:$PATH"
set -a
source /workspace/.bench_env
set +a

OUT=/workspace/exp_v3_out
PY=/workspace/.venv/bin/python
cd /workspace/voicepaw2

cleanup() {
  local rc=$?
  echo "[CLEANUP] exp_v3 exited with rc=${rc} at $(date -u +%FT%TZ). Syncing ALL checkpoints, logs & outputs to HF BEFORE destroy..." | tee -a "$OUT/exp_v3.log"
  $PY -c '
from pathlib import Path
from scripts.vast_bench.common import hf_push_folder, hf_push_file
out = Path("/workspace/exp_v3_out")
if (out / "checkpoints").exists(): hf_push_folder(out / "checkpoints", "exp_v3/checkpoints")
if (out / "exp_v3.log").exists(): hf_push_file(out / "exp_v3.log", "exp_v3/exp_v3.log")
if (out / "SUMMARY.md").exists(): hf_push_file(out / "SUMMARY.md", "exp_v3/SUMMARY.md")
if (out / "results.json").exists(): hf_push_file(out / "results.json", "exp_v3/results.json")
if (out / "gallery").exists(): hf_push_folder(out / "gallery", "exp_v3/gallery")
' >> "$OUT/exp_v3.log" 2>&1 || true
  if [ -n "${VAST_INSTANCE_ID:-}" ] && [ -n "${VAST_DESTROY_KEY:-}" ]; then
    echo "[CLEANUP] Self-destroying Vast instance ${VAST_INSTANCE_ID}..." | tee -a "$OUT/exp_v3.log"
    curl -sS -X DELETE "https://console.vast.ai/api/v0/instances/${VAST_INSTANCE_ID}/" \
      -H "Authorization: Bearer ${VAST_DESTROY_KEY}" \
      -H "Accept: application/json" || true
  fi
}
trap cleanup EXIT

CUDA_VISIBLE_DEVICES=0 $PY -u -m scripts.vast_bench.exp_v3 \
  --data-dir /workspace/data/exp_v3_genshin \
  --out-dir "$OUT" \
  --base-steps "${BASE_STEPS:-20000}" \
  --spec-steps "${SPEC_STEPS:-8000}" \
  --f0-steps "${F0_STEPS:-8000}" \
  --o2o-steps "${O2O_STEPS:-2000}" \
  --hf-repo 437aewuh/voicepaw2-checkpoints \
  --hf-prefix exp_v3 2>&1 | tee -a "$OUT/exp_v3.log"
EOF
chmod +x /workspace/run_exp_v3.sh
tmux kill-session -t exp_v3 2>/dev/null || true
tmux new-session -d -s exp_v3 "/workspace/run_exp_v3.sh"
sleep 3
tmux ls
echo "SINGLE-GPU EXP_V3 LAUNCHED SUCCESSFULLY!"
