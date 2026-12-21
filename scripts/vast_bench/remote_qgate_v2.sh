#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
mkdir -p /workspace/hf_cache /workspace/torch_cache /workspace/tmp /workspace/qgate_v2_out /workspace/data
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
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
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
  "torchfcpe" "resampy" "munch" "pyyaml"

echo "=== [2/4] Hardware Sanity Gate ==="
/workspace/.venv/bin/python -c '
import time, torch, transformers, pyworld, torchfcpe, speechmos
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
t0 = time.perf_counter()
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
for _ in range(20): b = a @ a
torch.cuda.synchronize()
print(f"GPU OK: {torch.cuda.get_device_name(0)} | VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB | 20x4k={((time.perf_counter()-t0)*1000):.1f}ms")
'

echo "=== [3/4] Arming Independent OS Dead-Man Switch (${DEADMAN_SECONDS:-15600}s) ==="
cat >/workspace/deadman_destroy.sh <<'EOF'
#!/usr/bin/env bash
set +e
sleep "${DEADMAN_SECONDS:-15600}"
echo "[DEADMAN] Hard wall-clock cap reached at $(date -u +%FT%TZ)! Uploading log & destroying..."
cd /workspace/voicepaw2
/workspace/.venv/bin/python -c '
from scripts.vast_bench.common import hf_push_file
hf_push_file("/workspace/qgate_v2_out/qgate_v2.log", "qgate_v2/qgate_v2_deadman.log")
hf_push_file("/workspace/qgate_v2_out/SUMMARY.md", "qgate_v2/SUMMARY.md")
' || true
if [ -n "${VAST_INSTANCE_ID:-}" ] && [ -n "${VAST_DESTROY_KEY:-}" ]; then
  curl -sS -X DELETE "https://console.vast.ai/api/v0/instances/${VAST_INSTANCE_ID}/" \
    -H "Authorization: Bearer ${VAST_DESTROY_KEY}" \
    -H "Accept: application/json" || true
fi
EOF
chmod +x /workspace/deadman_destroy.sh
pkill -f deadman_destroy.sh || true
nohup bash -c 'set -a; source /workspace/.bench_env; set +a; exec /workspace/deadman_destroy.sh' >/workspace/deadman.log 2>&1 &

echo "=== [4/4] Launching qgate_v2 in tmux 'qgate_v2' ==="
tmux kill-session -t qgate_v2 2>/dev/null || true
cat >/workspace/run_qgate_v2.sh <<'EOF'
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
cd /workspace/voicepaw2
/workspace/.venv/bin/python -u -m scripts.vast_bench.qgate_v2 \
  --data-dir /workspace/data/qgate_ja \
  --out-dir /workspace/qgate_v2_out \
  --steps 25000 \
  --f0-steps 10000 \
  --hf-repo 437aewuh/voicepaw2-checkpoints \
  --hf-prefix qgate_v2 \
  --auto-destroy 2>&1 | tee -a /workspace/qgate_v2_out/qgate_v2.log
EOF
chmod +x /workspace/run_qgate_v2.sh
tmux new-session -d -s qgate_v2 "/workspace/run_qgate_v2.sh"
sleep 3
tmux ls
echo "QGATE_V2 LAUNCHED SUCCESSFULLY!"
