#!/usr/bin/env bash
set -euo pipefail

# Crash-proof Vast.ai bootstrap & self-terminating launcher for voicepaw2 exhaustive benchmark.
# Expects /workspace/.bench_env (chmod 600) containing:
#   HF_TOKEN=...
#   VAST_INSTANCE_ID=...
#   VAST_DESTROY_KEY=...
#   VAST_DPH=0.44
#   MAX_HOURS=7.2
#   DEADMAN_SECONDS=29520

export DEBIAN_FRONTEND=noninteractive
mkdir -p /workspace/hf_cache /workspace/torch_cache /workspace/tmp /workspace/bench_out /workspace/data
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

# Install CUDA 12.4 PyTorch + torchaudio cleanly first, then voicepaw2[full] + benchmark extras
uv pip install --python /workspace/.venv/bin/python \
  --index-url https://download.pytorch.org/whl/cu124 \
  "torch>=2.6" "torchaudio>=2.6"

uv pip install --python /workspace/.venv/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  --index-strategy unsafe-best-match \
  -e ".[full]" \
  "transformers>=5.0" "einops" "onnxruntime-gpu" "pyworld-prebuilt" \
  "torchfcpe" "torchcrepe" "resampy"

echo "=== [2/4] 60-Second Hardware & Environment Sanity Gate ==="
/workspace/.venv/bin/python -c '
import time, torch, transformers, onnxruntime, pyworld, torchfcpe, torchcrepe, swift_f0, speechmos
assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
assert torch.cuda.is_bf16_supported(), "BF16 NOT SUPPORTED!"
t0 = time.perf_counter()
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
for _ in range(20):
    b = a @ a
torch.cuda.synchronize()
dt = time.perf_counter() - t0
print(f"GPU OK: {torch.cuda.get_device_name(0)} | VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB | 20x4k bf16 matmul={dt*1000:.1f}ms")
print(f"ENV OK: torch={torch.__version__} transformers={transformers.__version__} ort={onnxruntime.get_available_providers()}")
'

echo "=== [3/4] Arming Independent OS Dead-Man Switch (${DEADMAN_SECONDS:-29520}s) ==="
cat >/workspace/deadman_destroy.sh <<'EOF'
#!/usr/bin/env bash
set +e
sleep "${DEADMAN_SECONDS:-29520}"
echo "[DEADMAN] Hard wall-clock cap reached at $(date -u +%FT%TZ)! Uploading logs & destroying instance..."
cd /workspace/voicepaw2
/workspace/.venv/bin/python -c '
from scripts.vast_bench.common import hf_push_file
hf_push_file("/workspace/bench_out/subprocesses.log", "vast_bench_v1/subprocesses_deadman.log")
hf_push_file("/workspace/bench_out/orchestrator.log", "vast_bench_v1/orchestrator_deadman.log")
hf_push_file("/workspace/bench_out/status.json", "vast_bench_v1/status_deadman.json")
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

echo "=== [4/4] Launching Crash-Proof Master Orchestrator in tmux session 'vbench' ==="
tmux kill-session -t vbench 2>/dev/null || true
cat >/workspace/run_vbench.sh <<'EOF'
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
/workspace/.venv/bin/python -u -m scripts.vast_bench.orchestrator \
  --data-dir /workspace/data/bench_vast \
  --out-dir /workspace/bench_out \
  --hf-repo 437aewuh/voicepaw2-checkpoints \
  --hf-prefix vast_bench_v1 \
  --dph "${VAST_DPH:-0.44}" \
  --max-hours "${MAX_HOURS:-7.2}" \
  --steps 6000 \
  --auto-destroy 2>&1 | tee -a /workspace/bench_out/orchestrator.log
EOF
chmod +x /workspace/run_vbench.sh
tmux new-session -d -s vbench "/workspace/run_vbench.sh"
sleep 3
tmux ls
echo "LAUNCHED SUCCESSFULLY! Check /workspace/bench_out/orchestrator.log"
