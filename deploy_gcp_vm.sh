#!/usr/bin/env bash
# Prepare a fresh Ubuntu/Debian GPU VM for RoopBoost.
# Run from the repository root:  bash deploy_gcp_vm.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "WARNING: nvidia-smi not found. Install the NVIDIA driver/CUDA first," >&2
  echo "         or use a Google Deep Learning VM image with CUDA 12.x." >&2
else
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
fi

if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y --no-install-recommends \
    build-essential curl git ffmpeg libgl1 libglib2.0-0 ca-certificates
fi

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -x "$REPO_ROOT/.venv/bin/python" ]; then
  uv venv --python 3.11 "$REPO_ROOT/.venv"
fi
uv pip install --python "$REPO_ROOT/.venv/bin/python" -r requirements-vm.txt

# insightface's dependency resolution also installs the CPU-only `onnxruntime`
# distribution, whose files shadow `onnxruntime-gpu` in the same `onnxruntime/`
# directory (ORT then silently reports only CPUExecutionProvider).  Remove the
# CPU dist and restore the GPU wheel's files.
uv pip uninstall --python "$REPO_ROOT/.venv/bin/python" onnxruntime >/dev/null 2>&1 || true
uv pip install --python "$REPO_ROOT/.venv/bin/python" --reinstall onnxruntime-gpu==1.19.2
"$REPO_ROOT/.venv/bin/python" -c "from scripts.flame_identity import describe_onnx_runtime; print(describe_onnx_runtime())" || true

# LivePortrait source (needed only when the LivePortrait checkbox is used).
LIVEPORTRAIT_COMMIT="9b294b3d0536135442ea73cb01e6cb3ca7029dd3"
if [ ! -d /opt/LivePortrait/src ]; then
  sudo mkdir -p /opt/LivePortrait
  sudo chown "$USER":"$(id -gn "$USER")" /opt/LivePortrait
  git init /opt/LivePortrait
  git -C /opt/LivePortrait remote add origin https://github.com/KwaiVGI/LivePortrait.git
  git -C /opt/LivePortrait fetch --depth 1 origin "$LIVEPORTRAIT_COMMIT"
  git -C /opt/LivePortrait checkout FETCH_HEAD
fi

cat <<'EOF'

Setup complete.

Next:
  export ROOP_USERNAME=admin
  export ROOP_PASSWORD='change-me-to-a-strong-password'
  .venv/bin/python vm_app.py --host 127.0.0.1 --port 7860

From your laptop, open an SSH tunnel:
  gcloud compute ssh INSTANCE_NAME --zone=ZONE -- -L 7860:127.0.0.1:7860
Then browse to http://127.0.0.1:7860 and log in with ROOP_USERNAME / ROOP_PASSWORD.
EOF
