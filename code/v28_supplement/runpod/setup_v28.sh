#!/usr/bin/env bash
# TREMOR v28 supplement: one-time setup on a RunPod pod (PyTorch template, RTX 4090). Safe to run again.
#   bash runpod/setup_v28.sh
set -euo pipefail
export TREMOR_WORK="${TREMOR_WORK:-/workspace/tremor}"
mkdir -p "$TREMOR_WORK"

echo "== GPU"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv || echo "nvidia-smi not found"

echo "== Python packages (torch and torchvision come with the template and are left alone)"
python -m pip install -q --upgrade-strategy only-if-needed numpy scipy pandas matplotlib pillow scikit-learn
python - <<'PY'
import torch, torchvision
print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    x = torch.randn(64, 3, 32, 32, device="cuda")
    torch.nn.Conv2d(3, 8, 3).cuda()(x).sum().item()      # fails here if this torch build does not support the GPU
    print("GPU check passed:", torch.cuda.get_device_name(0))
else:
    print("WARNING: no CUDA device. Pick a pod with a GPU, or a template whose torch supports it.")
PY

echo "== Disk under $TREMOR_WORK (about 40 GB free is enough for both datasets)"
df -h "$TREMOR_WORK" | tail -1
echo "setup done"
