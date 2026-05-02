#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${SCRIPT_DIR}/models"
ENV_NAME="gnr_project_env"

echo "=== Creating conda environment: ${ENV_NAME} (Python 3.11) ==="
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "Removing existing ${ENV_NAME}"
    conda env remove -n "${ENV_NAME}" -y
fi

conda create -n "${ENV_NAME}" python=3.11 -y

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

echo "=== Installing PyTorch 2.5.1 with CUDA 12.1 ==="
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121

echo "=== Installing ML packages ==="
pip install \
  transformers==4.49.0 \
  accelerate==1.13.0 \
  tokenizers==0.21.4 \
  safetensors==0.7.0 \
  huggingface-hub==0.36.2 \
  hf-xet==1.4.3 \
  qwen-vl-utils==0.0.14 \
  sentencepiece==0.2.1 \
  protobuf==4.25.5 \
  numpy==1.26.4 \
  pillow==11.0.0 \
  einops==0.8.0 \
  jsonlines==4.0.0 \
  tqdm==4.67.1 \
  pyyaml==6.0.3 \
  requests==2.33.1 \
  regex==2024.11.6 \
  av==17.0.1

echo "=== Downloading models to ${MODELS_DIR} ==="
mkdir -p "${MODELS_DIR}"

python -c "
from huggingface_hub import snapshot_download
models_dir = '${MODELS_DIR}'
print('Downloading Qwen2.5-VL-7B-Instruct ...')
snapshot_download('Qwen/Qwen2.5-VL-7B-Instruct', local_dir=models_dir + '/Qwen2.5-VL-7B-Instruct')
print('Downloading Qwen2.5-14B-Instruct ...')
snapshot_download('Qwen/Qwen2.5-14B-Instruct', local_dir=models_dir + '/Qwen2.5-14B-Instruct')
print('Models saved to: ' + models_dir)
"

echo ""
echo "=== Setup complete ==="
echo "Models: ${MODELS_DIR}"
echo ""
echo "To run inference:"
echo "  conda activate ${ENV_NAME}"
echo "  cd ${SCRIPT_DIR}"
echo "  python src/inference.py --test_dir <path_to_test_images>"
