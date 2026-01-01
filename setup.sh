#!/bin/bash
set -euo pipefail

# Offline Code Assistant Setup
# Creates conda env and installs dependencies for 4-bit Llama-3-70B-Instruct

echo "=== Creating conda environment ==="
conda create -n offline-assistant python=3.10 -y
eval "$(conda shell.bash hook)"
conda activate offline-assistant

echo "=== Installing pinned dependencies ==="
pip install --no-cache-dir -r requirements.txt

echo "=== Creating directories ==="
mkdir -p models logs

echo "=== Setup complete ==="
echo "Next steps:"
echo "1. Accept Llama-3 license on Hugging Face and set HF_TOKEN"
echo "2. Run: ./download_model.sh"
echo "3. Run: ./start_vllm.sh"
echo "4. Run: uvicorn server:app --host 0.0.0.0 --port 9000 --workers 4"
