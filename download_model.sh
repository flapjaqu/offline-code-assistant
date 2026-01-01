#!/bin/bash
set -euo pipefail

# Download Llama-3-70B-Instruct (4-bit GPTQ) to ./models/
# Requires: HF_TOKEN environment variable with Hugging Face access token

if [ -z "${HF_TOKEN:-}" ]; then
    echo "Error: HF_TOKEN not set. Export your Hugging Face token:"
    echo "export HF_TOKEN=hf_..."
    exit 1
fi

echo "=== Logging into Hugging Face ==="
huggingface-cli login --token "$HF_TOKEN"

echo "=== Downloading Llama-3-70B-Instruct-GPTQ ==="
# Using TheBloke's 4-bit GPTQ quant (compatible with vLLM)
MODEL_REPO="TheBloke/Llama-3-70B-Instruct-GPTQ"
mkdir -p models
cd models

# Download with git lfs (recommended for large models)
git lfs clone https://huggingface.co/$MODEL_REPO Llama-3-70B-Instruct-GPTQ

echo "=== Download complete ==="
echo "Model path: $(pwd)/Llama-3-70B-Instruct-GPTQ"
