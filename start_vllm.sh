#!/bin/bash
set -euo pipefail

# Start vLLM inference server for 4-bit Llama-3-70B-Instruct
# Adjust tensor-parallel-size based on your GPU count

MODEL_PATH="./models/Llama-3-70B-Instruct-GPTQ"
TENSOR_PARALLEL=${TENSOR_PARALLEL:-1}  # Set to 4 for 4x RTX 4090, 1 for single H100
PORT=${VLLM_PORT:-8000}
MAX_LEN=${MAX_MODEL_LEN:-8192}

if [ ! -d "$MODEL_PATH" ]; then
    echo "Error: Model not found at $MODEL_PATH"
    echo "Run ./download_model.sh first"
    exit 1
fi

echo "=== Starting vLLM server ==="
echo "Model: $MODEL_PATH"
echo "Tensor parallel size: $TENSOR_PARALLEL"
echo "Port: $PORT"
echo "Max length: $MAX_LEN"

python -m vllm.entrypoints.api_server \
    --model "$MODEL_PATH" \
    --tensor-parallel-size "$TENSOR_PARALLEL" \
    --port "$PORT" \
    --max-model-len "$MAX_LEN" \
    --dtype float16 \
    --quantization gptq \
    --trust-remote-code
