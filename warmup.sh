#!/bin/bash

# Warm-up script for vLLM model loading
# This script sends a few test requests to warm up the model and GPU

set -e

API_BASE="${API_BASE:-http://localhost:9000}"
VLLM_BASE="${VLLM_BASE:-http://localhost:8000}"
WARMUP_REQUESTS="${WARMUP_REQUESTS:-3}"

echo "Starting model warm-up..."

# Wait for services to be ready
echo "Waiting for API service..."
until curl -f "$API_BASE/health" > /dev/null 2>&1; do
    echo "API not ready, waiting..."
    sleep 5
done

echo "Waiting for vLLM service..."
until curl -f "$VLLM_BASE/health" > /dev/null 2>&1; do
    echo "vLLM not ready, waiting..."
    sleep 5
done

echo "Services ready, starting warm-up requests..."

# Warm-up requests
for i in $(seq 1 $WARMUP_REQUESTS); do
    echo "Warm-up request $i/$WARMUP_REQUESTS"
    
    curl -s -X POST "$API_BASE/chat" \
        -H "Content-Type: application/json" \
        -d '{
            "messages": [
                {"role": "user", "content": "Hello, can you write a simple Python function?"}
            ],
            "max_tokens": 50,
            "temperature": 0.1,
            "stream": false
        }' > /dev/null
    
    sleep 2
done

echo "Model warm-up completed!"
