# Offline Code Assistant

Self-hosted Llama-3-70B-Instruct API for coding without internet connectivity.

## Hardware Requirements

- **GPU**: 1× NVIDIA H100 80GB OR 4× RTX 4090 24GB (NVLink recommended)
- **VRAM**: ~70GB (4-bit GPTQ quantization)
- **System RAM**: 128GB+ recommended
- **Storage**: 40GB+ for model weights

## Quick Start

```bash
# 1. Clone/enter the project
cd /home/u1/CascadeProjects/offline-code-assistant

# 2. Make scripts executable
chmod +x *.sh

# 3. Set up conda environment
./setup.sh

# 4. Accept Llama-3 license on Hugging Face and export token
export HF_TOKEN=hf_your_token_here

# 5. Download 4-bit quantized model
./download_model.sh

# 6. Start vLLM inference server (adjust TENSOR_PARALLEL for your GPU count)
export TENSOR_PARALLEL=1  # Use 4 for 4x RTX 4090
./start_vllm.sh

# 7. In a new terminal, start FastAPI wrapper
conda activate offline-assistant
uvicorn server:app --host 0.0.0.0 --port 9000 --workers 4
```

## Usage

Your IDE can now call the local API:

```bash
curl -X POST http://localhost:9000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Write a Python function that sorts a list of dictionaries by a key"}
    ]
  }'
```

## Configuration

| Env Variable | Default | Description |
|--------------|---------|-------------|
| `HF_TOKEN` | - | Hugging Face access token |
| `TENSOR_PARALLEL` | 1 | Number of GPUs to split model across |
| `VLLM_PORT` | 8000 | vLLM server port |
| `MAX_MODEL_LEN` | 8192 | Max context length |
| `VLLM_ENDPOINT` | `http://localhost:8000/v1/chat/completions` | vLLM API endpoint |

## Endpoints

- `POST /chat` - Chat completions (OpenAI-compatible)
- `GET /health` - Service health check
- `GET /metrics` - Prometheus metrics (if vLLM exposes)

## IDE Integration

- **VS Code**: Use "Continue" extension, set API base to `http://localhost:9000`
- **JetBrains**: Use "AI Assistant" plugin with custom endpoint
- **Cursor**: Settings → Models → Custom → `http://localhost:9000`

## Security

- Model weights stored locally, no outbound calls after download
- Add authentication via reverse proxy (nginx/Envoy) if needed
- Keep `HF_TOKEN` secure; it's only used for initial download

## Troubleshooting

**Out of Memory**: Reduce `MAX_MODEL_LEN` or enable CPU offloading in vLLM  
**Slow Response**: Increase `TENSOR_PARALLEL` to use more GPUs  
**Connection Refused**: Ensure vLLM server is running on port 8000
