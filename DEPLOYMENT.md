# Offline Code Assistant - Phase 1 Deployment Guide

## Quick Start

1. **Copy environment configuration:**
   ```bash
   cp .env.example .env
   # Edit .env with your specific settings
   ```

2. **Start the complete stack:**
   ```bash
   docker-compose up -d
   ```

3. **Verify services:**
   - API: http://localhost:9000/health
   - Metrics: http://localhost:9000/metrics
   - Prometheus: http://localhost:9090
   - Grafana: http://localhost:3000 (admin/admin)

## Services

- **API (port 9000)**: FastAPI wrapper with authentication, rate limiting, and metrics
- **vLLM (port 8000)**: Llama-3-70B-Instruct inference engine
- **Prometheus (port 9090)**: Metrics collection and storage
- **Grafana (port 3000)**: Visualization dashboard

## Configuration

All configuration is done via environment variables in `.env`:

- **GPU Settings**: `CUDA_VISIBLE_DEVICES`, `GPU_COUNT`, `GPU_MEMORY_UTILIZATION`
- **Model Settings**: `MODEL_NAME`, `MODEL_PATH`, `MAX_TOKENS`
- **Performance**: `TIMEOUT_SECONDS`, `MAX_RETRIES`, `API_WORKERS`
- **Security**: `API_KEY_REQUIRED`, `RATE_LIMIT_REQUESTS`
- **Monitoring**: `LOG_FORMAT`, `METRICS_ENABLED`

## Monitoring

- **Structured Logs**: JSON format with request tracing
- **Prometheus Metrics**: Request counts, latency, error rates
- **Health Checks**: Service status and dependency checks
- **Grafana Dashboard**: Pre-configured visualization

## Production Tips

1. **GPU Requirements**: Minimum 24GB VRAM for 70B model
2. **Resource Limits**: Adjust `GPU_MEMORY_UTILIZATION` based on available VRAM
3. **Security**: Enable API keys and restrict CORS origins in production
4. **Scaling**: Increase `API_WORKERS` for higher throughput
5. **Monitoring**: Set up alerts in Grafana for error rates and latency

## Troubleshooting

- **vLLM fails to start**: Check GPU availability and model path
- **High latency**: Monitor GPU utilization and batch sizes
- **Memory issues**: Reduce `GPU_MEMORY_UTILIZATION` or use smaller model
- **Rate limiting**: Adjust `RATE_LIMIT_REQUESTS` and window size
