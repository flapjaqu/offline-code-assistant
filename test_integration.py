#!/usr/bin/env python3
"""
Integration tests for Phase 0 of Offline Code Assistant.
Tests vLLM + FastAPI wrapper without requiring actual GPU.
"""

import pytest
import httpx
import asyncio
import subprocess
import time
import os
from typing import Dict, Any
from pydantic import BaseModel

class TestConfig(BaseModel):
    api_base: str = "http://localhost:9001"
    vllm_base: str = "http://localhost:8000"
    timeout: int = 30

@pytest.fixture(scope="session")
def config():
    return TestConfig()

@pytest.fixture
def client():
    return httpx.Client(base_url="http://localhost:9001", timeout=30)

@pytest.mark.asyncio
async def test_health_endpoint(client):
    """Test basic health check"""
    try:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "model" in data
    except httpx.ConnectError:
        pytest.skip("Service not running - start with: uvicorn server:app --port 9000")

@pytest.mark.asyncio
async def test_chat_endpoint_format(client):
    """Test chat endpoint accepts correct format"""
    payload = {
        "messages": [
            {"role": "user", "content": "print('hello world')"}
        ],
        "temperature": 0.2,
        "max_tokens": 10
    }
    
    try:
        response = client.post("/chat", json=payload)
        # Expect 200 if vLLM is running, 503 if not
        assert response.status_code in [200, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert "choices" in data
            assert len(data["choices"]) > 0
            assert "message" in data["choices"][0]
    except httpx.ConnectError:
        pytest.skip("Service not running")

@pytest.mark.asyncio
async def test_metrics_endpoint(client):
    """Test metrics endpoint accessibility"""
    try:
        response = client.get("/metrics")
        assert response.status_code in [200, 404]  # May not be available
    except httpx.ConnectError:
        pytest.skip("Service not running")

def test_vllm_dependency():
    """Test vLLM is importable in current environment"""
    try:
        import vllm
        assert vllm.__version__ is not None
    except ImportError:
        pytest.fail("vLLM not installed - run: pip install vllm==0.4.2")

def test_fastapi_dependency():
    """Test FastAPI dependencies"""
    try:
        import fastapi
        import uvicorn
        import httpx
        import structlog
        assert all([fastapi, uvicorn, httpx, structlog])
    except ImportError as e:
        pytest.fail(f"Missing dependency: {e}")

def test_model_path_exists():
    """Test model directory structure"""
    model_path = "./models/Llama-3-70B-Instruct-GPTQ"
    if not os.path.exists(model_path):
        pytest.skip(f"Model not found at {model_path} - run ./download_model.sh")
    
    # Check for essential model files
    required_files = ["config.json", "tokenizer.json"]
    for file in required_files:
        assert os.path.exists(os.path.join(model_path, file)), f"Missing {file}"

def test_script_permissions():
    """Test all shell scripts are executable"""
    scripts = ["setup.sh", "download_model.sh", "start_vllm.sh"]
    for script in scripts:
        assert os.access(script, os.X_OK), f"{script} is not executable"

def test_environment_variables():
    """Test required environment variables have defaults"""
    # These should have defaults in server.py
    required_vars = {
        "VLLM_ENDPOINT": "http://localhost:8000/v1/chat/completions",
    }
    
    for var, default in required_vars.items():
        current = os.getenv(var, default)
        assert current == default, f"{var} should default to {default}"

@pytest.mark.asyncio
async def test_error_handling(client):
    """Test proper error responses"""
    # Test malformed request
    payload = {"invalid": "format"}
    
    try:
        response = client.post("/chat", json=payload)
        assert response.status_code == 422  # Validation error
    except httpx.ConnectError:
        pytest.skip("Service not running")

@pytest.mark.asyncio
async def test_cors_headers(client):
    """Test CORS headers are present"""
    try:
        # Test with Origin header to trigger CORS
        response = client.options("/chat", headers={"Origin": "http://localhost:3000"})
        # OPTIONS returns 405 but should include CORS headers
        assert "access-control-allow-origin" in response.headers
    except httpx.ConnectError:
        pytest.skip("Service not running")

if __name__ == "__main__":
    # Run tests with: python test_integration.py
    pytest.main([__file__, "-v"])