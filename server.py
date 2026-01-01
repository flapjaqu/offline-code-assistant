#!/usr/bin/env python3
"""
FastAPI wrapper for offline Llama-3-70B-Instruct service.
Exposes /chat endpoint that proxies to vLLM's OpenAI-compatible API.
"""

from fastapi import FastAPI, HTTPException, Request, Depends, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import httpx
import structlog
import os
import json
import asyncio
import time
import hashlib
import json
from typing import List, Dict, Any, Optional, AsyncGenerator
from contextlib import asynccontextmanager
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response
import cachetools
from enum import Enum
from dataclasses import dataclass
from datetime import datetime, timedelta
from repository_context import ContextInjector
from multi_file_generator import MultiFileGenerator, GenerationType, GenerationRequest, FileTemplate
from ide_integration import IDEIntegrationManager
from qlora_fine_tuning import QLoRATrainer, FineTuningConfig, DatasetBuilder
from model_router import ModelRouter, TaskType, ComplexityLevel, Language

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.JSONRenderer() if os.getenv("LOG_FORMAT", "text") == "json" else structlog.dev.ConsoleRenderer(),
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger()

# Prometheus metrics
chat_requests_total = Counter('chat_requests_total', 'Total chat requests', ['method', 'status', 'stream'])
chat_request_duration = Histogram('chat_request_duration_seconds', 'Chat request duration', ['stream'])
active_connections = Gauge('active_connections', 'Active connections')
vllm_requests_total = Counter('vllm_requests_total', 'Total vLLM requests', ['status'])
vllm_request_duration = Histogram('vllm_request_duration_seconds', 'vLLM request duration')
rate_limit_hits = Counter('rate_limit_hits_total', 'Total rate limit hits')
streaming_tokens_total = Counter('streaming_tokens_total', 'Total streaming tokens generated')

# Connection pool for vLLM
http_client = None

# Response cache for repeated prompts
CACHE_SIZE = int(os.getenv("CACHE_SIZE", "1000"))
CACHE_TTL = int(os.getenv("CACHE_TTL", "3600"))  # 1 hour
response_cache = cachetools.TTLCache(maxsize=CACHE_SIZE, ttl=CACHE_TTL)

cache_hits = Counter('cache_hits_total', 'Total cache hits')
cache_misses = Counter('cache_misses_total', 'Total cache misses')

# Cost tracking metrics
tokens_generated_total = Counter('tokens_generated_total', 'Total tokens generated')
input_tokens_total = Counter('input_tokens_total', 'Total input tokens')
output_tokens_total = Counter('output_tokens_total', 'Total output tokens')
cost_per_token = Gauge('cost_per_token_usd', 'Cost per token in USD')
total_cost_usd = Gauge('total_cost_usd', 'Total cost in USD')

# Cost configuration (can be adjusted based on actual costs)
COST_PER_INPUT_TOKEN = float(os.getenv("COST_PER_INPUT_TOKEN", "0.00001"))  # $0.01 per 1M tokens
COST_PER_OUTPUT_TOKEN = float(os.getenv("COST_PER_OUTPUT_TOKEN", "0.00003"))  # $0.03 per 1M tokens

# Config from environment variables
VLLM_ENDPOINT = os.getenv("VLLM_ENDPOINT", "http://localhost:8000/v1/chat/completions")
VLLM_CPU_ENDPOINT = os.getenv("VLLM_CPU_ENDPOINT", "http://localhost:8001/v1/chat/completions")
CPU_FALLBACK_ENABLED = os.getenv("CPU_FALLBACK_ENABLED", "true").lower() == "true"
TIMEOUT = httpx.Timeout(float(os.getenv("TIMEOUT_SECONDS", "120")))
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "9000"))
API_WORKERS = int(os.getenv("API_WORKERS", "4"))
MODEL_NAME = os.getenv("MODEL_NAME", "Llama-3-70B-Instruct-GPTQ")
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
RETRY_DELAY = float(os.getenv("RETRY_DELAY", "1.0"))
API_KEY_REQUIRED = os.getenv("API_KEY_REQUIRED", "false").lower() == "true"
API_KEY = os.getenv("API_KEY", "")
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "100"))
RATE_LIMIT_WINDOW = int(os.getenv("RATE_LIMIT_WINDOW", "60"))  # seconds
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")

# Request/Response size limits
MAX_REQUEST_SIZE_MB = float(os.getenv("MAX_REQUEST_SIZE_MB", "10"))  # MB
MAX_RESPONSE_SIZE_MB = float(os.getenv("MAX_RESPONSE_SIZE_MB", "50"))  # MB
MAX_MESSAGE_LENGTH = int(os.getenv("MAX_MESSAGE_LENGTH", "100000"))  # characters per message
MAX_MESSAGES_COUNT = int(os.getenv("MAX_MESSAGES_COUNT", "100"))  # maximum messages in conversation

# Repository context configuration
REPO_CONTEXT_ENABLED = os.getenv("REPO_CONTEXT_ENABLED", "true").lower() == "true"
REPO_CONTEXT_PATH = os.getenv("REPO_CONTEXT_PATH", ".")
REPO_CONTEXT_MAX_LENGTH = int(os.getenv("REPO_CONTEXT_MAX_LENGTH", "8000"))  # characters

# Rate limiting storage (simple in-memory dict)
rate_limit_cache = {}

# Circuit breaker implementation
class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open" 
    HALF_OPEN = "half_open"

@dataclass
class CircuitBreakerConfig:
    failure_threshold: int = 5
    recovery_timeout: int = 60  # seconds
    success_threshold: int = 3  # for half-open state

class CircuitBreaker:
    def __init__(self, config: CircuitBreakerConfig):
        self.config = config
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time = None
        self.next_attempt_time = None
        
    def call_allowed(self) -> bool:
        """Check if a call is allowed based on circuit state"""
        now = datetime.now()
        
        if self.state == CircuitState.CLOSED:
            return True
        elif self.state == CircuitState.OPEN:
            if now >= self.next_attempt_time:
                self.state = CircuitState.HALF_OPEN
                self.success_count = 0
                logger.info("Circuit breaker transitioning to HALF_OPEN", 
                           next_attempt_time=self.next_attempt_time)
                return True
            return False
        elif self.state == CircuitState.HALF_OPEN:
            return True
            
        return False
    
    def record_success(self):
        """Record a successful call"""
        if self.state == CircuitState.HALF_OPEN:
            self.success_count += 1
            if self.success_count >= self.config.success_threshold:
                self.state = CircuitState.CLOSED
                self.failure_count = 0
                logger.info("Circuit breaker transitioning to CLOSED", 
                           success_count=self.success_count)
        elif self.state == CircuitState.CLOSED:
            self.failure_count = 0  # Reset on success
            
    def record_failure(self):
        """Record a failed call"""
        now = datetime.now()
        self.failure_count += 1
        self.last_failure_time = now
        
        if self.state == CircuitState.CLOSED:
            if self.failure_count >= self.config.failure_threshold:
                self.state = CircuitState.OPEN
                self.next_attempt_time = now + timedelta(seconds=self.config.recovery_timeout)
                logger.error("Circuit breaker transitioning to OPEN", 
                           failure_count=self.failure_count,
                           next_attempt_time=self.next_attempt_time)
        elif self.state == CircuitState.HALF_OPEN:
            self.state = CircuitState.OPEN
            self.next_attempt_time = now + timedelta(seconds=self.config.recovery_timeout)
            logger.error("Circuit breaker transitioning back to OPEN", 
                       failure_count=self.failure_count,
                       next_attempt_time=self.next_attempt_time)
    
    def get_status(self) -> Dict[str, Any]:
        """Get current circuit breaker status"""
        return {
            "state": self.state.value,
            "failure_count": self.failure_count,
            "success_count": self.success_count,
            "last_failure_time": self.last_failure_time.isoformat() if self.last_failure_time else None,
            "next_attempt_time": self.next_attempt_time.isoformat() if self.next_attempt_time else None
        }

# Circuit breaker configuration
CIRCUIT_BREAKER_CONFIG = CircuitBreakerConfig(
    failure_threshold=int(os.getenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "5")),
    recovery_timeout=int(os.getenv("CIRCUIT_BREAKER_RECOVERY_TIMEOUT", "60")),
    success_threshold=int(os.getenv("CIRCUIT_BREAKER_SUCCESS_THRESHOLD", "3"))
)

# Global circuit breaker instance
vllm_circuit_breaker = CircuitBreaker(CIRCUIT_BREAKER_CONFIG)

# Circuit breaker metrics
circuit_breaker_state = Gauge('circuit_breaker_state', 'Circuit breaker state (0=CLOSED, 1=OPEN, 2=HALF_OPEN)', ['service'])
circuit_breaker_failures = Counter('circuit_breaker_failures_total', 'Total circuit breaker failures', ['service'])
circuit_breaker_recoveries = Counter('circuit_breaker_recoveries_total', 'Total circuit breaker recoveries', ['service'])

# CPU fallback metrics
cpu_fallback_attempts = Counter('cpu_fallback_attempts_total', 'Total CPU fallback attempts')
cpu_fallback_successes = Counter('cpu_fallback_successes_total', 'Total CPU fallback successes')
cpu_fallback_failures = Counter('cpu_fallback_failures_total', 'Total CPU fallback failures')
gpu_failures = Counter('gpu_failures_total', 'Total GPU failures')

# Size limit metrics
size_limit_rejections = Counter('size_limit_rejections_total', 'Total requests rejected due to size limits', ['limit_type'])
request_size_histogram = Histogram('request_size_mb', 'Request size in MB')
response_size_histogram = Histogram('response_size_mb', 'Response size in MB')

# Repository context metrics
context_injection_attempts = Counter('context_injection_attempts_total', 'Total context injection attempts')
context_injection_successes = Counter('context_injection_successes_total', 'Total successful context injections')
context_injection_failures = Counter('context_injection_failures_total', 'Total failed context injections')
context_size_histogram = Histogram('context_size_chars', 'Repository context size in characters')

# Initialize context injector if enabled
context_injector = None
if REPO_CONTEXT_ENABLED:
    try:
        context_injector = ContextInjector(REPO_CONTEXT_PATH)
        logger.info("Repository context injection enabled", 
                   repo_path=REPO_CONTEXT_PATH,
                   max_length=REPO_CONTEXT_MAX_LENGTH)
    except Exception as e:
        logger.error("Failed to initialize repository context injector", 
                    error=str(e),
                    repo_path=REPO_CONTEXT_PATH)
        REPO_CONTEXT_ENABLED = False

# Initialize multi-file generator
multi_file_generator = None
try:
    multi_file_generator = MultiFileGenerator(REPO_CONTEXT_PATH)
    logger.info("Multi-file generator initialized", repo_path=REPO_CONTEXT_PATH)
except Exception as e:
    logger.error("Failed to initialize multi-file generator", error=str(e))

# Initialize IDE integration manager
ide_manager = None
try:
    ide_manager = IDEIntegrationManager(REPO_CONTEXT_PATH)
    logger.info("IDE integration manager initialized", repo_path=REPO_CONTEXT_PATH)
except Exception as e:
    logger.error("Failed to initialize IDE integration manager", error=str(e))

# Initialize model router
model_router = None
try:
    model_router = ModelRouter()
    logger.info("Model router initialized")
except Exception as e:
    logger.error("Failed to initialize model router", error=str(e))

# Security
security = HTTPBearer(auto_error=False)

def verify_api_key(credentials: Optional[HTTPAuthorizationCredentials] = Security(security)):
    """Verify API key if authentication is required"""
    if API_KEY_REQUIRED:
        if not credentials or credentials.credentials != API_KEY:
            raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return True

def validate_request_size(request_data: Dict[str, Any], client_ip: str):
    """Validate request size limits"""
    # Check message count
    if len(request_data.get("messages", [])) > MAX_MESSAGES_COUNT:
        size_limit_rejections.labels(limit_type='message_count').inc()
        logger.error("Request rejected: too many messages", 
                    message_count=len(request_data.get("messages", [])),
                    max_allowed=MAX_MESSAGES_COUNT,
                    client_ip=client_ip)
        raise HTTPException(413, f"Too many messages in request. Maximum allowed: {MAX_MESSAGES_COUNT}")
    
    # Check individual message length
    for i, message in enumerate(request_data.get("messages", [])):
        content = message.get("content", "")
        if len(content) > MAX_MESSAGE_LENGTH:
            size_limit_rejections.labels(limit_type='message_length').inc()
            logger.error("Request rejected: message too long", 
                        message_index=i,
                        message_length=len(content),
                        max_allowed=MAX_MESSAGE_LENGTH,
                        client_ip=client_ip)
            raise HTTPException(413, f"Message {i} too long. Maximum allowed: {MAX_MESSAGE_LENGTH} characters")
    
    # Check total request size
    request_json = json.dumps(request_data)
    request_size_mb = len(request_json.encode('utf-8')) / (1024 * 1024)
    request_size_histogram.observe(request_size_mb)
    
    if request_size_mb > MAX_REQUEST_SIZE_MB:
        size_limit_rejections.labels(limit_type='request_size').inc()
        logger.error("Request rejected: request too large", 
                    request_size_mb=request_size_mb,
                    max_allowed=MAX_REQUEST_SIZE_MB,
                    client_ip=client_ip)
        raise HTTPException(413, f"Request too large. Maximum allowed: {MAX_REQUEST_SIZE_MB} MB")

def validate_response_size(response_data: Dict[str, Any], client_ip: str):
    """Validate response size limits"""
    response_json = json.dumps(response_data)
    response_size_mb = len(response_json.encode('utf-8')) / (1024 * 1024)
    response_size_histogram.observe(response_size_mb)
    
    if response_size_mb > MAX_RESPONSE_SIZE_MB:
        size_limit_rejections.labels(limit_type='response_size').inc()
        logger.error("Response too large, truncating", 
                    response_size_mb=response_size_mb,
                    max_allowed=MAX_RESPONSE_SIZE_MB,
                    client_ip=client_ip)
        
        # Truncate response if possible
        if "choices" in response_data and response_data["choices"]:
            choice = response_data["choices"][0]
            if "message" in choice and "content" in choice["message"]:
                content = choice["message"]["content"]
                # Truncate content to fit within limit
                max_content_size = int((MAX_RESPONSE_SIZE_MB * 0.8) * 1024 * 1024)  # 80% of limit
                if len(content.encode('utf-8')) > max_content_size:
                    truncated_content = content.encode('utf-8')[:max_content_size].decode('utf-8', errors='ignore')
                    response_data["choices"][0]["message"]["content"] = truncated_content + "\n\n[Response truncated due to size limits]"
                    logger.warning("Response content truncated", 
                                 original_size=len(content.encode('utf-8')),
                                 truncated_size=len(truncated_content.encode('utf-8')),
                                 client_ip=client_ip)
        
        return response_data
    
    return response_data

def check_rate_limit(client_ip: str):
    """Simple in-memory rate limiting with metrics"""
    now = time.time()
    window_start = now - RATE_LIMIT_WINDOW
    
    # Clean old entries
    if client_ip in rate_limit_cache:
        rate_limit_cache[client_ip] = [
            timestamp for timestamp in rate_limit_cache[client_ip]
            if timestamp > window_start
        ]
    else:
        rate_limit_cache[client_ip] = []
    
    # Check if limit exceeded
    if len(rate_limit_cache[client_ip]) >= RATE_LIMIT_REQUESTS:
        rate_limit_hits.inc()
        logger.warning("Rate limit exceeded", client_ip=client_ip, requests_count=len(rate_limit_cache[client_ip]))
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Max {RATE_LIMIT_REQUESTS} requests per {RATE_LIMIT_WINDOW} seconds"
        )
    
    # Add current request
    rate_limit_cache[client_ip].append(now)

def get_cache_key(messages: List[Dict[str, str]], temperature: float, max_tokens: int) -> str:
    """Generate cache key for request parameters"""
    cache_data = {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    cache_str = json.dumps(cache_data, sort_keys=True)
    return hashlib.sha256(cache_str.encode()).hexdigest()

def manage_context_window(messages: List[Dict[str, str]], max_context_tokens: int = 8000) -> List[Dict[str, str]]:
    """Implement sliding window context management"""
    # Simple token estimation (rough approximation: ~4 chars per token)
    total_chars = sum(len(msg["content"]) for msg in messages)
    estimated_tokens = total_chars // 4
    
    if estimated_tokens <= max_context_tokens:
        return messages
    
    # Keep system messages and recent conversation
    system_messages = [msg for msg in messages if msg.get("role") == "system"]
    other_messages = [msg for msg in messages if msg.get("role") != "system"]
    
    # Truncate from the beginning to fit within context limit
    truncated_messages = []
    current_chars = sum(len(msg["content"]) for msg in system_messages)
    
    # Add messages from most recent to oldest until we hit the limit
    for msg in reversed(other_messages):
        msg_chars = len(msg["content"])
        if current_chars + msg_chars <= max_context_tokens * 4:
            truncated_messages.insert(0, msg)
            current_chars += msg_chars
        else:
            break
    
    # Combine system messages with truncated conversation
    final_messages = system_messages + truncated_messages
    
    logger.info(
        "Context window truncated",
        original_messages=len(messages),
        truncated_messages=len(final_messages),
        estimated_original_tokens=estimated_tokens,
        estimated_final_tokens=current_chars // 4
    )
    
    return final_messages

def get_cached_response(cache_key: str) -> Optional[Dict[str, Any]]:
    """Get cached response if available"""
    if cache_key in response_cache:
        cache_hits.inc()
        logger.debug("Cache hit", cache_key=cache_key[:8])
        return response_cache[cache_key]
    cache_misses.inc()
    return None

def cache_response(cache_key: str, response: Dict[str, Any]):
    """Cache response for future use"""
    response_cache[cache_key] = response
    logger.debug("Response cached", cache_key=cache_key[:8])

def track_token_usage(response: Dict[str, Any]):
    """Track token usage and update cost metrics"""
    try:
        usage = response.get("usage", {})
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)
        total_tokens = usage.get("total_tokens", input_tokens + output_tokens)
        
        # Update token counters
        input_tokens_total.inc(input_tokens)
        output_tokens_total.inc(output_tokens)
        tokens_generated_total.inc(total_tokens)
        
        # Calculate costs
        input_cost = input_tokens * COST_PER_INPUT_TOKEN
        output_cost = output_tokens * COST_PER_OUTPUT_TOKEN
        total_request_cost = input_cost + output_cost
        
        # Update cost metrics
        current_total = total_cost_usd._value.get() or 0
        total_cost_usd.set(current_total + total_request_cost)
        
        # Log cost information
        logger.info(
            "Token usage tracked",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            input_cost_usd=round(input_cost, 6),
            output_cost_usd=round(output_cost, 6),
            total_cost_usd=round(total_request_cost, 6),
            cumulative_cost_usd=round(current_total + total_request_cost, 6)
        )
        
    except Exception as e:
        logger.error("Failed to track token usage", error=str(e))

async def get_client_ip(request: Request) -> str:
    """Extract client IP from request"""
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    return request.client.host if request.client else "unknown"

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan with graceful shutdown and connection pooling"""
    global http_client
    
    logger.info("Starting offline code assistant", vllm_endpoint=VLLM_ENDPOINT)
    
    # Initialize HTTP client with connection pooling
    http_client = httpx.AsyncClient(
        timeout=TIMEOUT,
        limits=httpx.Limits(
            max_keepalive_connections=20,
            max_connections=100,
            keepalive_expiry=30.0
        )
    )
    
    # Wait for vLLM to be ready
    vllm_ready = False
    max_wait_time = 300  # 5 minutes
    wait_interval = 5
    elapsed_time = 0
    
    while not vllm_ready and elapsed_time < max_wait_time:
        try:
            response = await http_client.get(VLLM_ENDPOINT.replace("/chat/completions", "/health"))
            if response.status_code == 200:
                vllm_ready = True
                logger.info("vLLM service is ready")
            else:
                logger.warning("vLLM not ready yet", status=response.status_code)
        except Exception as e:
            logger.warning("Waiting for vLLM service", error=str(e))
        
        if not vllm_ready:
            await asyncio.sleep(wait_interval)
            elapsed_time += wait_interval
    
    if not vllm_ready:
        logger.error("vLLM service failed to start within timeout", timeout=max_wait_time)
    
    yield
    
    # Graceful shutdown
    logger.info("Shutting down offline code assistant")
    if http_client:
        await http_client.aclose()
    # Give active requests time to complete
    await asyncio.sleep(5)
    logger.info("Shutdown complete")

app = FastAPI(
    title="Offline Code Assistant",
    description="Local Llama-3-70B-Instruct API for coding assistance",
    version="1.0.0",
    lifespan=lifespan
)

# CORS for IDE plugins
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    messages: List[Dict[str, str]]
    temperature: float = float(os.getenv("TEMPERATURE", "0.2"))
    top_p: float = float(os.getenv("TOP_P", "0.95"))
    max_tokens: int = int(os.getenv("MAX_TOKENS", "4096"))
    stream: bool = False

@app.get("/health")
async def health():
    """Basic health check"""
    return {"status": "ok", "model": MODEL_NAME}

@app.get("/health/detailed")
async def health_detailed():
    """Detailed health check with service status"""
    health_status = {
        "status": "ok",
        "model": MODEL_NAME,
        "services": {
            "api": {"status": "healthy"},
            "vllm": {"status": "unknown", "endpoint": VLLM_ENDPOINT},
            "circuit_breaker": vllm_circuit_breaker.get_status()
        },
        "config": {
            "max_retries": MAX_RETRIES,
            "timeout_seconds": TIMEOUT,
            "retry_delay": RETRY_DELAY
        }
    }
    
    # Check vLLM connectivity
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(VLLM_ENDPOINT.replace("/chat/completions", "/health"))
            if response.status_code == 200:
                health_status["services"]["vllm"]["status"] = "healthy"
            else:
                health_status["services"]["vllm"]["status"] = f"unhealthy (HTTP {response.status_code})"
    except httpx.RequestError as e:
        health_status["services"]["vllm"]["status"] = f"unreachable: {str(e)}"
        health_status["status"] = "degraded"
    except Exception as e:
        health_status["services"]["vllm"]["status"] = f"error: {str(e)}"
        health_status["status"] = "degraded"
    
    return health_status

async def stream_vllm_response(request_data: Dict[str, Any]) -> AsyncGenerator[str, None]:
    """Stream response from vLLM"""
    try:
        async with http_client.stream(
            "POST",
            VLLM_ENDPOINT,
            json=request_data
        ) as response:
            if response.status_code != 200:
                error_text = await response.aread()
                raise HTTPException(response.status_code, error_text.decode())
            
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data = line[6:]  # Remove "data: " prefix
                    if data.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                        if "choices" in chunk and chunk["choices"]:
                            delta = chunk["choices"][0].get("delta", {})
                            if "content" in delta:
                                streaming_tokens_total.inc(len(delta["content"].split()))
                                yield f"data: {data}\n\n"
                    except json.JSONDecodeError:
                        continue
            
            yield "data: [DONE]\n\n"
            
    except Exception as e:
        logger.error("Streaming error", error=str(e))
        yield f"data: {{\"error\": \"{str(e)}\"}}\n\n"
        yield "data: [DONE]\n\n"

@app.get("/circuit-breaker")
async def circuit_breaker_status():
    """Get circuit breaker status and configuration"""
    return {
        "status": vllm_circuit_breaker.get_status(),
        "config": {
            "failure_threshold": vllm_circuit_breaker.config.failure_threshold,
            "recovery_timeout": vllm_circuit_breaker.config.recovery_timeout,
            "success_threshold": vllm_circuit_breaker.config.success_threshold
        }
    }

@app.post("/circuit-breaker/reset")
async def reset_circuit_breaker():
    """Reset circuit breaker to closed state (admin endpoint)"""
    vllm_circuit_breaker.state = CircuitState.CLOSED
    vllm_circuit_breaker.failure_count = 0
    vllm_circuit_breaker.success_count = 0
    vllm_circuit_breaker.last_failure_time = None
    vllm_circuit_breaker.next_attempt_time = None
    
    circuit_breaker_recoveries.labels(service='vllm').inc()
    logger.info("Circuit breaker manually reset to CLOSED")
    
    return {"status": "reset", "new_state": vllm_circuit_breaker.get_status()}

async def try_cpu_fallback(request_data: Dict[str, Any], client_ip: str) -> Optional[Dict[str, Any]]:
    """Attempt to make request to CPU fallback endpoint"""
    if not CPU_FALLBACK_ENABLED:
        logger.info("CPU fallback disabled", client_ip=client_ip)
        return None
    
    cpu_fallback_attempts.inc()
    logger.info("Attempting CPU fallback", client_ip=client_ip, endpoint=VLLM_CPU_ENDPOINT)
    
    try:
        start_time = time.time()
        response = await http_client.post(VLLM_CPU_ENDPOINT, json=request_data, timeout=TIMEOUT)
        duration = time.time() - start_time
        
        if response.status_code == 200:
            cpu_fallback_successes.inc()
            logger.info("CPU fallback successful", duration=duration, client_ip=client_ip)
            return response.json()
        else:
            cpu_fallback_failures.inc()
            logger.error("CPU fallback failed", 
                        status=response.status_code, 
                        text=response.text[:200],
                        client_ip=client_ip)
            return None
            
    except Exception as e:
        cpu_fallback_failures.inc()
        logger.error("CPU fallback error", error=str(e), client_ip=client_ip)
        return None

@app.post("/chat")
async def chat(
    req: ChatRequest,
    request: Request,
    authenticated: bool = Depends(verify_api_key)
):
    """Proxy to vLLM with OpenAI-compatible format, retry logic, and security"""
    start_time = time.time()
    active_connections.inc()
    stream_mode = req.stream
    
    try:
        # Rate limiting
        client_ip = await get_client_ip(request)
        check_rate_limit(client_ip)
        
        # Check cache for non-streaming requests
        cache_key = None
        if not stream_mode:
            # Apply context window management before caching
            managed_messages = manage_context_window(req.messages)
            cache_key = get_cache_key(managed_messages, req.temperature, req.max_tokens)
            cached_response = get_cached_response(cache_key)
            if cached_response:
                chat_requests_total.labels(method='chat', status='cached', stream='false').inc()
                logger.info("Serving cached response", client_ip=client_ip, cache_key=cache_key[:8])
                return cached_response
        else:
            # For streaming, also apply context management
            managed_messages = manage_context_window(req.messages)
        
        # Inject repository context if enabled
        enhanced_messages = req.messages
        if REPO_CONTEXT_ENABLED and context_injector:
            try:
                context_injection_attempts.inc()
                enhanced_messages = context_injector.inject_context(req.messages, REPO_CONTEXT_MAX_LENGTH)
                context_injection_successes.inc()
                
                # Calculate context size for metrics
                context_content = enhanced_messages[-2]['content'] if len(enhanced_messages) > 1 and enhanced_messages[-2]['role'] == 'system' else ''
                context_size_histogram.observe(len(context_content))
                
                logger.info("Repository context injected", 
                           original_messages=len(req.messages),
                           enhanced_messages=len(enhanced_messages),
                           context_size=len(context_content),
                           stream_mode=stream_mode,
                           client_ip=client_ip)
            except Exception as e:
                context_injection_failures.inc()
                logger.error("Failed to inject repository context", 
                           error=str(e), 
                           stream_mode=stream_mode,
                           client_ip=client_ip)
                # Fall back to original messages
                enhanced_messages = req.messages
        
        # Apply context window management to enhanced messages
        managed_messages = manage_context_window(enhanced_messages) if not stream_mode else manage_context_window(req.messages)
        
        # Check circuit breaker before attempting vLLM call
        if not vllm_circuit_breaker.call_allowed():
            circuit_breaker_state.labels(service='vllm').set(
                1 if vllm_circuit_breaker.state == CircuitState.OPEN else 
                2 if vllm_circuit_breaker.state == CircuitState.HALF_OPEN else 0
            )
            chat_requests_total.labels(method='chat', status='circuit_open', stream=str(stream_mode).lower()).inc()
            logger.error("Circuit breaker blocking vLLM call", 
                        state=vllm_circuit_breaker.state.value,
                        failure_count=vllm_circuit_breaker.failure_count,
                        client_ip=client_ip)
            raise HTTPException(503, "Service temporarily unavailable due to repeated failures")
        
        request_data = {
            "model": "llama-3-70b-instruct",
            "messages": managed_messages,
            "temperature": req.temperature,
            "top_p": req.top_p,
            "max_tokens": req.max_tokens,
            "stream": stream_mode,
        }
        
        # Validate request size limits
        validate_request_size(request_data, client_ip)
        
        if stream_mode:
            # Streaming response
            chat_requests_total.labels(method='chat', status='streaming', stream='true').inc()
            return StreamingResponse(
                stream_vllm_response(request_data),
                media_type="text/plain",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "Content-Type": "text/event-stream",
                }
            )
        else:
            # Non-streaming response with retry logic
            last_exception = None
            
            for attempt in range(MAX_RETRIES + 1):
                vllm_start_time = time.time()
                try:
                    response = await http_client.post(VLLM_ENDPOINT, json=request_data)
                    
                    vllm_duration = time.time() - vllm_start_time
                    vllm_request_duration.observe(vllm_duration)
                    
                    if response.status_code == 200:
                        vllm_requests_total.labels(status='success').inc()
                        vllm_circuit_breaker.record_success()
                        
                        # Update circuit breaker metrics
                        circuit_breaker_state.labels(service='vllm').set(
                            1 if vllm_circuit_breaker.state == CircuitState.OPEN else 
                            2 if vllm_circuit_breaker.state == CircuitState.HALF_OPEN else 0
                        )
                        
                        logger.info("Chat request successful", attempt=attempt + 1, client_ip=client_ip, duration=vllm_duration)
                        chat_requests_total.labels(method='chat', status='success', stream='false').inc()
                        
                        # Cache response for non-streaming requests
                        response_data = response.json()
                        if cache_key:
                            cache_response(cache_key, response_data)
                        
                        # Validate and potentially truncate response size
                        response_data = validate_response_size(response_data, client_ip)
                        
                        # Track token usage and costs
                        track_token_usage(response_data)
                        
                        return response_data
                    else:
                        vllm_requests_total.labels(status=f'http_{response.status_code}').inc()
                        vllm_circuit_breaker.record_failure()
                        circuit_breaker_failures.labels(service='vllm').inc()
                        
                        logger.error(
                            "vLLM request failed", 
                            status=response.status_code, 
                            text=response.text,
                            attempt=attempt + 1,
                            client_ip=client_ip,
                            duration=vllm_duration,
                            circuit_state=vllm_circuit_breaker.state.value
                        )
                        last_exception = HTTPException(response.status_code, response.text)
                        
                        # Don't retry on client errors (4xx)
                        if 400 <= response.status_code < 500:
                            break
                            
                except httpx.RequestError as e:
                    vllm_duration = time.time() - vllm_start_time
                    vllm_request_duration.observe(vllm_duration)
                    vllm_requests_total.labels(status='request_error').inc()
                    vllm_circuit_breaker.record_failure()
                    circuit_breaker_failures.labels(service='vllm').inc()
                    
                    logger.error(
                        "Request to vLLM failed", 
                        error=str(e),
                        attempt=attempt + 1,
                        client_ip=client_ip,
                        duration=vllm_duration,
                        circuit_state=vllm_circuit_breaker.state.value
                    )
                    last_exception = HTTPException(503, f"Service unavailable: {e}")
                
                # Wait before retry (except on last attempt)
                if attempt < MAX_RETRIES:
                    await asyncio.sleep(RETRY_DELAY * (2 ** attempt))  # Exponential backoff
            
            # All GPU retries failed, try CPU fallback
            gpu_failures.inc()
            logger.warning("All GPU retries failed, attempting CPU fallback", 
                          max_attempts=MAX_RETRIES + 1, 
                          client_ip=client_ip)
            
            cpu_response = await try_cpu_fallback(request_data, client_ip)
            if cpu_response:
                chat_requests_total.labels(method='chat', status='cpu_fallback', stream='false').inc()
                # Validate and potentially truncate response size for CPU fallback
                cpu_response = validate_response_size(cpu_response, client_ip)
                # Track token usage for CPU fallback
                track_token_usage(cpu_response)
                return cpu_response
            
            logger.error("CPU fallback also failed", client_ip=client_ip)
            chat_requests_total.labels(method='chat', status='failed', stream='false').inc()
            raise last_exception
    
    finally:
        duration = time.time() - start_time
        chat_request_duration.labels(stream=str(stream_mode).lower()).observe(duration)
        active_connections.dec()

@app.get("/repository/context")
async def get_repository_context():
    """Get current repository context information"""
    if not REPO_CONTEXT_ENABLED or not context_injector:
        raise HTTPException(404, "Repository context is disabled")
    
    try:
        context = context_injector.analyzer.analyze_repository()
        
        return {
            "repository_root": context.root_path,
            "total_files": len(context.files),
            "languages": list(context.languages),
            "file_tree": context.structure,
            "dependencies": context.dependencies,
            "summary": {
                "python_files": len([f for f in context.files if f.language == 'Python']),
                "javascript_files": len([f for f in context.files if f.language in ['JavaScript', 'TypeScript']]),
                "other_files": len([f for f in context.files if f.language not in ['Python', 'JavaScript', 'TypeScript']])
            }
        }
    except Exception as e:
        logger.error("Failed to get repository context", error=str(e))
        raise HTTPException(500, f"Failed to analyze repository: {str(e)}")

@app.get("/repository/search")
async def search_repository(q: str, max_files: int = 10):
    """Search repository for relevant files based on query"""
    if not REPO_CONTEXT_ENABLED or not context_injector:
        raise HTTPException(503, "Repository context is not enabled")
    
    try:
        results = context_injector.analyzer.get_context_for_query(q, max_files)
        return {
            "query": q,
            "max_files": max_files,
            "results": results
        }
    except Exception as e:
        logger.error("Failed to search repository", error=str(e), query=q)
        raise HTTPException(500, f"Failed to search repository: {str(e)}")

# Multi-file generation endpoints
class MultiFileGenerationRequest(BaseModel):
    """Request model for multi-file generation"""
    type: str  # component, api, service, library, config
    name: str
    description: str
    files: List[Dict[str, str]]  # List of {path, content, language, description}
    dependencies: List[str] = []
    output_dir: str = "."
    overwrite: bool = False

@app.post("/generate/multi-file")
async def generate_multi_file(
    req: MultiFileGenerationRequest,
    request: Request,
    authenticated: bool = Depends(verify_api_key)
):
    """Generate multiple related files"""
    if not multi_file_generator:
        raise HTTPException(503, "Multi-file generator is not available")
    
    client_ip = await get_client_ip(request)
    
    try:
        # Convert request type
        try:
            gen_type = GenerationType(req.type.lower())
        except ValueError:
            raise HTTPException(400, f"Invalid generation type: {req.type}. Must be one of: {[t.value for t in GenerationType]}")
        
        # Convert file templates
        file_templates = []
        for file_dict in req.files:
            template = FileTemplate(
                path=file_dict.get('path', ''),
                content=file_dict.get('content', ''),
                language=file_dict.get('language', ''),
                description=file_dict.get('description', '')
            )
            file_templates.append(template)
        
        # Create generation request
        generation_request = GenerationRequest(
            type=gen_type,
            name=req.name,
            description=req.description,
            files=file_templates,
            dependencies=req.dependencies,
            output_dir=req.output_dir,
            overwrite=req.overwrite
        )
        
        # Generate files
        result = multi_file_generator.generate(generation_request)
        
        logger.info("Multi-file generation request completed",
                   type=req.type,
                   name=req.name,
                   files_requested=len(req.files),
                   files_generated=len(result.generated_files),
                   client_ip=client_ip)
        
        return {
            "success": result.success,
            "generated_files": result.generated_files,
            "skipped_files": result.skipped_files,
            "errors": result.errors,
            "warnings": result.warnings
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Multi-file generation failed", 
                   error=str(e),
                   type=req.type,
                   name=req.name,
                   client_ip=client_ip)
        raise HTTPException(500, f"Multi-file generation failed: {str(e)}")

@app.get("/generate/templates")
async def get_generation_templates():
    """Get available generation templates and types"""
    return {
        "types": [
            {
                "value": t.value,
                "description": t.value.capitalize()
            }
            for t in GenerationType
        ],
        "example_requests": {
            "component": {
                "type": "component",
                "name": "UserProfile",
                "description": "A user profile component with avatar and details",
                "files": [
                    {
                        "path": "components/UserProfile.jsx",
                        "content": "import React from 'react';\n\nexport const {{Name}} = () => {\n  return <div>{{description}}</div>;\n};",
                        "language": "javascript",
                        "description": "Main component file"
                    },
                    {
                        "path": "components/UserProfile.module.css",
                        "content": ".{{name}} {\n  /* styles here */\n}",
                        "language": "css",
                        "description": "Component styles"
                    }
                ],
                "dependencies": ["react"],
                "output_dir": "src"
            },
            "api": {
                "type": "api",
                "name": "UserAPI",
                "description": "REST API for user management",
                "files": [
                    {
                        "path": "routes/users.js",
                        "content": "const express = require('express');\nconst router = express.Router();\n\nrouter.get('/', (req, res) => {\n  res.json({ message: '{{description}}' });\n});\n\nmodule.exports = router;",
                        "language": "javascript",
                        "description": "API routes"
                    }
                ],
                "dependencies": ["express"],
                "output_dir": "api"
            }
        }
    }

# IDE integration endpoints
@app.post("/ide/integration/vscode")
async def generate_vscode_extension(
    request: Request,
    authenticated: bool = Depends(verify_api_key)
):
    """Generate VS Code extension"""
    if not ide_manager:
        raise HTTPException(503, "IDE integration manager is not available")
    
    client_ip = await get_client_ip(request)
    
    try:
        config = ide_manager.generate_vscode_extension()
        
        logger.info("VS Code extension generated", client_ip=client_ip)
        
        return {
            "success": True,
            "config": config.config,
            "install_instructions": config.install_instructions,
            "files_created": [
                ".vscode/package.json",
                ".vscode/src/extension.ts",
                ".vscode/tsconfig.json"
            ]
        }
    except Exception as e:
        logger.error("Failed to generate VS Code extension", error=str(e), client_ip=client_ip)
        raise HTTPException(500, f"Failed to generate VS Code extension: {str(e)}")

@app.post("/ide/integration/lsp")
async def generate_lsp_config(
    request: Request,
    authenticated: bool = Depends(verify_api_key)
):
    """Generate Language Server Protocol configuration"""
    if not ide_manager:
        raise HTTPException(503, "IDE integration manager is not available")
    
    client_ip = await get_client_ip(request)
    
    try:
        config = ide_manager.generate_language_server_config()
        
        logger.info("LSP configuration generated", client_ip=client_ip)
        
        return {
            "success": True,
            "config": config.config,
            "install_instructions": config.install_instructions,
            "files_created": [
                "lsp_server.py"
            ]
        }
    except Exception as e:
        logger.error("Failed to generate LSP configuration", error=str(e), client_ip=client_ip)
        raise HTTPException(500, f"Failed to generate LSP configuration: {str(e)}")

@app.post("/ide/integration/vim")
async def generate_vim_config(
    request: Request,
    authenticated: bool = Depends(verify_api_key)
):
    """Generate Vim/Neovim configuration"""
    if not ide_manager:
        raise HTTPException(503, "IDE integration manager is not available")
    
    client_ip = await get_client_ip(request)
    
    try:
        config = ide_manager.generate_vim_config()
        
        logger.info("Vim configuration generated", client_ip=client_ip)
        
        return {
            "success": True,
            "config": config.config,
            "install_instructions": config.install_instructions,
            "files_created": [
                ".vim/plugin/offline_assistant.vim"
            ]
        }
    except Exception as e:
        logger.error("Failed to generate Vim configuration", error=str(e), client_ip=client_ip)
        raise HTTPException(500, f"Failed to generate Vim configuration: {str(e)}")

@app.post("/ide/integration/emacs")
async def generate_emacs_config(
    request: Request,
    authenticated: bool = Depends(verify_api_key)
):
    """Generate Emacs configuration"""
    if not ide_manager:
        raise HTTPException(503, "IDE integration manager is not available")
    
    client_ip = await get_client_ip(request)
    
    try:
        config = ide_manager.generate_emacs_config()
        
        logger.info("Emacs configuration generated", client_ip=client_ip)
        
        return {
            "success": True,
            "config": config.config,
            "install_instructions": config.install_instructions,
            "files_created": [
                ".emacs.d/lisp/offline-assistant.el"
            ]
        }
    except Exception as e:
        logger.error("Failed to generate Emacs configuration", error=str(e), client_ip=client_ip)
        raise HTTPException(500, f"Failed to generate Emacs configuration: {str(e)}")

@app.get("/ide/integrations")
async def list_ide_integrations():
    """List all available IDE integrations"""
    return {
        "integrations": [
            {
                "id": "vscode",
                "name": "Visual Studio Code",
                "description": "Full-featured extension with chat, code generation, and refactoring",
                "features": ["chat", "completion", "hover", "code-actions", "refactoring"],
                "endpoint": "/ide/integration/vscode"
            },
            {
                "id": "lsp",
                "name": "Language Server Protocol",
                "description": "Standard LSP server for any LSP-compatible editor",
                "features": ["completion", "hover", "code-actions", "symbols"],
                "endpoint": "/ide/integration/lsp"
            },
            {
                "id": "vim",
                "name": "Vim/Neovim",
                "description": "Plugin for Vim and Neovim editors",
                "features": ["chat", "generation", "explanation"],
                "endpoint": "/ide/integration/vim"
            },
            {
                "id": "emacs",
                "name": "Emacs",
                "description": "Package for Emacs editor",
                "features": ["chat", "generation", "explanation", "refactoring"],
                "endpoint": "/ide/integration/emacs"
            }
        ]
    }

# Fine-tuning endpoints
class FineTuningRequest(BaseModel):
    """Request model for fine-tuning"""
    dataset_name: str
    model_name: str = "meta-llama/Llama-2-7b-hf"
    lora_r: int = 16
    lora_alpha: int = 32
    learning_rate: float = 2e-4
    num_train_epochs: int = 3
    per_device_batch_size: int = 4
    max_seq_length: int = 512
    use_4bit: bool = True

class DatasetBuildRequest(BaseModel):
    """Request model for dataset building"""
    repo_path: str
    language: str  # python, javascript
    dataset_name: Optional[str] = None

@app.post("/fine-tuning/start")
async def start_fine_tuning(
    req: FineTuningRequest,
    request: Request,
    authenticated: bool = Depends(verify_api_key)
):
    """Start QLoRA fine-tuning job"""
    client_ip = await get_client_ip(request)
    
    try:
        # Create fine-tuning config
        config = FineTuningConfig(
            model_name=req.model_name,
            lora_r=req.lora_r,
            lora_alpha=req.lora_alpha,
            learning_rate=req.learning_rate,
            num_train_epochs=req.num_train_epochs,
            per_device_train_batch_size=req.per_device_batch_size,
            max_seq_length=req.max_seq_length,
            use_4bit=req.use_4bit
        )
        
        # Initialize trainer
        trainer = QLoRATrainer(config)
        
        # Run training in background
        import asyncio
        loop = asyncio.get_event_loop()
        
        def run_training():
            return trainer.train(req.dataset_name)
        
        # Start training asynchronously
        training_task = loop.run_in_executor(None, run_training)
        
        logger.info("Fine-tuning job started",
                   dataset=req.dataset_name,
                   model=req.model_name,
                   client_ip=client_ip)
        
        return {
            "status": "started",
            "dataset": req.dataset_name,
            "model": req.model_name,
            "config": {
                "lora_r": req.lora_r,
                "lora_alpha": req.lora_alpha,
                "learning_rate": req.learning_rate,
                "num_epochs": req.num_train_epochs,
                "use_4bit": req.use_4bit
            }
        }
        
    except Exception as e:
        logger.error("Failed to start fine-tuning", error=str(e), client_ip=client_ip)
        raise HTTPException(500, f"Failed to start fine-tuning: {str(e)}")

@app.post("/fine-tuning/dataset/build")
async def build_dataset(
    req: DatasetBuildRequest,
    request: Request,
    authenticated: bool = Depends(verify_api_key)
):
    """Build dataset from repository for fine-tuning"""
    client_ip = await get_client_ip(request)
    
    try:
        # Validate language
        if req.language not in ["python", "javascript"]:
            raise HTTPException(400, f"Unsupported language: {req.language}")
        
        # Initialize dataset builder
        builder = DatasetBuilder()
        
        # Build dataset
        if req.language == "python":
            dataset_path = builder.build_python_dataset(req.repo_path)
        else:  # javascript
            dataset_path = builder.build_javascript_dataset(req.repo_path)
        
        logger.info("Dataset built successfully",
                   language=req.language,
                   repo_path=req.repo_path,
                   dataset_path=dataset_path,
                   client_ip=client_ip)
        
        return {
            "success": True,
            "language": req.language,
            "dataset_path": dataset_path,
            "repo_path": req.repo_path
        }
        
    except Exception as e:
        logger.error("Failed to build dataset", error=str(e), client_ip=client_ip)
        raise HTTPException(500, f"Failed to build dataset: {str(e)}")

@app.get("/fine-tuning/models")
async def list_fine_tuned_models():
    """List all fine-tuned models"""
    models_dir = Path("./fine_tuned_models")
    
    if not models_dir.exists():
        return {"models": []}
    
    models = []
    for model_dir in models_dir.iterdir():
        if model_dir.is_dir():
            # Try to load config
            config_file = model_dir / "adapter_config.json"
            config = {}
            if config_file.exists():
                try:
                    config = json.loads(config_file.read_text())
                except:
                    pass
            
            models.append({
                "name": model_dir.name,
                "path": str(model_dir),
                "config": config,
                "created": datetime.fromtimestamp(model_dir.stat().st_ctime).isoformat()
            })
    
    return {"models": models}

@app.post("/fine-tuning/evaluate")
async def evaluate_model(
    request: Request,
    model_path: str = "",
    authenticated: bool = Depends(verify_api_key)
):
    """Evaluate fine-tuned model"""
    client_ip = await get_client_ip(request)
    
    try:
        # Initialize trainer with default config
        config = FineTuningConfig()
        trainer = QLoRATrainer(config)
        
        # Load test dataset (simplified)
        from datasets import Dataset
        test_data = [
            {"instruction": "Write a hello world function", "response": "def hello_world():\n    print('Hello, World!')"},
            {"instruction": "Create a class for a person", "response": "class Person:\n    def __init__(self, name):\n        self.name = name"}
        ]
        test_dataset = Dataset.from_list(test_data)
        
        # Evaluate model
        metrics = trainer.evaluate(model_path, test_dataset)
        
        logger.info("Model evaluation completed",
                   model_path=model_path,
                   eval_loss=metrics.get('eval_loss'),
                   perplexity=metrics.get('perplexity'),
                   client_ip=client_ip)
        
        return {
            "model_path": model_path,
            "metrics": metrics
        }
        
    except Exception as e:
        logger.error("Failed to evaluate model", error=str(e), client_ip=client_ip)
        raise HTTPException(500, f"Failed to evaluate model: {str(e)}")

@app.post("/fine-tuning/generate")
async def generate_with_fine_tuned(
    request: Request,
    model_path: str = "",
    prompt: str = "",
    max_length: int = 200,
    authenticated: bool = Depends(verify_api_key)
):
    """Generate text with fine-tuned model"""
    client_ip = await get_client_ip(request)
    
    try:
        # Initialize trainer
        config = FineTuningConfig()
        trainer = QLoRATrainer(config)
        
        # Generate sample
        generated_text = trainer.generate_sample(model_path, prompt, max_length)
        
        logger.info("Generation completed",
                   model_path=model_path,
                   prompt_length=len(prompt),
                   generated_length=len(generated_text),
                   client_ip=client_ip)
        
        return {
            "model_path": model_path,
            "prompt": prompt,
            "generated_text": generated_text
        }
        
    except Exception as e:
        logger.error("Failed to generate with fine-tuned model", error=str(e), client_ip=client_ip)
        raise HTTPException(500, f"Failed to generate: {str(e)}")

# Model routing endpoints
class RoutingRequest(BaseModel):
    """Request model for task routing"""
    prompt: str
    context: Optional[str] = None
    preferred_model: Optional[str] = None

@app.post("/routing/route")
async def route_task(
    req: RoutingRequest,
    request: Request,
    authenticated: bool = Depends(verify_api_key)
):
    """Route a task to the best available model"""
    client_ip = await get_client_ip(request)
    
    if not model_router:
        raise HTTPException(503, "Model router is not available")
    
    try:
        # Route the task
        selected_model, score = model_router.route_task(
            req.prompt, 
            req.context, 
            req.preferred_model
        )
        
        logger.info("Task routed",
                   model=selected_model.name,
                   score=score,
                   client_ip=client_ip)
        
        return {
            "selected_model": {
                "name": selected_model.name,
                "path": selected_model.path,
                "type": selected_model.model_type,
                "quality_score": selected_model.quality_score,
                "speed": selected_model.speed
            },
            "routing_score": score,
            "task_features": {
                "task_type": "classified",
                "complexity": "assessed",
                "language": "detected"
            }
        }
        
    except Exception as e:
        logger.error("Failed to route task", error=str(e), client_ip=client_ip)
        raise HTTPException(500, f"Failed to route task: {str(e)}")

@app.get("/routing/models")
async def list_available_models():
    """List all available models"""
    if not model_router:
        raise HTTPException(503, "Model router is not available")
    
    models = model_router.list_available_models()
    
    return {
        "models": [
            {
                "name": model.name,
                "path": model.path,
                "type": model.model_type,
                "supported_languages": [lang.value for lang in model.supported_languages],
                "supported_tasks": [task.value for task in model.supported_tasks],
                "max_context": model.max_context,
                "speed": model.speed,
                "quality_score": model.quality_score,
                "memory_usage": model.memory_usage,
                "is_available": model.is_available,
                "last_used": model.last_used.isoformat() if model.last_used else None
            }
            for model in models
        ]
    }

@app.get("/routing/models/{model_id}")
async def get_model_info(model_id: str):
    """Get detailed information about a specific model"""
    if not model_router:
        raise HTTPException(503, "Model router is not available")
    
    model = model_router.get_model_info(model_id)
    
    if not model:
        raise HTTPException(404, f"Model {model_id} not found")
    
    return {
        "name": model.name,
        "path": model.path,
        "type": model.model_type,
        "supported_languages": [lang.value for lang in model.supported_languages],
        "supported_tasks": [task.value for task in model.supported_tasks],
        "max_context": model.max_context,
        "speed": model.speed,
        "quality_score": model.quality_score,
        "memory_usage": model.memory_usage,
        "is_available": model.is_available,
        "last_used": model.last_used.isoformat() if model.last_used else None
    }

@app.post("/routing/models/{model_id}/status")
async def update_model_status(
    model_id: str,
    is_available: bool,
    request: Request,
    authenticated: bool = Depends(verify_api_key)
):
    """Update model availability status"""
    client_ip = await get_client_ip(request)
    
    if not model_router:
        raise HTTPException(503, "Model router is not available")
    
    try:
        model_router.update_model_status(model_id, is_available)
        
        logger.info("Model status updated",
                   model_id=model_id,
                   available=is_available,
                   client_ip=client_ip)
        
        return {
            "model_id": model_id,
            "is_available": is_available,
            "updated": True
        }
        
    except Exception as e:
        logger.error("Failed to update model status", error=str(e), client_ip=client_ip)
        raise HTTPException(500, f"Failed to update model status: {str(e)}")

@app.post("/routing/classify")
async def classify_task(
    req: RoutingRequest,
    request: Request,
    authenticated: bool = Depends(verify_api_key)
):
    """Classify a task without routing (for analysis)"""
    client_ip = await get_client_ip(request)
    
    if not model_router:
        raise HTTPException(503, "Model router is not available")
    
    try:
        # Classify the task
        features = model_router.classifier.classify_task(req.prompt, req.context)
        
        logger.info("Task classified",
                   task_type=features.task_type.value,
                   complexity=features.complexity.value,
                   language=features.language.value,
                   confidence=features.confidence,
                   client_ip=client_ip)
        
        return {
            "task_type": features.task_type.value,
            "complexity": features.complexity.value,
            "language": features.language.value,
            "context_length": features.context_length,
            "has_code_blocks": features.has_code_blocks,
            "num_functions": features.num_functions,
            "num_classes": features.num_classes,
            "num_imports": features.num_imports,
            "keywords": features.keywords,
            "confidence": features.confidence
        }
        
    except Exception as e:
        logger.error("Failed to classify task", error=str(e), client_ip=client_ip)
        raise HTTPException(500, f"Failed to classify task: {str(e)}")

@app.get("/metrics")
async def metrics():
    """Expose Prometheus metrics"""
    try:
        # Get vLLM metrics if available
        vllm_metrics = ""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get("http://localhost:8000/metrics")
                if response.status_code == 200:
                    vllm_metrics = response.text
        except Exception:
            pass
        
        # Combine our metrics with vLLM metrics
        our_metrics = generate_latest().decode('utf-8')
        
        if vllm_metrics:
            combined_metrics = vllm_metrics + "\n" + our_metrics
        else:
            combined_metrics = our_metrics
            
        return Response(content=combined_metrics, media_type=CONTENT_TYPE_LATEST)
    except Exception as e:
        logger.error("Failed to generate metrics", error=str(e))
        return Response(content="metrics_unavailable", media_type="text/plain")

if __name__ == "__main__":
    import uvicorn
    logger.info(
        "Starting server",
        host=API_HOST,
        port=API_PORT,
        workers=API_WORKERS,
        vllm_endpoint=VLLM_ENDPOINT,
        model=MODEL_NAME
    )
    uvicorn.run(app, host=API_HOST, port=API_PORT, workers=API_WORKERS)
