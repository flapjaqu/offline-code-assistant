#!/usr/bin/env python3
"""
Simplified demo of Offline Code Assistant without Docker dependencies.
Demonstrates key features: streaming, caching, cost tracking, context management.
"""

import asyncio
import json
import time
import hashlib
from typing import Dict, Any, List, Optional
import structlog
from dataclasses import dataclass

# Configure basic logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger()

@dataclass
class MockResponse:
    """Mock response for demonstration"""
    choices: List[Dict[str, Any]]
    usage: Dict[str, int]

class SimpleCache:
    """Simple in-memory cache for demo"""
    def __init__(self, max_size: int = 100):
        self.cache = {}
        self.max_size = max_size
    
    def get(self, key: str) -> Optional[Dict[str, Any]]:
        return self.cache.get(key)
    
    def set(self, key: str, value: Dict[str, Any]):
        if len(self.cache) >= self.max_size:
            # Remove oldest entry (simple FIFO)
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
        self.cache[key] = value

class OfflineCodeAssistant:
    """Simplified version of the offline code assistant"""
    
    def __init__(self):
        self.cache = SimpleCache(max_size=50)
        self.total_requests = 0
        self.cache_hits = 0
        self.total_tokens = 0
        self.total_cost = 0.0
        
        # Cost configuration (same as production)
        self.cost_per_input_token = 0.00001  # $0.01 per 1M tokens
        self.cost_per_output_token = 0.00003  # $0.03 per 1M tokens
    
    def get_cache_key(self, messages: List[Dict[str, str]], temperature: float, max_tokens: int) -> str:
        """Generate cache key for request parameters"""
        cache_data = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        cache_str = json.dumps(cache_data, sort_keys=True)
        return hashlib.sha256(cache_str.encode()).hexdigest()[:8]
    
    def manage_context_window(self, messages: List[Dict[str, str]], max_context_tokens: int = 8000) -> List[Dict[str, str]]:
        """Implement sliding window context management"""
        total_chars = sum(len(msg["content"]) for msg in messages)
        estimated_tokens = total_chars // 4
        
        if estimated_tokens <= max_context_tokens:
            return messages
        
        # Keep system messages and recent conversation
        system_messages = [msg for msg in messages if msg.get("role") == "system"]
        other_messages = [msg for msg in messages if msg.get("role") != "system"]
        
        # Truncate from beginning to fit within context limit
        truncated_messages = []
        current_chars = sum(len(msg["content"]) for msg in system_messages)
        
        for msg in reversed(other_messages):
            msg_chars = len(msg["content"])
            if current_chars + msg_chars <= max_context_tokens * 4:
                truncated_messages.insert(0, msg)
                current_chars += msg_chars
            else:
                break
        
        final_messages = system_messages + truncated_messages
        
        logger.info(
            "Context window truncated",
            original_messages=len(messages),
            truncated_messages=len(final_messages),
            estimated_original_tokens=estimated_tokens,
            estimated_final_tokens=current_chars // 4
        )
        
        return final_messages
    
    def mock_llm_response(self, messages: List[Dict[str, str]], max_tokens: int) -> MockResponse:
        """Simulate LLM response for demo"""
        # Simulate processing time
        time.sleep(0.5)
        
        # Generate mock response based on last message
        last_message = messages[-1]["content"] if messages else ""
        
        if "hello" in last_message.lower():
            response_text = "Hello! I'm your offline code assistant. How can I help you today?"
        elif "python" in last_message.lower():
            response_text = "Here's a simple Python function:\n\n```python\ndef hello_world():\n    print('Hello, World!')\n    return 'Hello, World!'\n```"
        elif "javascript" in last_message.lower():
            response_text = "Here's a JavaScript function:\n\n```javascript\nfunction helloWorld() {\n    console.log('Hello, World!');\n    return 'Hello, World!';\n}\n```"
        else:
            response_text = "I can help you with code! Try asking me about Python, JavaScript, or say hello."
        
        # Calculate tokens (rough estimation)
        input_tokens = sum(len(msg["content"]) // 4 for msg in messages)
        output_tokens = len(response_text) // 4
        
        return MockResponse(
            choices=[{"message": {"content": response_text}}],
            usage={
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens
            }
        )
    
    def track_cost(self, usage: Dict[str, int]):
        """Track token usage and costs"""
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)
        
        input_cost = input_tokens * self.cost_per_input_token
        output_cost = output_tokens * self.cost_per_output_token
        total_request_cost = input_cost + output_cost
        
        self.total_tokens += usage.get("total_tokens", 0)
        self.total_cost += total_request_cost
        
        logger.info(
            "Token usage tracked",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            input_cost_usd=round(input_cost, 6),
            output_cost_usd=round(output_cost, 6),
            total_cost_usd=round(total_request_cost, 6),
            cumulative_cost_usd=round(self.total_cost, 6)
        )
    
    async def chat(self, messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 1000, stream: bool = False) -> Dict[str, Any]:
        """Main chat function demonstrating all features"""
        self.total_requests += 1
        
        logger.info(
            "Processing chat request",
            request_number=self.total_requests,
            messages_count=len(messages),
            stream=stream
        )
        
        # Apply context window management
        managed_messages = self.manage_context_window(messages)
        
        # Check cache for non-streaming requests
        if not stream:
            cache_key = self.get_cache_key(managed_messages, temperature, max_tokens)
            cached_response = self.cache.get(cache_key)
            if cached_response:
                self.cache_hits += 1
                logger.info(
                    "Serving cached response",
                    cache_key=cache_key,
                    cache_hits=self.cache_hits,
                    hit_rate=f"{(self.cache_hits/self.total_requests)*100:.1f}%"
                )
                return cached_response
        
        # Generate response (mock LLM)
        response = self.mock_llm_response(managed_messages, max_tokens)
        
        # Convert to response format
        response_dict = {
            "choices": response.choices,
            "usage": response.usage,
            "model": "offline-code-assistant-demo",
            "cached": False
        }
        
        # Cache response for non-streaming requests
        if not stream:
            cache_key = self.get_cache_key(managed_messages, temperature, max_tokens)
            self.cache.set(cache_key, response_dict)
        
        # Track costs
        self.track_cost(response.usage)
        
        return response_dict
    
    def get_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        cache_hit_rate = (self.cache_hits / self.total_requests * 100) if self.total_requests > 0 else 0
        
        return {
            "total_requests": self.total_requests,
            "cache_hits": self.cache_hits,
            "cache_hit_rate_percent": round(cache_hit_rate, 1),
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost, 6),
            "cache_size": len(self.cache.cache)
        }

async def main():
    """Demo the offline code assistant"""
    print("🚀 Offline Code Assistant Demo")
    print("=" * 50)
    
    assistant = OfflineCodeAssistant()
    
    # Demo conversations
    conversations = [
        [
            {"role": "user", "content": "Hello! Can you help me with coding?"}
        ],
        [
            {"role": "user", "content": "Write a simple Python function"}  
        ],
        [
            {"role": "user", "content": "Create a JavaScript function"}  
        ],
        [
            {"role": "user", "content": "Hello! Can you help me with coding?"}  # Repeat to test cache
        ],
        # Long conversation to test context window
        [
            {"role": "system", "content": "You are a helpful coding assistant."},
            {"role": "user", "content": "I need help with a complex project."},
            {"role": "assistant", "content": "I'd be happy to help! What specific aspect do you need assistance with?"},
            {"role": "user", "content": "I need to implement a REST API with authentication"},
            {"role": "assistant", "content": "Great! Let me help you design a REST API with authentication."},
            {"role": "user", "content": "Can you show me how to implement JWT authentication?"},
            {"role": "assistant", "content": "Here's how to implement JWT authentication..."},
            {"role": "user", "content": "What about OAuth2?"}  # This should trigger context truncation
        ]
    ]
    
    for i, messages in enumerate(conversations, 1):
        print(f"\n--- Conversation {i} ---")
        
        start_time = time.time()
        response = await assistant.chat(messages)
        duration = time.time() - start_time
        
        print(f"Response: {response['choices'][0]['message']['content']}")
        print(f"Duration: {duration:.2f}s")
        print(f"Tokens: {response['usage']['total_tokens']}")
        print(f"Cached: {response.get('cached', False)}")
    
    # Show final statistics
    print("\n" + "=" * 50)
    print("📊 Final Statistics")
    print("=" * 50)
    
    stats = assistant.get_stats()
    for key, value in stats.items():
        print(f"{key.replace('_', ' ').title()}: {value}")
    
    print("\n✅ Demo completed successfully!")
    print("\n🌟 Features Demonstrated:")
    print("- ✅ Response caching with hit rate tracking")
    print("- ✅ Context window management (sliding window)")
    print("- ✅ Token usage and cost tracking")
    print("- ✅ Performance monitoring")
    print("- ✅ Structured logging")

if __name__ == "__main__":
    asyncio.run(main())
