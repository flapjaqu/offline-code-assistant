#!/usr/bin/env python3
"""
Automatic quantization selection based on available GPU memory and model requirements.
"""

import subprocess
import re
import os
from typing import Dict, Any

def get_gpu_memory_info() -> Dict[str, int]:
    """Get GPU memory information using nvidia-smi"""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.total,memory.used,memory.free', 
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, check=True
        )
        
        memory_info = result.stdout.strip().split(', ')
        total_mb = int(memory_info[0])
        used_mb = int(memory_info[1])
        free_mb = int(memory_info[2])
        
        return {
            'total_mb': total_mb,
            'used_mb': used_mb,
            'free_mb': free_mb,
            'total_gb': total_mb // 1024,
            'used_gb': used_mb // 1024,
            'free_gb': free_mb // 1024
        }
    except (subprocess.CalledProcessError, FileNotFoundError):
        # Fallback for systems without nvidia-smi
        return {
            'total_mb': 0,
            'used_mb': 0,
            'free_mb': 0,
            'total_gb': 0,
            'used_gb': 0,
            'free_gb': 0
        }

def estimate_model_memory_requirements(model_name: str, quantization: str) -> int:
    """Estimate VRAM requirements in GB for different quantizations"""
    # Base requirements for 70B model (approximate)
    base_requirements = {
        'fp32': 140,  # Full precision
        'fp16': 70,   # Half precision
        'int8': 35,    # 8-bit quantization
        'int4': 18,    # 4-bit quantization (GPTQ/AWQ)
        'gptq': 18,    # GPTQ 4-bit
        'awq': 18,     # AWQ 4-bit
    }
    
    return base_requirements.get(quantization.lower(), 70)

def select_optimal_quantization(model_name: str = "Llama-3-70B-Instruct") -> str:
    """Select optimal quantization based on available GPU memory"""
    gpu_info = get_gpu_memory_info()
    
    if gpu_info['total_gb'] == 0:
        print("Warning: Could not detect GPU memory, using default quantization")
        return "half"
    
    print(f"GPU Memory: {gpu_info['total_gb']}GB total, {gpu_info['free_gb']}GB free")
    
    # Try quantizations from most efficient to least efficient
    quantizations = ['gptq', 'int4', 'int8', 'half', 'float32']
    
    for quant in quantizations:
        required_gb = estimate_model_memory_requirements(model_name, quant)
        
        # Leave 20% memory buffer
        available_gb = gpu_info['free_gb'] * 0.8
        
        if required_gb <= available_gb:
            print(f"Selected {quant} quantization (requires {required_gb}GB, {available_gb:.1f}GB available)")
            return quant
    
    # Fallback to least memory-intensive option
    print("Warning: Insufficient GPU memory for optimal performance, using 4-bit quantization")
    return "gptq"

def get_vllm_dtype_argument(quantization: str) -> str:
    """Convert quantization name to vLLM dtype argument"""
    dtype_mapping = {
        'float32': 'float32',
        'fp32': 'float32',
        'float16': 'half',
        'fp16': 'half',
        'half': 'half',
        'int8': 'int8',
        'gptq': 'half',  # GPTQ models use half precision for inference
        'awq': 'half',   # AWQ models use half precision for inference
        'int4': 'half'
    }
    
    return dtype_mapping.get(quantization.lower(), 'half')

def update_env_file(quantization: str):
    """Update .env file with selected quantization"""
    env_file = '.env'
    dtype = get_vllm_dtype_argument(quantization)
    
    # Read existing .env file
    env_vars = {}
    if os.path.exists(env_file):
        with open(env_file, 'r') as f:
            for line in f:
                if '=' in line and not line.startswith('#'):
                    key, value = line.strip().split('=', 1)
                    env_vars[key] = value
    
    # Update quantization settings
    env_vars['MODEL_QUANTIZATION'] = quantization
    env_vars['MODEL_DTYPE'] = dtype
    
    # Write back to .env file
    with open(env_file, 'w') as f:
        for key, value in env_vars.items():
            f.write(f"{key}={value}\n")
    
    print(f"Updated {env_file} with quantization: {quantization}, dtype: {dtype}")

if __name__ == "__main__":
    model_name = os.getenv("MODEL_NAME", "Llama-3-70B-Instruct")
    quantization = select_optimal_quantization(model_name)
    update_env_file(quantization)
