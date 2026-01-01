#!/bin/bash

# Dynamic scaling script for vLLM based on load
# Monitors request queue and adjusts tensor parallelism

set -e

API_BASE="${API_BASE:-http://localhost:9000}"
METRICS_ENDPOINT="${METRICS_ENDPOINT:-http://localhost:9090}"
HIGH_LOAD_THRESHOLD="${HIGH_LOAD_THRESHOLD:-10}"  # Active connections
LOW_LOAD_THRESHOLD="${LOW_LOAD_THRESHOLD:-2}"     # Active connections
CHECK_INTERVAL="${CHECK_INTERVAL:-30}"              # Seconds
MAX_PARALLELISM="${MAX_PARALLELISM:-4}"
MIN_PARALLELISM="${MIN_PARALLELISM:-1}"

CURRENT_PARALLELISM=$MIN_PARALLELISM
COMPOSE_FILE="docker-compose.yml"

echo "Starting dynamic scaling monitor..."
echo "High load threshold: $HIGH_LOAD_THRESHOLD"
echo "Low load threshold: $LOW_LOAD_THRESHOLD"
echo "Check interval: $CHECK_INTERVAL seconds"

while true; do
    # Get current active connections from metrics
    ACTIVE_CONNECTIONS=$(curl -s "$API_BASE/metrics" | grep "active_connections" | awk '{print $2}' || echo "0")
    
    echo "$(date): Active connections: $ACTIVE_CONNECTIONS, Current parallelism: $CURRENT_PARALLELISM"
    
    # Scale up if needed
    if [ "$ACTIVE_CONNECTIONS" -gt "$HIGH_LOAD_THRESHOLD" ] && [ "$CURRENT_PARALLELISM" -lt "$MAX_PARALLELISM" ]; then
        NEW_PARALLELISM=$((CURRENT_PARALLELISM + 1))
        echo "Scaling up to tensor parallelism: $NEW_PARALLELISM"
        
        # Update docker-compose.yml
        sed -i "s/TENSOR_PARALLEL_SIZE=.*/TENSOR_PARALLEL_SIZE=$NEW_PARALLELISM/" .env
        
        # Restart vLLM service with new configuration
        docker-compose restart vllm
        
        CURRENT_PARALLELISM=$NEW_PARALLELISM
        echo "Scale up completed"
        
    # Scale down if needed
    elif [ "$ACTIVE_CONNECTIONS" -lt "$LOW_LOAD_THRESHOLD" ] && [ "$CURRENT_PARALLELISM" -gt "$MIN_PARALLELISM" ]; then
        NEW_PARALLELISM=$((CURRENT_PARALLELISM - 1))
        echo "Scaling down to tensor parallelism: $NEW_PARALLELISM"
        
        # Update docker-compose.yml
        sed -i "s/TENSOR_PARALLEL_SIZE=.*/TENSOR_PARALLEL_SIZE=$NEW_PARALLELISM/" .env
        
        # Restart vLLM service with new configuration
        docker-compose restart vllm
        
        CURRENT_PARALLELISM=$NEW_PARALLELISM
        echo "Scale down completed"
    fi
    
    sleep $CHECK_INTERVAL
done
