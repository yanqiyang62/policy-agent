#!/bin/bash
export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29501
export CUDA_VISIBLE_DEVICES=3
# export NCCL_SOCKET_IFNAME=eth0
# export GLOO_SOCKET_IFNAME=eth0
# --model "/opt/nlp/MODELS/Qwen/Qwen3-4B" \
trl vllm-serve \
    --model "/data6/models/Qwen3-8B-nothink" \
    --tensor-parallel-size 1 \
    --port 8887 \
    --gpu-memory-utilization 0.9
