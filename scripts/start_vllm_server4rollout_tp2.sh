#!/bin/bash
export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29501
export CUDA_VISIBLE_DEVICES=6,7
export NCCL_SOCKET_IFNAME=eth0
export GLOO_SOCKET_IFNAME=eth0
TENSOR_PARALLEL_SIZE=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
trl vllm-serve \
    --model "/data6/models/Qwen3-1.7B-nothink" \
    --tensor-parallel-size $TENSOR_PARALLEL_SIZE \
    --port 8887 \
    --gpu-memory-utilization 0.4
