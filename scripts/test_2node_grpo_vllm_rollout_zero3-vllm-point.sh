
#!/bin/bash
#####################[IMPORTANT INFORMATION]#########################
## This script is used to test the GRPO model with remote
## VLLM server and ZeRO Stage 3
## 
## this script is on vllm inference point
## node ip: 10.150.104.32
## mode: run in host
## network: br1104
## vllm serve model should be the same as the model in the trainer point
## model path: /data2/models/Qwen3-1.7B-nothink
#####################################################################
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=br1104
export GLOO_SOCKET_IFNAME=br1104
export NCCL_PORT_RANGE=33000-33100

export NCCL_ASYNC_ERROR_HANDLING=1
export MASTER_ADDR=10.150.104.32   
export MASTER_PORT=29501
export CUDA_VISIBLE_DEVICES=5
trl vllm-serve \
    --model "/data2/models/Qwen3-1.7B-nothink" \
    --tensor-parallel-size 1 \
    --port 8887 \
    --gpu-memory-utilization 0.5