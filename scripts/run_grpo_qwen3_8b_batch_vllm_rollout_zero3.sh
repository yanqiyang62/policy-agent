#!/bin/bash

# Qwen3-8B VLLM Rollout Zero 3 Multi Card Script
# 4 * GPU (4,5,6,7) with VLLM server and ZeRO Stage 3

# Set environment variables
export PYTHONPATH="${PWD}"
export OPENAI_API_KEY="9e76d9d0-a5d6-4642-82c0-1033e4f7c1a8"
export NCCL_SOCKET_IFNAME="eth0"
export GLOO_SOCKET_IFNAME="eth0"
export MASTER_ADDR="127.0.0.1"
export MASTER_PORT="29500"
export NCCL_IB_DISABLE="1"
export NCCL_DEBUG="WARN"

# Run DeepSpeed training
deepspeed \
    --include=localhost:4,5,6,7 \
    train_grpo.py \
    --policy_model_name "/data6/models/Qwen3-8B-nothink" \
    --reference_model_name "/data6/models/Qwen3-8B-nothink" \
    --actor_model_type "openai" \
    --openai_model "ep-20250211015017-6647w" \
    --openai_base_url "http://10.150.104.32:8999/proxy/https%3A%2F%2Fark.cn-beijing.volces.com%2Fapi%2Fv3%2F/v1" \
    --num_epochs 3 \
    --batch_size 1 \
    --learning_rate 1e-6 \
    --max_length 8192 \
    --warmup_steps 5 \
    --kl_coef 0.001 \
    --clip_coef 0.2 \
    --rollout_type "beam_search" \
    --num_turns 1 \
    --responses_per_turn 16 \
    --beam_width 16 \
    --max_depth 10 \
    --output_dir "./outputs/debug_grpo_8b" \
    --save_steps 50 \
    --logging_steps 1 \
    --eval_steps 50 \
    --reward_udf "random_reward:response_length_center_reward_function" \
    --rollout_sampling \
    --scenarios_jsonl "./data_demo/scenarios.jsonl" \
    --seed 42 \
    --device "cuda" \
    --gradient_accumulation_steps 1 \
    --use_deepspeed \
    --zero_stage 3 \
    --bf16 \
    --gradient_checkpointing \
    --experiment_name "debug_grpo_8b" \
    --run_name "debug_grpo_8b" \
    --log_type "mlflow" \
    --log_dir "./logs" \
    --rollout_use_vllm \
    --rollout_vllm_base_url "http://localhost:8887" \
    --use_async_remote_vllm_rollout

