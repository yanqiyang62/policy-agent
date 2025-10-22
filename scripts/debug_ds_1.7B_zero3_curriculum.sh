#!/bin/bash

# Qwen3-1.7B VLLM Rollout Zero 3 Multi Card Script
# 4 * GPU with VLLM server and ZeRO Stage 3

# Set environment variables
export OPENAI_API_KEY="9e76d9d0-a5d6-4642-82c0-1033e4f7c1a8"
export NCCL_SOCKET_IFNAME="eth0"
export GLOO_SOCKET_IFNAME="eth0"
export MASTER_ADDR="127.0.0.1"
export MASTER_PORT="29500"
export NCCL_IB_DISABLE="1"
export NCCL_DEBUG="WARN"

# Run DeepSpeed training
deepspeed \
    --include=localhost:0,1,2,3 \
    train_grpo.py \
    --policy_model_name "/data6/models/Qwen3-1.7B-nothink" \
    --reference_model_name "/data6/models/Qwen3-1.7B-nothink" \
    --actor_model_type "openai" \
    --openai_model "ep-20250211015017-6647w" \
    --openai_base_url "http://10.150.104.32:8999/proxy/https%3A%2F%2Fark.cn-beijing.volces.com%2Fapi%2Fv3%2F/v1" \
    --enable_curriculum \
    --max_curriculum_rounds 5 \
    --num_turns_per_round 1 \
    --max_steps_per_round 500 \
    --early_stopping_patience 10 \
    --early_stopping_threshold 0.01 \
    --reward_convergence_window 5 \
    --min_round_reward 0.5 \
    --round_improvement_threshold 0.01 \
    --round_improvement_window 3 \
    --num_epochs 3 \
    --batch_size 1 \
    --learning_rate 1e-6 \
    --max_length 8192 \
    --warmup_steps 5 \
    --kl_coef 0.001 \
    --clip_coef 0.2 \
    --rollout_type "beam_search" \
    --num_turns 1 \
    --responses_per_turn 8 \
    --beam_width 8 \
    --max_depth 2 \
    --output_dir "./outputs/debug_grpo_1.7b_curriculum" \
    --save_steps 50 \
    --logging_steps 1 \
    --eval_steps 50 \
    --reward_udf "random_reward:quality_reward" \
    --rollout_sampling \
    --scenarios_jsonl "./data_demo/scenarios.jsonl" \
    --seed 42 \
    --device "cuda" \
    --gradient_accumulation_steps 1 \
    --use_deepspeed \
    --zero_stage 3 \
    --bf16 \
    --gradient_checkpointing \
    --experiment_name "debug_grpo_1.7b_curriculum" \
    --run_name "debug_grpo_1.7b_curriculum" \
    --log_type "mlflow" \
    --log_dir "./logs" \
    --rollout_use_vllm \
    --rollout_vllm_base_url "http://localhost:8887"
