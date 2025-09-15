#!/bin/bash

# Debug GRPO Training (DeepSpeed) - Shell Script Version
# Based on .vscode/launch.json configuration

# Set environment variables
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
export OPENAI_API_KEY="9e76d9d0-a5d6-4642-82c0-1033e4f7c1a8"

# Run the training with deepspeed
deepspeed \
    --include=localhost:0,1,2,3,4,5,6,7 \
    train_grpo.py \
    --policy_model_name "/data6/models/Qwen3-1.7B-nothink" \
    --reference_model_name "/data6/models/Qwen3-1.7B-nothink" \
    --actor_model_type "openai" \
    --openai_model "ep-20250211015017-6647w" \
    --openai_base_url "http://10.150.104.32:8999/proxy/https%3A%2F%2Fark.cn-beijing.volces.com%2Fapi%2Fv3%2F/v1" \
    --num_epochs 30 \
    --batch_size 2 \
    --learning_rate 5e-7 \
    --max_length 8192 \
    --warmup_steps 5 \
    --kl_coef 0.05 \
    --clip_coef 0.2 \
    --rollout_type "beam_search" \
    --num_turns 1 \
    --responses_per_turn 16 \
    --beam_width 16 \
    --max_depth 2 \
    --output_dir "./outputs/debug_grpo_1.7b_batch32" \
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
    --zero_stage 2 \
    --use_flash_attention_2 \
    --bf16 \
    --gradient_checkpointing \
    --experiment_name "debug_grpo_1.7b_batch32" \
    --run_name "debug_grpo_1.7b_batch32" \
    --log_type "mlflow" \
    --log_dir "./logs"
