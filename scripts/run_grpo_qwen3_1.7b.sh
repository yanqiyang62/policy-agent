#!/bin/bash

# Debug GRPO Training (DeepSpeed) - Shell Script Version
# Based on .vscode/launch.json configuration

# Set environment variables
export CUDA_VISIBLE_DEVICES="7"
export OPENAI_API_KEY="9e76d9d0-a5d6-4642-82c0-1033e4f7c1a8"

# Run the training with deepspeed
deepspeed \
    --include=localhost:7 \
    train_grpo.py \
    --policy_model_name "/data2/models/Qwen3-1.7B-nothink" \
    --reference_model_name "/data2/models/Qwen3-1.7B-nothink" \
    --actor_model_type "openai" \
    --openai_model "ep-20250211015017-6647w" \
    --openai_base_url "https://ark.cn-beijing.volces.com/api/v3/" \
    --num_epochs 3 \
    --batch_size 4 \
    --learning_rate 1e-5 \
    --max_length 8192 \
    --warmup_steps 5 \
    --kl_coef 0.1 \
    --clip_coef 0.2 \
    --rollout_type "beam_search" \
    --num_turns 2 \
    --responses_per_turn 2 \
    --beam_width 2 \
    --max_depth 2 \
    --output_dir "./outputs/debug_grpo_1.7b" \
    --save_steps 50 \
    --logging_steps 1 \
    --eval_steps 50 \
    --reward_udf "random_reward:ending_phrase_reward_function" \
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
    --experiment_name "debug_grpo_1.7b" \
    --run_name "debug_grpo_1.7b" \
    --log_type "mlflow" \
    --log_dir "./logs"
