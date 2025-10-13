#!/bin/bash

# Example script with early stopping features
# Demonstrates reward convergence and max steps stopping

export CUDA_VISIBLE_DEVICES=0

python train_grpo.py \
    --policy_model_name Qwen/Qwen2.5-1.5B-Instruct \
    --actor_model_type same_as_policy \
    --scenarios_jsonl ./data_demo/scenarios.jsonl \
    --reward_udf random_reward:simple_reward_function \
    --num_epochs 100 \
    --batch_size 2 \
    --learning_rate 1e-5 \
    --num_turns 1 \
    --responses_per_turn 2 \
    --beam_width 2 \
    --max_depth 2 \
    --warmup_steps 10 \
    --kl_coef 0.1 \
    --clip_coef 0.2 \
    --gradient_accumulation_steps 1 \
    --max_length 512 \
    --max_policy_tokens 256 \
    --max_actor_tokens 256 \
    --rollout_temperature 0.8 \
    --rollout_top_p 0.95 \
    --output_dir ./debug_outputs \
    --save_steps 100 \
    --logging_steps 5 \
    --log_type mlflow \
    --experiment_name grpo-early-stopping \
    --fp16 \
    --zero_stage 2 \
    --trainer_type deepspeed \
    --max_train_steps 1000 \
    --early_stopping_patience 10 \
    --early_stopping_threshold 0.01 \
    --reward_convergence_window 5

