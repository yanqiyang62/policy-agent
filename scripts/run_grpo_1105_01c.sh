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
export judge_model_name="ep-20251018104241-rhcl7"
export judge_temperature="0.01"
export judge_end_point="http://10.150.104.32:8999/proxy/https%3A%2F%2Fark.cn-beijing.volces.com%2Fapi%2Fv3%2F/v1"
export judge_api_key="9e76d9d0-a5d6-4642-82c0-1033e4f7c1a8"
export judge_use_async=""



# Run DeepSpeed training
deepspeed \
    --include=localhost:0,1 \
    train_grpo.py \
    --policy_model_name "/data6/models/Qwen3-1.7B-nothink" \
    --reference_model_name "/data6/models/Qwen3-1.7B-nothink" \
    --actor_model_type "openai" \
    --openai_model "ep-20251018104241-rhcl7" \
    --openai_base_url "http://10.150.104.32:8999/proxy/https%3A%2F%2Fark.cn-beijing.volces.com%2Fapi%2Fv3%2F/v1" \
    --num_epochs 3 \
    --batch_size 1 \
    --learning_rate 3e-6 \
    --max_length 8192 \
    --warmup_steps 5 \
    --kl_coef 0.001 \
    --clip_coef 0.2 \
    --rollout_type "beam_search" \
    --num_turns 1 \
    --responses_per_turn 8 \
    --beam_width 8 \
    --max_depth 100 \
    --output_dir "./outputs/debug_grpo_1.7b_1105_01c_grpo_8_b1" \
    --save_steps 12 \
    --logging_steps 1 \
    --eval_steps 5000 \
    --reward_udf "random_reward2:llm_judge_reward_function" \
    --rollout_sampling \
    --training_data_jsonl "./data_demo/sales_dual_dialog_6k_rl_train_example1.jsonl" \
    --seed 42 \
    --device "cuda" \
    --gradient_accumulation_steps 1 \
    --use_deepspeed \
    --zero_stage 3 \
    --bf16 \
    --gradient_checkpointing \
    --experiment_name "debug_grpo_1.7b_1105_01c_grpo_8_b1" \
    --run_name "debug_grpo_1.7b_1105_01c_grpo_8_b1" \
    --log_type "mlflow" \
    --log_dir "./logs" \
    --rollout_use_vllm \
    --rollout_vllm_base_url "http://localhost:8887" \
    --sample_rollout_step 2 \
    --log_rollout_history \
    --use_async_remote_vllm_rollout
