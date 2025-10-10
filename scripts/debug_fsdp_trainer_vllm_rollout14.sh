#!/bin/bash

# 设置环境变量
export PYTHONPATH="${PWD}"
export OPENAI_API_KEY="9e76d9d0-a5d6-4642-82c0-1033e4f7c1a8"
export NCCL_SOCKET_IFNAME="eth0"
export GLOO_SOCKET_IFNAME="eth0"
export MASTER_ADDR="127.0.0.1"
export MASTER_PORT="29500"
export NCCL_IB_DISABLE="1"
export NCCL_DEBUG="WARN"
export TORCH_DISTRIBUTED_DEBUG="OFF"
export TORCH_SHOW_CPP_STACKTRACES="1"
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5"
export TORCH_DISABLE_ADDR2LINE="1"

# 执行训练命令
torchrun \
    --nproc_per_node=6 \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=127.0.0.1 \
    --master_port=29500 \
    train_grpo.py \
    --trainer_type fsdp \
    --policy_model_name "/data6/models/Qwen3-14B-nothink" \
    --reference_model_name "/data6/models/Qwen3-14B-nothink" \
    --actor_model_type openai \
    --openai_model "ep-20250211015017-6647w" \
    --openai_base_url "http://10.150.104.32:8999/proxy/https%3A%2F%2Fark.cn-beijing.volces.com%2Fapi%2Fv3%2F/v1" \
    --num_epochs 30 \
    --batch_size 1 \
    --learning_rate 5e-6 \
    --max_length 8192 \
    --warmup_steps 5 \
    --kl_coef 0.001 \
    --clip_coef 0.2 \
    --rollout_type beam_search \
    --num_turns 1 \
    --responses_per_turn 8 \
    --beam_width 4 \
    --max_depth 1 \
    --output_dir "./outputs/debug_grpo_fsdp_14b" \
    --save_steps 50 \
    --logging_steps 1 \
    --eval_steps 50 \
    --reward_udf "random_reward:response_length_center_reward_function" \
    --rollout_sampling \
    --scenarios_jsonl "./data_demo/scenarios.jsonl" \
    --seed 42 \
    --device cuda \
    --gradient_accumulation_steps 1 \
    --bf16 \
    --sharding_strategy FULL_SHARD \
    --mixed_precision bf16 \
    --cpu_offload \
    --weight_decay 0.01 \
    --lr_scheduler_type linear \
    --gradient_checkpointing \
    --experiment_name "debug_grpo_fsdp_14b" \
    --run_name "debug_grpo_fsdp_14b" \
    --log_type mlflow \
    --log_dir "./logs" \
    --rollout_use_vllm \
    --rollout_vllm_base_url "http://localhost:8887"
