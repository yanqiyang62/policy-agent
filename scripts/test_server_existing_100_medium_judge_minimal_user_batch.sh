#!/bin/bash

# 批量评估（round mode）- Server Existing 模式（使用已启动的 vLLM 服务）
# 注意：需要预先在本机对应端口启动 vLLM OpenAI 兼容服务

cd evalutation || exit 1

python3 salesllm_evaluation_batch.py \
    --assistant_model_name local \
    --local_model_name_path /data2/models/Qwen3-1.7B-nothink \
    --judge_model_name ep-20251018104241-rhcl7 \
    --user_model_name ep-20251018104241-rhcl7 \
    --cuda_visible 5 \
    --round_num 20 \
    --vllm_mode server_existing \
    --vllm_server_port 8887 \
    --temperature 0.4 \
    --user_temperature 0.4 \
    --assistant_temperature 0.4 \
    --top_p 0.99 \
    --reasoning_effort minimal \
    --judge_end_reasoning_effort medium \
    --judge_orm_reasoning_effort high \
    --user_reasoning_effort minimal \
    --round_batch_size 20 \
    --flush_every 50 \
    --input_file sampled_100.json


