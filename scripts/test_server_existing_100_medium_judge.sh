#!/bin/bash

# 测试 Server Existing 模式（使用已启动的 vllm 服务）
# 注意：需要预先启动 vllm 服务器

cd evalutation || exit 1

python3 salesllm_evalutation.py \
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
    --judge_reasoning_effort medium \
    --input_file sampled_100.json

