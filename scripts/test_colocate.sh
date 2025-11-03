#!/bin/bash

# 测试 Colocate 模式（直接使用 vllm Python API）

cd evalutation || exit 1

python3 salesllm_evalutation.py \
    --assistant_model_name local \
    --local_model_name_path /data2/models/Qwen3-1.7B-nothink \
    --judge_model_name ep-20251018104241-rhcl7 \
    --user_model_name ep-20251018104241-rhcl7 \
    --cuda_visible 5 \
    --round_num 2 \
    --auto_thinking \
    --vllm_mode colocate

