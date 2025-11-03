#export MODEL_PATH=/data1/yanqi.yang/projects/ms-swift/output/0805/dpo/human_annotation_0805/v1-20250805-214347/checkpoint-69-fp8 
export MODEL_PATH=/data2/models/Qwen3-1.7B-nothink
export CUDA_VISIBLE_DEVICES=6
export CARD_NUM=1
export VLLM_TORCH_COMPILE=0
vllm serve  $MODEL_PATH \
    --dtype auto \
    --port 8887 \
    --gpu-memory-utilization 0.3 \
    --tensor-parallel-size $CARD_NUM 
