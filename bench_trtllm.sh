# for bs in 1 4 8 16; do
#     /workspace/build/infer /workspace/engines/qwen25_3b_fp16 $bs
# done


# 先生成 synthetic 数据集
trtllm-bench -m /workspace/models/Qwen2.5-3B-Instruct \
    prepare-dataset \
    --output /workspace/bench_dataset.json \
    token-norm-dist \
    --num-requests 100 \
    --input-mean 512 \
    --input-stdev 0 \
    --output-mean 128 \
    --output-stdev 0


# 跑
trtllm-bench -m Qwen/Qwen2.5-3B-Instruct \
    --model_path /workspace/models/Qwen2.5-3B-Instruct \
    throughput \
    --backend tensorrt \
    --engine_dir /workspace/engines/qwen25_3b_fp16_b64 \
    --dataset /workspace/bench_dataset.json \
    --num_requests 100


# int8
trtllm-bench -m Qwen/Qwen2.5-3B-Instruct \
    --model_path /workspace/models/Qwen2.5-3B-Instruct \
    throughput \
    --backend tensorrt \
    --engine_dir /workspace/engines/qwen25_3b_int8_b64/ \
    --dataset /workspace/bench_dataset.json \
    --num_requests 100
