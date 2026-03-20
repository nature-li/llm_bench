trtllm-serve serve /workspace/engines/qwen25_3b_int8_b64 \
    --tokenizer /workspace/models/Qwen2.5-3B-Instruct \
    --backend tensorrt \
    --max_batch_size 64 \
    --port 8000