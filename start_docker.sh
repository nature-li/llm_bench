docker run -it --rm \
    --gpus all \
    --name trtllm_bench \
    --network host \
    -v $(pwd):/workspace \
    -v /home/lyg/code/tensorrt-llm/engines:/workspace/engines \
    -v /home/lyg/models:/workspace/models \
    -w /workspace \
    nvcr.io/nvidia/tensorrt-llm/release:1.2.0rc6.post3 \
    bash