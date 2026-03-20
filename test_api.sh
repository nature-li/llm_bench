# test trtllm
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "qwen25_3b_int8_b64",
        "messages": [{"role": "user", "content": "你好，介绍一下自己"}],
        "max_tokens": 128
    }'

# test vLLM
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "./models/Qwen2.5-3B-Instruct", "messages": [{"role": "user", "content": "你好"}], "max_tokens": 128}'

# test SGLang
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "Qwen2.5-3B-Instruct", "messages": [{"role": "user", "content": "你好"}], "max_tokens": 128}'