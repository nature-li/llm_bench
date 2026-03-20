# LLM 推理框架吞吐对比

基于 RTX 5060 Ti（16GB）对 vLLM、SGLang、TensorRT-LLM 三个主流推理框架进行横向吞吐对比测试。

## 测试环境

| 项目 | 配置 |
|------|------|
| GPU | NVIDIA RTX 5060 Ti 16GB |
| 模型 | Qwen2.5-3B-Instruct |
| 输入长度 | 512 tokens（随机生成，禁用 prefix cache） |
| 输出长度 | 128 tokens |
| 测试请求数 | 100 |

## 框架版本

| 框架 | 版本 |
|------|------|
| vLLM | 最新版 |
| SGLang | 最新版 |
| TensorRT-LLM | 1.2.0rc6.post3 |

---

## 快速开始

### 1. 启动 TensorRT-LLM Docker 容器

```bash
bash start_docker.sh
```

### 2. 转换模型 checkpoint

```bash
# FP16
bash convert_checkpoints_to_fp16.sh

# INT8（SmoothQuant）
bash convert_checkpoints_to_int8.sh
```

### 3. 构建 TensorRT Engine

```bash
# FP16，max_batch_size=64
bash build_engine_fp16.sh

# INT8，max_batch_size=64
bash build_engine_int8.sh
```

### 4. 运行 benchmark

```bash
# vLLM
python bench_vllm.py

# SGLang
python bench_sglang.py

# TensorRT-LLM（在容器内运行）
bash bench_trtllm.sh
```

---

## 测试方法

### 公平性说明

为保证对比公平，所有测试均使用**随机输入**（每个请求输入不同），排除 prefix cache 命中对结果的干扰：

- vLLM / SGLang：512 个随机英文字母组成输入，测试 batch=1/4/8/16 下的吞吐
- TensorRT-LLM：通过 `trtllm-bench` 工具，`max_batch_size=64`，in-flight batching，100 请求负载测试

---

## 结果

### vLLM vs SGLang（不同 batch size）

| batch | vLLM (tokens/s) | SGLang (tokens/s) |
|-------|-----------------|-------------------|
| 1 | 59.4 | 58.1 |
| 4 | 235.4 | 236.8 |
| 8 | 458.2 | 443.7 |
| 16 | 868.3 | 845.0 |

### 三框架峰值吞吐对比

| 框架 | 峰值吞吐 (tokens/s) | 相对 vLLM |
|------|---------------------|-----------|
| vLLM | 868 | 1.00× |
| SGLang | 845 | 0.97× |
| TRT-LLM FP16 | 1053 | 1.21× |
| TRT-LLM INT8 (SmoothQuant) | 1936 | 2.23× |

---

## 结论

**1. 不同输入场景下 vLLM 与 SGLang 吞吐几乎持平**

随机输入（prefix cache 命中率接近零）时，两者差距在 2% 以内。SGLang 的 RadixAttention 优势主要体现在相同前缀的高命中率场景（如 RAG、长系统 prompt）。

**2. TensorRT-LLM FP16 比 vLLM 高 21%**

TensorRT-LLM 通过编译期 kernel fusion、FP16 优化和 in-flight batching 取得更高吞吐。代价是需要提前 build engine，灵活性低于 vLLM/SGLang。

**3. TensorRT-LLM INT8（SmoothQuant）吞吐达 vLLM 的 2.23 倍**

INT8 量化将峰值吞吐从 1053 提升至 1936 tokens/s。原因是 INT8 kernel 计算密度更高，engine 显存从 6.5GB 降至 3.9GB，KV cache 可容纳更多并发请求（255840 vs 187712 tokens），整体并发能力大幅提升。

**4. TensorRT-LLM 的 max_batch_size 是编译期参数**

与 vLLM/SGLang 动态调度不同，TensorRT engine 的 max_batch_size 在 build 时固定。本测试使用 max_batch_size=64，若设置过小（如默认的 4）会严重限制吞吐。

**5. 框架选型建议**

| 场景 | 推荐框架 |
|------|----------|
| 快速部署、灵活扩展 | vLLM |
| 高 prefix cache 命中率（RAG、长系统 prompt） | SGLang |
| 极致吞吐、生产优化 | TRT-LLM INT8 |

---

## 项目结构

```
llm_bench/
├── start_docker.sh                  # 启动 TensorRT-LLM 容器
├── convert_checkpoints_to_fp16.sh   # 转换 FP16 checkpoint
├── convert_checkpoints_to_int8.sh   # 转换 INT8 checkpoint（SmoothQuant）
├── build_engine_fp16.sh             # 构建 FP16 TensorRT engine
├── build_engine_int8.sh             # 构建 INT8 TensorRT engine
├── bench_vllm.py                    # vLLM 吞吐测试
├── bench_sglang.py                  # SGLang 吞吐测试
├── bench_trtllm.sh                  # TensorRT-LLM trtllm-bench 测试
└── README.md
```
