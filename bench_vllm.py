from vllm import LLM, SamplingParams
import time
import random
import string

model_path = "./models/Qwen2.5-3B-Instruct"

llm = LLM(
    model=model_path,
    gpu_memory_utilization=0.85,
    max_num_seqs=64,
)
sampling_params = SamplingParams(max_tokens=128)

def random_prompt(length=512):
    words = [random.choice(string.ascii_lowercase) for _ in range(length)]
    return " ".join(words)

batch_sizes = [1, 4, 8, 16]

for bs in batch_sizes:
    batch = [random_prompt() for _ in range(bs)]

    # 预热
    llm.generate(batch, sampling_params, use_tqdm=False)

    # 正式测试
    start = time.perf_counter()
    outputs = llm.generate(batch, sampling_params, use_tqdm=False)
    end = time.perf_counter()

    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    elapsed = end - start
    throughput = total_tokens / elapsed

    print(f"batch={bs:2d} | tokens={total_tokens:4d} | time={elapsed:.2f}s | throughput={throughput:.1f} tokens/s")
