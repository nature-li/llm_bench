import sglang as sgl
from sglang import RuntimeEndpoint
import time
import random
import string
import requests

model_path = "./models/Qwen2.5-3B-Instruct"

def random_prompt(length=512):
    words = [random.choice(string.ascii_lowercase) for _ in range(length)]
    return " ".join(words)

if __name__ == '__main__':
    runtime = sgl.Runtime(model_path=model_path, max_running_requests=64)
    sgl.set_default_backend(runtime)

    batch_sizes = [1, 4, 8, 16]

    for bs in batch_sizes:
        prompts = [random_prompt() for _ in range(bs)]

        # 预热
        @sgl.function
        def gen_text(s, prompt):
            s += prompt
            s += sgl.gen("output", max_tokens=128)

        gen_text.run_batch([{"prompt": p} for p in prompts])

        start = time.perf_counter()
        results = gen_text.run_batch([{"prompt": p} for p in prompts])
        end = time.perf_counter()

        total_tokens = sum(len(r["output"].split()) for r in results)
        elapsed = end - start
        throughput = total_tokens / elapsed

        print(f"batch={bs:2d} | tokens={total_tokens:4d} | time={elapsed:.2f}s | throughput={throughput:.1f} tokens/s")

    runtime.shutdown()
