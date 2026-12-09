import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B"  # or "gpt2"
PROMPT = "In distributed systems, tail latency matters because"
LENGTHS = [500, 1000, 2000, 4000, 8000]  # 1000 helps expose the bend on a 3080 Ti

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)


def benchmark(device: str, dtype: torch.dtype):
    print(f"\n=== Device: {device} ({dtype}) ===")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    model.eval()
    inputs = tokenizer(PROMPT, return_tensors="pt").to(device)

    # Warmup (allocates memory, triggers CUDA kernel compilation/caching)
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=10, min_new_tokens=10, use_cache=True)
    if device == "cuda":
        torch.cuda.synchronize()

    print(f"{'use_cache':<10} {'tokens':<8} {'total_s':<10} {'ms/tok':<10}")
    for use_cache in [True, False]:
        for n in LENGTHS:
            # Skip 1000 tokens on CPU without cache unless you want to wait a while
            #if device == "cpu" and not use_cache and n > 500:
                #continue

            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.no_grad():
                model.generate(
                    **inputs,
                    max_new_tokens=n,
                    min_new_tokens=n,
                    do_sample=False,
                    use_cache=use_cache,
                    pad_token_id=tokenizer.eos_token_id,
                )

            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            print(f"{str(use_cache):<10} {n:<8} {elapsed:<10.3f} {(elapsed / n) * 1000:<10.2f}")

    del model
    if device == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    #benchmark("cpu", torch.float32)
    if torch.cuda.is_available():
        benchmark("cuda", torch.float16)