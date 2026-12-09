exercise:
Model (Qwen/Qwen3-4B): 4B params, 36 layers, 8 KV heads, 128 head dim, 2 bytes per number (FP16)

GPU (RTX 3080 Ti): 12 GB VRAM, 912 GB/s memory bandwidth

Assumptions: 4,096 tokens per user (4K context), 1.5 GB reserved for CUDA/runtime overhead

1. How much VRAM for the weights?
weights * 2. 8gb
2. What is the single stream decode cieling?
bandwith divided by token size? 456 tk/s?
3. What's the KV Cache size in kb PER token? 
2 * 2 * 36 * 8 * 128 = 147,456 bytes = 147kb/tk
4. How many MB of KV cache for a 4096 token user?
147,456 * 4096 = 603,979,776 = 603MB
4. Max concurrent 4k users?
12GB - 1.5GB - 8GB = 2.5GB
VRAM - Overhead - Weights = Remaining VRAM
2.5/0.603 = 4.14, round down to 4 concurrent 4k users.


uv venv .venv-vllm --python 3.12 --seed
source .venv-vllm/bin/activate
uv pip install vllm --torch-backend=auto
vllm download-kernels
vllm --version

version = 0.35.0

vllm serve Qwen/Qwen3-4B \
  --dtype float16 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90


. That failed to start up. No available memory for the cache blocks. Free memory on device was 10.73 out of 12 GB on startup. Desired GPU memory utilization was 0.9, 10.8 GB. Actual usage is 7.74 GB for consumed memory (weights + non-Torch), 0.74 GB for peak activation and 0.53 GB for cudaGraph memory 

Memory after warmup: 1.57 GiB free, 0.07 GiB committed to the KV cache, 0.74 GiB kept for transient activations (0.74 GiB allocated at peak, 0.54 GiB of torch reservation growth); 0 KV cache blocks (0.0 GiB) fit within the requested 10.8 GiB. Torch may reserve up to 9.02 GiB.

I tried changing the GPU memory utilization to be 0.85 and also got a failure to boot. It needs 0.56 GB for the KV cache, and it only had 0.34 for it. I noticed in the logs it mentioned that I could probably run this model with a max length of 2964, so I'm trying that. 

It's up! 

"] Graph capturing finished in 8 secs, took 0.86 GiB
(EngineCore pid=1570744) INFO 12-08 16:43:35 [gpu_worker.py:1237] Free memory on device (10.73/12.0 GiB) on startup. Desired GPU memory utilization is (0.85, 10.2 GiB). Actual usage is 7.72 GiB for consumed memory (weights + non-torch), 0.74 GiB for peak activation, and 0.86 GiB for CUDAGraph memory. Replace gpu_memory_utilization config with `--kv-cache-memory=778975949` (0.73 GiB) to fit into requested memory, or `--kv-cache-memory=1351216640` (1.26 GiB) to fully utilize gpu memory. Current kv cache memory in use is 1.74 GiB."

curl http://localhost:8000/v1/chat/completions   -H "Content-Type: application/json"   -d '{ 
    "model": "Qwen/Qwen3-4B",
    "messages": [{"role": "user", "content": "Explain PagedAttention in three sentences."}],
    "max_tokens": 300
  }'

  I'm intrigued by the fact that my GPU makes noise while it's performing inference. 

I had calculated that my 3080 Ti would be able to serve four concurrent 4K users. 
(EngineCore pid=1570744) INFO 12-08 16:43:40 [kv_cache_utils.py:1218] GPU KV cache size: 2,560 tokens, Maximum concurrency for 2,496 tokens per request: 1.03x

Turns out I can barely serve one 2.5k user!

Where'd it all go?

(EngineCore pid=1570744) INFO 12-08 16:43:35 [gpu_worker.py:1237] Free memory on device (10.73/12.0 GiB) on startup. Desired GPU memory utilization is (0.85, 10.2 GiB). Actual usage is 7.72 GiB for consumed memory (weights + non-torch), 0.74 GiB for peak activation, and 0.86 GiB for CUDAGraph memory. Replace gpu_memory_utilization config with `--kv-cache-memory=778975949` (0.73 GiB) to fit into requested memory, or `--kv-cache-memory=1351216640` (1.26 GiB) to fully utilize gpu memory. Current kv cache memory in use is 1.74 GiB.
(EngineCore pid=1570744) INFO 12-08 16:43:39 [jit_monitor.py:87] Kernel JIT monitor activated; monitored JIT compilations during inference will use mode=warn.
(EngineCore pid=1570744) INFO 12-08 16:43:40 [extensible_kv_cache.py:710] Memory after warmup: 2.03 GiB free, 0.07 GiB committed to the KV cache, 0.74 GiB kept for transient activations (0.74 GiB allocated at peak, 0.55 GiB of torch reservation growth); 40 KV cache blocks (0.35 GiB) fit within the requested 10.2 GiB. Torch may reserve up to 9.11 GiB.
(EngineCore pid=1570744) INFO 12-08 16:43:40 [kv_cache_utils.py:1218] GPU KV cache size: 2,560 tokens, Maximum concurrency for 2,496 tokens per request: 1.03x


The free memory on device, I think, is the 85% limit that I gave vLLM. 10.73GB to work with.

7.72GB weights and non-torch
0.74GB peak activation
0.86GB CUDAGraph Memory
0.55GB torch reservation
0.35GB kv blocks
7.72+0.74+0.86+0.55+0.35=10.22

extensible kv cache measures Free memory after warmup rather than estimating it up front. 

What does warmup do? 
Warmup runs a dummy forward pass using the maximum number of batched tokens to measure peak activation memory and subtracts that peak from my VRAM. 

Why does it subtract that from my VRAM? 
Before vLLM can safely hand over the remaining VRAM to the key-value cache, it needs to know how much scratch memory a worst-case batch will spike to during a forward pass. Running a dummy batch as big as possible lets vLLM keep a little memory to the side to avoid running out of memory mid-request. 

Warmup also captures CUDA graphs. 
The LLM runs dummy decode passes across several batch sizes and records those kernel sequences into static CUDA graphs. When real traffic arrives, the CPU triggers an entire forward pass with a single launch instead of hundreds. Python has to launch hundreds of tiny GPU kernels per token, but vLLM, using CUDA graphs, has maybe chained sets of GPU kernels? 


What is CUDA?

What is a CUDA Kernel?

What is a CUDA Graph?

I am gonna do some reading and learn all about it. 