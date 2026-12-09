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


What can I do to run this model better on this card?
Increase the GPU utilization
- Set utilization to 90. 
(EngineCore pid=1612350) INFO 12-08 20:14:10 [gpu_worker.py:1237] Free memory on device (10.73/12.0 GiB) on startup. Desired GPU memory utilization is (0.9, 10.8 GiB). Actual usage is 7.72 GiB for consumed memory (weights + non-torch), 0.52 GiB for peak activation, and 0.88 GiB for CUDAGraph memory. Replace gpu_memory_utilization config with `--kv-cache-memory=1636201268` (1.52 GiB) to fit into requested memory, or `--kv-cache-memory=1564229632` (1.46 GiB) to fully utilize gpu memory. Current kv cache memory in use is 2.55 GiB.
(EngineCore pid=1612350) INFO 12-08 20:14:14 [jit_monitor.py:87] Kernel JIT monitor activated; monitored JIT compilations during inference will use mode=warn.
(EngineCore pid=1612350) INFO 12-08 20:14:14 [extensible_kv_cache.py:710] Memory after warmup: 2.01 GiB free, 0.07 GiB committed to the KV cache, 0.55 GiB kept for transient activations (0.52 GiB allocated at peak, 0.55 GiB of torch reservation growth); 56 KV cache blocks (0.49 GiB) fit within the requested 10.8 GiB. Torch may reserve up to 8.95 GiB.
(EngineCore pid=1612350) INFO 12-08 20:14:14 [kv_cache_utils.py:1218] GPU KV cache size: 3,584 tokens, Maximum concurrency for 2,496 tokens per request: 1.44x

I wonder what a leaked semaphore is. 

- What about removing utilization?
(EngineCore pid=1614007) INFO 12-08 20:21:04 [gpu_worker.py:1237] Free memory on device (10.73/12.0 GiB) on startup. Desired GPU memory utilization is (1.0, 12.0 GiB). Actual usage is 7.72 GiB for consumed memory (weights + non-torch), 0.52 GiB for peak activation, and 0.81 GiB for CUDAGraph memory. Replace gpu_memory_utilization config with `--kv-cache-memory=3002945536` (2.8 GiB) to fit into requested memory, or `--kv-cache-memory=1642549248` (1.53 GiB) to fully utilize gpu memory. Current kv cache memory in use is 3.75 GiB.
(EngineCore pid=1614007) INFO 12-08 20:21:05 [jit_monitor.py:87] Kernel JIT monitor activated; monitored JIT compilations during inference will use mode=warn.
(EngineCore pid=1614007) INFO 12-08 20:21:05 [extensible_kv_cache.py:710] Memory after warmup: 2.08 GiB free, 0.07 GiB committed to the KV cache, 0.55 GiB kept for transient activations (0.52 GiB allocated at peak, 0.55 GiB of torch reservation growth); 64 KV cache blocks (0.56 GiB) fit within the requested 12.0 GiB. Torch may reserve up to 8.95 GiB.
(EngineCore pid=1614007) INFO 12-08 20:21:05 [kv_cache_utils.py:1218] GPU KV cache size: 4,096 tokens, Maximum concurrency for 2,496 tokens per request: 1.64x

- Can I run a 4096???
(EngineCore pid=1614614) ERROR 12-08 20:22:19 [core.py:1808] ValueError: To serve at least one request with the model's max seq len (4096), (0.56 GiB KV cache is needed, which is larger than the available KV cache memory (0.55 GiB). Based on the available memory, the estimated maximum model length is 4032. The extensible KV cache already takes all device memory left after the model, its activations, CUDA graphs and warmup; decrease `max_model_len` or `max_num_seqs`, or the model needs a device with more memory. CUDA graphs take less with fewer or smaller capture sizes in the compilation config. Decreasing `max_model_len` also reduces what is needed. See https://docs.vllm.ai/en/latest/configuration/conserving_memory/ for more details.

- windows visual effects set to performance, ctrl+win+shift+B to rese tthe graphics driver got my utilization down to 940MB
(EngineCore pid=1615789) INFO 12-08 20:25:52 [gpu_worker.py:1237] Free memory on device (10.73/12.0 GiB) on startup. Desired GPU memory utilization is (1.0, 12.0 GiB). Actual usage is 7.74 GiB for consumed memory (weights + non-torch), 0.52 GiB for peak activation, and 0.76 GiB for CUDAGraph memory. Replace gpu_memory_utilization config with `--kv-cache-memory=3035713536` (2.83 GiB) to fit into requested memory, or `--kv-cache-memory=1675317248` (1.56 GiB) to fully utilize gpu memory. Current kv cache memory in use is 3.73 GiB.
(EngineCore pid=1615789) INFO 12-08 20:25:53 [jit_monitor.py:87] Kernel JIT monitor activated; monitored JIT compilations during inference will use mode=warn.
(EngineCore pid=1615789) INFO 12-08 20:25:53 [extensible_kv_cache.py:710] Memory after warmup: 2.11 GiB free, 0.07 GiB committed to the KV cache, 0.54 GiB kept for transient activations (0.52 GiB allocated at peak, 0.54 GiB of torch reservation growth); 72 KV cache blocks (0.63 GiB) fit within the requested 12.0 GiB. Torch may reserve up to 8.93 GiB.
(EngineCore pid=1615789) INFO 12-08 20:25:53 [kv_cache_utils.py:1218] GPU KV cache size: 4,608 tokens, Maximum concurrency for 4,096 tokens per request: 1.12x

1.12x for 4096!! 72 kv cache blocks! 

Run a quantized version of the model
Dedicate VRAM to kv cache?
- swapped --gpu-memory-utilization 0.85 for --kv-cache-memory=1073741824
  Couldn't get it to boot. I just couldn't free enough video memory. 


My understanding this morning was that my M4 Macbook Air with 24GB of unified memory was a more capable Inference machine than my desktop with a 3080Ti. While yes it's more capable at loading larger models and contexts into memory, I learned that the throughput is significantly lower for a number of reasons today. 

GDDR vs LPDDR - The 3080Ti uses GDDR6X, high performance graphics memory with a 384-bit bus at 19Gbps per-pin. Macbook uses LPDDR5X which is low power for phones and laptops with a 128-bit bus at 7500MT/s. 912GB/s vs 120GB/s

Power and Cooling
The 3080Ti pulls 350W from the wall and has two large fans and a radiator to cool it.
The M4 is fanless and consumes 15-25W for the entire machine.

Tensor Cores
Specialized GPU cores designed to complete an entire FP16/BF16 matrix multiplication in a single clock cycle capable of 136 TFLOPS. The M4 has 10-core GPU running general purpose shader math coming out to 8.5 TFLOPS. 

Macbook versions 
python -m mlx --version && python -m mlx_lm --version
0.29.3
0.29.1

Testing memory throughput by running mlx_lm.benchmark at single-stream (-b 1) with 512 prompt tokens (-p), 128 generated tokens (-g), and 3 trials (-n 3)
mlx_lm.benchmark --model mlx-community/Qwen3-4B-4bit -p 512 -g 128 -b 1 -n 3

Output:
Timing with prompt_tokens=512, generation_tokens=128, batch_size=1.
Trial 1:  prompt_tps=368.319, generation_tps=39.415, peak_memory=2.960
Trial 2:  prompt_tps=368.365, generation_tps=39.047, peak_memory=2.960
Trial 3:  prompt_tps=367.561, generation_tps=37.662, peak_memory=2.961
Averages: prompt_tps=368.082, generation_tps=38.708, peak_memory=2.960

At 4 bit, Qwen 4B weights are 2.2GB. 120GB/s divided by 2.2GB is ~53 which means we can max out at 53 tokens per second
Generated tokens per second divided by the theoretical max of 53 gives us our utilization % (73%)

Timing with prompt_tokens=512, generation_tokens=128, batch_size=1.
Trial 1:  prompt_tps=380.548, generation_tps=12.025, peak_memory=8.437
Trial 2:  prompt_tps=379.227, generation_tps=11.963, peak_memory=8.438
Trial 3:  prompt_tps=372.450, generation_tps=11.987, peak_memory=8.438
Averages: prompt_tps=377.408, generation_tps=11.991, peak_memory=8.438

At regular quanitization Qwen 4 weights are 8GB. 120/8 = ~15 meaning a theoretical max of 15tk/s
11.9/15 = 79.3% utilization

Tested some batching, 1,2,4, and 8
=== Batch size: 1 ===
Timing with prompt_tokens=512, generation_tokens=128, batch_size=1.
Trial 1:  prompt_tps=369.604, generation_tps=39.790, peak_memory=2.960
Trial 2:  prompt_tps=368.865, generation_tps=39.553, peak_memory=2.960
Trial 3:  prompt_tps=368.101, generation_tps=38.909, peak_memory=2.961
Averages: prompt_tps=368.857, generation_tps=39.417, peak_memory=2.960

=== Batch size: 2 ===
Timing with prompt_tokens=512, generation_tokens=128, batch_size=2.
Trial 1:  prompt_tps=366.191, generation_tps=74.263, peak_memory=3.048
Trial 2:  prompt_tps=365.448, generation_tps=76.246, peak_memory=3.048
Trial 3:  prompt_tps=364.784, generation_tps=76.166, peak_memory=3.048
Averages: prompt_tps=365.474, generation_tps=75.558, peak_memory=3.048

=== Batch size: 4 ===
Timing with prompt_tokens=512, generation_tokens=128, batch_size=4.
Trial 1:  prompt_tps=364.013, generation_tps=92.126, peak_memory=3.242
Trial 2:  prompt_tps=361.585, generation_tps=90.360, peak_memory=3.242
Trial 3:  prompt_tps=360.575, generation_tps=88.912, peak_memory=3.242
Averages: prompt_tps=362.057, generation_tps=90.466, peak_memory=3.242

=== Batch size: 8 ===
Timing with prompt_tokens=512, generation_tokens=128, batch_size=8.
Trial 1:  prompt_tps=356.532, generation_tps=89.306, peak_memory=3.583
Trial 2:  prompt_tps=350.143, generation_tps=88.906, peak_memory=3.583
Trial 3:  prompt_tps=341.387, generation_tps=88.651, peak_memory=3.583
Averages: prompt_tps=349.354, generation_tps=88.954, peak_memory=3.583

prefill speed and peak memory as the prompt goes from 512 8192
Operating under the assumption that prompt TPS is the prefill speed 
I expect the peak memory to balloon with a batch size of 8, with 8,000 tokens. That's 64,000 tokens total. 
rough math says 39kb per token, 39*65000 = 2.5gb plus 2.2 of weights and more, i expect 4.7 gb?

I'm not really sure what I think the prefill speed will do as the prompt size increases. I expect the prefill speed to go up significantly as the batching gets bigger, but only when the context prompt is 8K. 

=== Prompt length: 512 ===
Timing with prompt_tokens=512, generation_tokens=128, batch_size=1.
Trial 1:  prompt_tps=369.569, generation_tps=39.410, peak_memory=2.960
Trial 2:  prompt_tps=368.577, generation_tps=39.590, peak_memory=2.960
Trial 3:  prompt_tps=368.394, generation_tps=39.476, peak_memory=2.961
Averages: prompt_tps=368.847, generation_tps=39.492, peak_memory=2.960

=== Prompt length: 2048 ===
Timing with prompt_tokens=2048, generation_tokens=128, batch_size=1.
Trial 1:  prompt_tps=356.684, generation_tps=35.614, peak_memory=3.242
Trial 2:  prompt_tps=354.646, generation_tps=35.341, peak_memory=3.242
Trial 3:  prompt_tps=354.272, generation_tps=35.231, peak_memory=3.242
Averages: prompt_tps=355.201, generation_tps=35.396, peak_memory=3.242

=== Prompt length: 8192 ===
Timing with prompt_tokens=8192, generation_tokens=128, batch_size=1.
Trial 1:  prompt_tps=288.158, generation_tps=18.549, peak_memory=4.070
Trial 2:  prompt_tps=284.079, generation_tps=18.452, peak_memory=4.071
Trial 3:  prompt_tps=281.481, generation_tps=18.536, peak_memory=4.071
Averages: prompt_tps=284.573, generation_tps=18.512, peak_memory=4.071

The prompt TPS went down ~5% from 512 to 2048, and ~20% from 2048 to 8192. Token generation also took a 10% hit from 5,12 to 2,048, and a 50% hit from 2,048 to 8,192. 

I was right about the peak memory ballooning, but for the wrong reason. I mistakenly thought that I was batching here. 

prompt_tps is compute bound
generation_tokens is memory bound

Install llama.cpp

Start llama-server with 4 parallel slots (-np 4) and 16K shared context (-c 16384, giving 4K tokens per slot).

llama-server -hf unsloth/Qwen3-4B-GGUF:Q4_K_M \
  --port 8080 \
  -np 4 \
  -c 16384 \
  --metrics

Memory breakdown
0.00.458.223 I common_memory_breakdown_print: | memory breakdown [MiB] | total    free    self   model   context   compute    unaccounted |
0.00.458.226 I common_memory_breakdown_print: |   - MTL0 (Apple M4)    | 16384 = 16383 + (4864 =  2375 +    2304 +     185) +       -4864 |
0.00.458.227 I common_memory_breakdown_print: |   - Host               |                   352 =   304 +       0 +      48                |

model = weights
context = kv cache
compute = temporary activation/scratch buffer

Weights?
0.00.518.204 I load_tensors: loading model tensors, this can take a while... (load_mode = mmap)
0.00.597.173 I load_tensors: offloading output layer to GPU
0.00.597.175 I load_tensors: offloading 35 repeating layers to GPU
0.00.597.176 I load_tensors: offloaded 37/37 layers to GPU
0.00.597.177 I load_tensors:   CPU_Mapped model buffer size =   304.28 MiB
0.00.597.177 I load_tensors:  MTL0_Mapped model buffer size =  2375.91 MiB

kv cache
0.00.719.367 I llama_kv_cache:       MTL0 KV buffer size =  2304.00 MiB
0.00.719.372 I llama_kv_cache: size = 2304.00 MiB (  4096 cells,  36 layers,  4/4 seqs), K (f16): 1152.00 MiB, V (f16): 1152.00 MiB
0.00.719.374 I llama_kv_cache: n_rot_k = 0, n_embd_head_k_all = 128
0.00.719.374 I llama_kv_cache: n_rot_v = 0, n_embd_head_k_all = 128

Ran stage3_llama_concurrency.py
Concurrency 1: total=34.4 tok/s | per-user=34.4 tok/s | wall=4.42s
Concurrency 4: total=82.8 tok/s | per-user=23.4 tok/s | wall=7.35s

Running a different model with an 8 bit kv cache instead of 16 bit, and flash attention enabled
llama-server -hf unsloth/Qwen3-4B-GGUF:Q4_K_M \
  --port 8080 \
  -np 4 \
  -c 16384 \
  -ctk q8_0 -ctv q8_0 -fa on \
  --metrics
0.00.461.277 I common_memory_breakdown_print: | memory breakdown [MiB] | total    free    self   model   context   compute    unaccounted |
0.00.461.280 I common_memory_breakdown_print: |   - MTL0 (Apple M4)    | 16384 = 16383 + (3772 =  2375 +    1226 +     170) +       -3772 |
0.00.461.280 I common_memory_breakdown_print: |   - Host               |                   352 =   304 +       0 +      48                |

0.00.679.391 I llama_kv_cache:       MTL0 KV buffer size =  1224.00 MiB
0.00.679.395 I llama_kv_cache: size = 1224.00 MiB (  4096 cells,  36 layers,  4/4 seqs), K (q8_0):  612.00 MiB, V (q8_0):  612.00 MiB
0.00.679.397 I llama_kv_cache: n_rot_k = 128, n_embd_head_k_all = 128
0.00.679.397 I llama_kv_cache: n_rot_v = 64, n_embd_head_k_all = 128

Ran stage3_llama_concurrency.py
Concurrency 1: total=34.6 tok/s | per-user=34.6 tok/s | wall=4.54s
Concurrency 4: total=85.7 tok/s | per-user=23.2 tok/s | wall=7.08s

Todays llama server build
version: 1.1.1 (build 12977, commit 1579b0254)
built with AppleClang 17.0.0.17000604 for Darwin arm64

Quantizing from 16-bit to 8-bit cut the KV cache by about half. But because the prompt size was small, ultimately, the amount of KV traffic was negligible compared to having to read the weights for every generated token, Performance didn't change, but would degrade if the prompt size was big and filled the context. This is because, in order to do GPU math on quantized weights, you need to first decode the quantized weight into the full 16-bit weight before the math can be done on it. As your context gets bigger, this takes longer and longer and eventually causes slowdowns.

Quantization doesn't make inference faster. It lets you fit roughly two times the context length or two times the concurrent users in the same memory footprint.
