Building instrumentation to see why latency knees and KV cache walls happen and prove whether a spike is on a client, the CPU scheduler, or the GPU.

Exercises:
1. Build an async I/O streaming benchmark client and validate it within 5% of vLLM Bench Serve. 
2. Build a Docker Compose observability stack consisting of Prometheus, Grafana, vLLM metrics, and NVIDIA DCGM exporter. 
3. Capture and read a PyTorch/Nsight Profiler trace to identify prefill, decode, and CPU scheduling gaps. 
4. Inject a client-side bottleneck versus a server-side bottleneck and contrast their fingerprints across Grafana and the trace. 
5. Cold walkthrough separating client and network overhead, CPU scheduling, and GPU saturation 

Exercise 1:
Concurrency control: How will you fire N concurrent streaming requests without accidentally spawning unbounded tasks or starving the event loop? (And what happens to your HTTP connection pool if you don't configure it explicitly?)
I don't know how I would fire that many concurrent streaming requests without spawning unbounded tasks, because I'm not 100% sure when I would be spawning unbounded tasks. I don't think that I know enough about the event loop to tell you when I would be starving it. I do understand the idea of an HTTP connection pool, and it's probably going to need to be bigger than n. If the pool only has 10 connections in it and I fire 20 concurrent streaming requests, it's just going to do 10 at a time, is my thought. 

Measuring TTFT (first non-empty token): Exactly when do you start the clock, what clock function should you use, and how will you filter out empty SSE chunks, role-only deltas, or keep-alive frames so you record the true first token?
I think you start the clock when the request is successfully received by the server. I think that I should use `time.perf_counter` because it measures elapsed time from an arbitrary start point at the highest available resolution. SSE chunks, roll-only deltas, and keep-alive frames are all responses received from the server. SSE is a server-sent event. A role-only delta is the first thing you get back from the OpenAI API. It looks like you want to view `choices[0].delta` to see what changed since the last chunk. I assume that's where the tokens will be. Keep lives are supposed to start with a colon. 

Measuring ITL: Once that first non-empty token arrives, how will you capture and store inter-token latencies for the rest of the stream?
I'm not sure how to record the inter-token latency because I don't think that I necessarily get one token at a time, so I might have to compute, overall, rather average inter-token latency. 

Computing goodput: Given an explicit SLO (e.g., your Stage 3 targets of p95 TTFT and p95 ITL, or per-request SLO thresholds), how do you define and calculate goodput from your collected request records?
I think that I would define good put as being the highest concurrent requests achieved while complying with TTFT and ITL or per-request SLO thresholds. In order to know exactly how to calculate it, my initial impression is that I would need to know how the data is stored. But if I can figure out how to calculate it, maybe I can figure out how to store the data. 

I'm using `perf_counter()` for benchmarking times. It lets you set a high-precision timestamp at any point in your code and compare them later. 
server start:
vllm serve Qwen/Qwen3-1.7B   --dtype float16   --max-model-len 4096   --gpu-memory-utilization 0.60


First successful run output:
Output tokens: 200
Time to First Token: 0.03136021096725017 seconds
Inter-Token Latency: 0.5537180401078875 seconds
Total Latency: 110.1898899814696 seconds

Output tokens: 954
Time to First Token: 0.30543727800250053 seconds
Inter-Token Latency: 2.616149037217945 seconds
Total Latency: 2493.1900324687012 seconds

after changing the number of output tokens to 1,000 I noticed that the inter-token latency seems unreasonably high and determined that it's because I was never actually resetting the last token time.

Output tokens: 993
Time to First Token: 0.03733467502752319 seconds
Inter-Token Latency: 0.005550914408236314 seconds
Total Latency: 5.55018141400069 seconds

After writing a wrapper function and setting up the semaphore, I managed to use `asyncio.gather` to get all of the results. 

Total Requests: 10
Benchmark Elapsed Time: 12.909668485983275 seconds

With the single run taking 5.55 seconds and the batch of 10 taking 12.9 seconds, it's clear that the requests are being run concurrently instead of sequentially. 
The time taken is a little bit over exactly 2x because of the way that VLLM feeds request number 6 in for prefill while requests 2 through 5 are still decoding. 

How do we separate successful request results from failed ones? 
It would help to know the output of a failed request. Maybe there is an async IO gather function to count failed tasks versus completed ones? 
- `gather` returns a plain Python list of request results, one object per request, in the order that I created the task. A simple list comprehension should be able to pull the successes and failures. 
How do I grab percentiles? Do we flatten ITLs across successful requests, or take each request's average ITL first? 
We can either flatten all individual ITLs across all requests into one giant list and take the average from that list. 
- We don't want to take an average of averages, so creating one big list is the way forward. Plus, it catches mid-generation stalls. 

How do I count good requests and compute good put requests per second using benchmark elapsed time? 
Initially, I thought that I would need to run the tool multiple times to find the goodput. I think that I was conflating maximum good put and good put for a single run. 
For a single run of goodput, I check each request in successes and check whether or not it met the per-request SLO, and count how many passed, and then divide that by the number of seconds the test took. 

aggregation block
1. Get the total requests, successes, and failures, maybe error percentage. 
2. Time to first token: P50, P95, and P99 
3. Flattened ITL P50, P95, P99 in milliseconds 
4. Total output throughput, which is total output tokens divided by elapsed time 
5. Good: put requests per second against an explicit SLO I pick. 

Output:
Total Requests: 20
Success Rate: 100.0%
TTFT: p50: 20.521803497103974ms, p95: 227.26764140243176ms, p99: 241.44470269151495ms
ITL: p50: 6.083039508666843ms, p95: 6.435434965533204ms, p99: 6.782158908317796ms
Benchmark Elapsed Time: 23.453199321986176 seconds
Total Output Tokens: 18130 tokens
Output Throughput: 773.0288627617662tok/s
Number of good requests: 20
Goodput: 0.8527621210830295

vllm apples-to-apples comparison
The important things to make sure are the same:
- the number of requests
- the concurrency
- the prompts being used
- output length
- prefix caching
I think that's it.

vllm serve Qwen/Qwen3-1.7B   --dtype float16   --max-model-len 4096   --gpu-memory-utilization 0.60  --no-prefix-caching
vllm bench serve \
        --base-url http://127.0.0.1:8000 \
        --model Qwen/Qwen3-1.7B \
        --dataset-name random \
        --backend openai-chat \
        --endpoint /v1/chat/completions \
        --request-rate inf \
        --random-input-len 20 \
        --random-output-len 1000 \
        --num-prompts 20 \
        --max-concurrency 5 \
        --ignore-eos


I definitely expect the VLLM bench serve to be more accurate, but I'm curious to see how close our results are. I would think that they are more efficient at counting and wrote code that runs faster than mine. 

my run:
Total Requests: 20
Success Rate: 100.0%
TTFT: p50: 27.250964427366853ms, p95: 340.823354764143ms, p99: 340.8837869029958ms
ITL: p50: 6.345541914924979ms, p95: 7.221590029075742ms, p99: 8.337037463206798ms
Benchmark Elapsed Time: 25.958135596942157 seconds
Total Output Tokens: 19971 tokens
Output Throughput: 769.35417512622tok/s
Number of good requests: 20
Goodput: 0.7704713585961844

============ Serving Benchmark Result ============
Successful requests:                     20        
Failed requests:                         0         
Maximum request concurrency:             5         
Benchmark duration (s):                  25.30     
Total input tokens:                      560       
Total generated tokens:                  20000     
Request throughput (req/s):              0.79      
Output token throughput (tok/s):         790.44    
Peak output token throughput (tok/s):    850.00    
Peak concurrent requests:                10.00     
Total token throughput (tok/s):          812.57    
---------------Time to First Token----------------
Mean TTFT (ms):                          81.54     
Median TTFT (ms):                        28.94     
P99 TTFT (ms):                           253.67    
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          6.25      
Median TPOT (ms):                        6.24      
P99 TPOT (ms):                           6.36      
---------------Inter-token Latency----------------
Mean ITL (ms):                           6.25      
Median ITL (ms):                         6.27      
P99 ITL (ms):                            6.97      
==================================================

Pretty cool to see my benchmark script be within 5% on all of the core metrics. VLLM Benchserve uses AIOHTTP, which has lower per-chunk Python parsing overhead than HTTPX. 

Exercise 2
Observability stack with Prometheus, Grafana and DCGM exporter 

The objective is to build a dashboard to be the ground truth for bottleneck isolation. When my async IO client reports a latency spike, I can compare client-side numbers against server-side histograms and DCGM utilization to separate client/networking overhead from scheduler/KV cache pressure or raw GPU saturation. 

I decided to go for a local stack that connects to my Vast AI instance over SSH. This way, I don't have to do anything special for setup or teardown. 

Scrape interval?
I would assume something pretty quick would make sense so that we can see things change over time. Is 1 second too fast? I would think things like 15 or 30 seconds would be too slow, and we would end up missing critical data. unless Prometheus accumulates data so that scraping every 5 seconds would give us the past 5 seconds of information 

I went with a 1-second scrape interval. Although Prometheus requires the scrape timeout to be less than or equal to the scrape interval, with 1 second, any SSH hiccup or CPU stall could cause a dropped scrape. If this happens, I can increment the scrape interval to 2 seconds. 



ssh -N -L 18000:localhost:18000 -L 9400:localhost:9400 root@<host> -p <port>
ssh -N -L 18000:localhost:18000 -L 9400:localhost:9400 root@70.27.210.7 -p 53084 



I did find a panic in NVIDIA driver v1.2.1 where the old exporter fails to sanitize the brackets out of a field name, so I upgraded to v2.2.0 successfully. 

Our dashboard is loosely equivalent to the golden signals of latency, traffic, errors, and saturation. 

Organized from a top-down view, it's symptom into engine into silicon. 

1. User Facing - latency and traffic
2. vLLM scheduler - Queuing and internal saturation 
3. Hardware - physical saturation 

Four rules for building your own dashboards 
1. Shared time access 
2. Low panel count 
3. Visualize SLO thresholds 
4. Percentiles, never just averages 

Prompt QL refresher:
Gauges are a value that goes up and down like a speedometer. 
Counters: C'mon
- Pretty useless on its own, but good wrapped in rate to get events per second over a sliding window. 
- rate(vllm:num_preemptions_total[30s])
Histograms: which are counters split into buckets
- Counts the number of requests with TTFT under 0.1 seconds. Another bucket counts the requests with TTFT under 0.5 seconds. Another under 1 second, etc. 
- The rate command looks at what landed in all of those buckets over the last 30 seconds and finds the bucket where the 95th percentile falls. 
- histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[30s])))

If I want my benchmark to last any aooreciable amount of time, I think the input size/prompt, the output size, and the concurrency are knobs I can easily twist. (in retrospect, concurrency will make it run faster not slower unless I scale number of requests too)

If TTFT spikes from the client, what will the graphs look like for:
client/network overhead:

row 1: ttft might not actually move. the client measured from when the request is sent but the dashboard records when it was recieved. itil doesn't necessarily need to move.
row 2: kv will look underutilized and healthy, waiting queue should be empty or otherwise normal. no preemptions.
row 3: totally normal or even underutilized hardware


saturation:
row 1: numbers climbing
row 2: full KV cache, growing waiting requests, and rising preemptions
row 3: full utilization graphs. 

I ended up writing this section of this exercise on a plane, and testing the latency and token time was undoable due to general plane internet latency. Committing and trying again after the trip. 

Run 1:
python scripts/client.py -c 16 -n 250 --max-tokens 256 --verbose
Run 2:
python scripts/client.py -c 128 -n 450 --max-tokens 512 --verbose

Test 1 showed Negligible KV cache utilization and a P95 TTFT of about 225 ms 
Test 2 got the KV cache up to about 23%, but with the TTFT not very different from run 1. The ITL was about double compared to run 1.

~/inference-lab$ python scripts/client.py -c 16 -n 250 --max-tokens 256 --verbose
sending request
Total Requests: 250
Success Rate: 100.0%
TTFT: p50: 170.77930748928338ms, p95: 219.4430580828339ms, p99: 230.54673353675753ms
ITL: p50: 19.74583847913891ms, p95: 33.75232139369471ms, p99: 39.242835610639304ms
Benchmark Elapsed Time: 83.34802253101952 seconds
Total Output Tokens: 64000 tokens
Output Throughput: 767.864648212634tok/s
Number of good requests: 250
Goodput: 2.9994712820806018

~/inference-lab$ python scripts/client.py -c 128 -n 450 --max-tokens 512 --verbose
sending request
Total Requests: 450
Success Rate: 100.0%
TTFT: p50: 260.5291389627382ms, p95: 395.3814913867973ms, p99: 399.4689500005916ms
ITL: p50: 26.29601862281561ms, p95: 32.8759585507214ms, p99: 38.83659820770846ms
Benchmark Elapsed Time: 54.434880250832066 seconds
Total Output Tokens: 230400 tokens
Output Throughput: 4232.580267253885tok/s
Number of good requests: 447
Goodput: 8.211646612250375

Exercise 3
PyTorch Profiler and Perfetto Trace Analysis 

PyTorch profile is the performance report or trace generated by PyTorch's built-in profiling tool. Captures detailed runtime and memory metrics during model training or inference, so you can pinpoint performance bottlenecks. 

Perfetto is a trace processor that parses, queries, and examines recorded performance traces. 

I ran my benchmarks and got a 31 MB trace file. The 2-second bounded PyTorch profiler window via /start_profile and /stop_profile 

![alt text](../results/stage-05/perfetto.png)
Engine Core 2600 is the CPU process running vLLM's engine loop scheduler and PyTorch kernel launch calls. 
Engine core 0 is GPU 0, where the actual CUDA streams and GPU kernels execute. 

Zoomed in until the GPU track was full of individual execute_context-0 generation calls. Each one of these is a forward pass and decode step. 
measured one and it came in at 27ms, 711 microseconds and 389 nanoseconds. 

I think that is my first time organically encoutering a microsecond OR nanosecond scale mewasuremtn in my life. 


nvjet_, cutlass_, or ampere_bf16_s16816gemm are GEMM matmuls
flash_fwd or paged_attention for Attention

Insert screenshot of one transformer layer.
![alt text](../results/stage-05/layer.png)
The left half is MLP]Linear projections, and the right half is attention. 

Each decode step looks like it takes 27ms 
![alt text](../results/stage-05/decode.png)
Qwen3-8B in BF16 has 16GB of weights
L40S has 864 GB/s bandwidth
16GB/864GB/s = 18.5ms is the fastest I can read weights once from VRAM
27ms step at concurrency 16 means I get 68% peak memory bandwitdh 

The Dominant GPU kernel per decode step looks like it's cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8
16x16 shape. Cutlass selected a small M tile specifically tuned for my small decode batch at concurrency 16. 

The time between GPU executions is 2 ms. 
2 ms / 27 ms = 7.4% overhead

Exercise 4 exit check:
1. Why did vLLM v1 split your layer into two separate blocks (piecewise_backend.py on the left, vllm::unified_attention_with_output on the right) instead of compiling the entire transformer layer into one monolithic CUDA graph?
H: I don't know a ton about CUDA graphs, but I would guess it did it because separating it into two blocks allows for the operation to be cached more efficiently.
A: CUDA Graphs Can replay with near-zero CPU overhead as long as the shapes don't change. Attention deals with variable sequence lengths and changing KV cache blocks. By splitting the two, vLLM can use a CUDA graph for the linear math while letting attention run eagerly outside the graph.

2. If you re-ran this exact trace at c=1 and saw the GPU idle gap jump from 2 ms to 8 ms while the burst shrank to 19 ms, what bottleneck would you be hitting, and what vLLM feature is specifically designed to fix it?
H: If the idle gap jumped to 8 ms and burst shrank to 19 ms, that means I would be spending almost half of my time on overhead. I would be hitting the limits of my memory bandwidth. I can't go very much faster because the fastest I could possibly read weights is 18.5 ms. I would think that prompt caching might be specifically designed to fix it? Or the usage of CUDA graphs to minimize launch overhead?
A: Prompt caching was a decent guess, but it just speeds up prefill by reusing KV cache rather than closing inter-step CPU gaps. CUDA graphs are directly designed to crush Python CPU kernel launch overhead by firing a whole block of kernels in one call. 

3. What two local artifacts from today's session should you verify are saved on your machine (and excluded from git if too large)?
H: vLLM version details and the vllm traces.
A: The outputs from the benchmarks and the traces directory 

Observability loop complete!
Client-side latency and goodput, Server and GPU telemetry with Prometheus and Grafana, Kernel-level execution with PyTorch Profiler and Perfetto 

Diagnostic runbook for triaging the four main failure modes:
- prefill compute-bound
User Facing Symptom: TTFT spikes, ITL stays mostly flat
vLLM: Requests waiting is low. KV cache usage percentage is moderate, and preemptions are zero. 
GPU: SM utilization pinned 90-100%. Long dense GEMM blocks in Perfetto 
Lever to pull: Enabling or tuning chunked prefill, Enabling prefix caching or adding replicas 

- decode memory bandwidth-bound
User Facing Symptom: TTFT stays flat, but ITL rises steadily with concurrency. 
vLLM: Requests waiting: 0. KV cache usage percentage well below 90%. 0 preemptions. 
GPU: GPU memory bandwidth near ceiling. Perfetto shows 90%+ GPU duty cycle. 
Lever to pull: Quantize weights to shrink bytes read per step, Use speculative decoding or scale out. 

- KV cache/preemption-bound
User Facing Symptom: TTFT and ITL blow up. Throughput drops as load rises. 
vLLM: KV cache usage is pinned above 95%. Requests waiting climbs. Preemptions rise over zero. 
GPU: Periodic spikes of redundant prefill compute, as evicted requests have to restart 
Lever to pull: Lower the maximum number of sequences, Raise GPU memory utilization, Quantize KV cache, cap the max model length, or add VRAM. 

- CPU/scheduler-bound
User Facing Symptom: ITL is higher than it should be, especially at low concurrency. 
vLLM: Requests waiting is 0. KV cache usage is low. 0 preemptions. 
GPU: SM utilization low or choppy. Perfetto shows wide empty white gaps between GPU bursts while the CPU thread is busy. 
Lever to pull: Ensure that the CUDA graphs are not disabled. Enable async scheduling and try to reduce Python or tokenizer overhead. 

Synthetic incident scenarios:

Scenario A: "The Sudden Cliff"
Users report that responses are stalling mid-stream for 5–10 seconds, and your P99 ITL just jumped from 45 ms to 1,800 ms.

Layer 1: P50 TTFT is 180 ms, P99 TTFT is 6.2 s. Throughput fell by 20% compared to 10 minutes ago even though traffic increased.

Layer 2: vllm:num_requests_running = 140, vllm:num_requests_waiting = 32, vllm:kv_cache_usage_perc = 0.98, vllm:num_preemptions_total is climbing by ~8/min.

Layer 3: GPU SM util is bouncing between 75% and 95%.

Bottleneck: KV cache exhausted
Proof: ITL rocketing up, throughput falling as traffic increases. kv cache above 95% and pre-emptions climbing
First fix to attempt: We could lower the maximum number of sequences because there are 32 waiting to run, and we would like to drop preemptions to avoid restarting evicted requests. 


Scenario B: "The Idle Ferraris"
You spin up a brand-new vLLM container to test a low-latency single-user (c=1) voice assistant.

Layer 1: ITL is 31 ms (~32 tok/s), even though your back-of-the-envelope math says Qwen/Qwen3-8B BF16 on an L40S should read weights in ~18.5 ms.

Layer 2: vllm:num_requests_running = 1, vllm:num_requests_waiting = 0, vllm:kv_cache_usage_perc = 0.01, vllm:num_preemptions_total = 0.

Layer 3: GPU SM util is 38%. You pull a Perfetto trace and see 19 ms GPU bursts separated by 12 ms white gaps, and the CPU track shows hundreds of individual cudaLaunchKernel calls per step.

Bottleneck: CPU scheduling overhead 
Proof: 19 ms GPU bursts separated by 12 ms white gaps mean that we're spending like 40% of our time idle. Way slower ITL than math says. 
First fix to attempt: Make sure graphs are enabled so we don't waste time launching hundreds of cudaLaunchKernel calls. 


Scenario C: "The Long-Context Jitter"
Your service normally handles short 200-token chat prompts smoothly, but a new customer starts sending 8,000-token RAG documents.

Layer 1: Existing chat users complain that their streaming text "freezes" for ~400 ms every few seconds, then resumes smoothly.

Layer 2: vllm:kv_cache_usage_perc = 0.42, vllm:num_requests_waiting = 0, vllm:num_preemptions_total = 0.

Layer 3: GPU SM util spikes to 99% during every freeze; Perfetto shows normal 25 ms decode bursts interrupted by occasional 380 ms solid GEMM blocks.

Bottleneck: Prefill. 
Proof: Inter-token latency spikes with medium cache usage percentage. Spiky SM utilization on the GPU 
First fix to attempt: I would maybe try chunked prefill because it's clear that the chat users are fine until a customer dumps an 8,000-token document into the queue. Then the GPU pauses generation to prefill the big document. If we chunked the prefill, maybe it wouldn't all happen at once. 
*Chunked prefill is enabled by default, so the actual lever to pull is lowering the maximum number of batched tokens, for example, down towards 2,048. This caps how many tokens of the 8,000-token RAG prompt can run in a single scheduler step, trading a slightly longer TTFT for the RAG user in exchange for smooth, stall-free ITL for everyone else. 

Scenario D: "The Phantom Latency"
Your client.py benchmark reports terrible user-facing numbers during a load test, and the product team wants to double the GPU budget.

Layer 1 (client.py): P95 TTFT = 950 ms, P95 ITL = 85 ms.

Layer 1 (Prometheus /metrics): vllm:time_to_first_token_seconds P95 = 110 ms, vllm:time_per_output_token_seconds P95 = 24 ms.

Layer 2: vllm:num_requests_running = 32, vllm:num_requests_waiting = 0, vllm:kv_cache_usage_perc = 0.14, vllm:num_preemptions_total = 0.

Layer 3: GPU SM util is 50%; Perfetto shows healthy 24 ms decode bursts with 1.5 ms idle gaps.

Bottleneck: There is no bottleneck. 
Proof: Healthy TTFT and ITL, No requests waiting, none preempted. Light KV cache usage. Barely any downtime. 
First fix to attempt: Look at how the client is measuring time to first token. 

Scenario E: "The Goodput Wall"
You're serving Qwen/Qwen3-8B (BF16) on an L40S at c=128. Your product has a strict 50 ms P95 ITL SLO.

Layer 1: Throughput is a healthy ~3,400 tok/s and P95 TTFT is 140 ms, but P95 ITL just crept up to 58 ms (breaching SLO).

Layer 2: vllm:num_requests_running = 128, vllm:num_requests_waiting = 0, vllm:kv_cache_usage_perc = 0.24, vllm:num_preemptions_total = 0.

Layer 3: GPU SM util is 94%; Perfetto shows ~93% GPU duty cycle (~2 ms idle gaps) dominated by BF16 CUTLASS GEMMs.

Bottleneck: Memory decode bottleneck 
Proof: Plenty of KV cache available. Nothing waiting, nothing preempted. Nicely busy GPU. 
First fix to attempt: See if we can quantize it, so we have to read less per token. or scale out. 

five for five!

