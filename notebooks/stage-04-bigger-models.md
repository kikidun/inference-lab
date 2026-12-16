## TL;DR — Qwen3-8B (BF16) on 1x L40S (vLLM 0.32.0)

I rented an L40S to benchmark Qwen3-8B and see how close my napkin math got to reality.

* **KV cache math:** I predicted `24.95 GB` (`169,727` tokens) and got `23.13 GiB` (`24.84 GB`) and `168,448` tokens—about `0.4%` off once I sorted out the binary vs. decimal GB conversion.
* **KV wall, meet interactive latency wall:** I predicted the knee at `219` users on the `512/256` sweep. Throughput peaked right around `219` before dropping off from preemptions, so the KV wall math held up, but interactive latency (< 1-2s TTFT and < 50ms ITL) broke way earlier (`c=16–32`) because of chunked prefill interference.
* **Watching it happen live:** Scraping `/metrics` on the `256/2048` reasoning run at `c=128` showed the running/waiting balancing act happen in real time. Once KV cache hit `100%`, vLLM kicked running requests back to waiting until running dropped right down to the predicted `73`-user wall, racking up two waves of `55` preemptions.
* **GuideLLM:** Differentiating between closed-loop testing with VLLM Bench Serve and open-loop testing with Guide LLM. If I only looked at vLLM, I would have thought that the L40S could only deliver `43%` of its peak interactively. With realistic spaced-out poisson traffic, we can actually get `83%`. 

| Workload | Interactive Knee (`<1s` TTFT, `<50ms` ITL) | Peak Output tok/s | KV Wall / Rollover |
| :--- | :--- | ---: | :--- |
| **Synthetic (`512/256`)** | `c=16–32` (`571–961 tok/s`) | `2,231.7` (`c=210`) | `c ≈ 219` (preemption hook-back) |
| **Reasoning (`256/2048`)** | `c=32–45` (`~971 tok/s`) | `1,678.6` (`c=128`) | `c ≈ 73` (TTFT goes vertical, ITL plateaus) |
| **ShareGPT (Real Chat)** | `c=32–45` (`~552 tok/s`) | `1,352.8` (`c=96`) | `c ≈ 96–128` (throughput rolls over) |

![Reasoning metrics](../results/graphics/ex4_metrics.png)

It's time to start running models on a more capable GPU. I've chosen to run Qwen3 8B. 

Exercise 1

I'm going to go hunt down its config.json on Hugging Face so I can figure out how big I think the key-value cache will be and how many tokens I think will be in that cache. 

"hidden_size": 4096,
"head_dim": 128,
"num_hidden_layers": 36,
"num_key_value_heads": 8,

Key/Value * head_dim * kv heads * layers
2 * 128 * 8 * 36  = 73,728 * 2(bytes) = 147,456 bytes per token

*For Qwen, at least, model.safe_tensors.index.json has a total size field under metadata that lists the total size of the model in bytes. 

48GB at 0.9 utilization is 43.2 GB
         weights  overhead
43.2GB - 15.256GB - 3GB = 24.95GB

The calculator says that we could have 4 32k sequences. So that means we could handle a 128k context?

 I think about 24.95 GB will be left for the KV cache, assuming 3 GB of headroom for activations and CUDA graphs. 

Bytes per token is going to be 147,456, which seems to keep coming up. The spreadsheet says approximately 128,000 KV cache tokens. But my math of 24.95 GB / 147 KB comes out to 169,727, but I'm betting that that's a binary-to-decimal GB issue somewhere along the way. (The spreadsheet had the L40S at 40 GB of memory, which is incorrect and makes up the 30% difference. )

#reference:
#vllm serve Qwen/Qwen3-4B \
  --dtype float16 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90
vllm command ill use:
    vllm serve Qwen/Qwen3-8B \
    --dtype bfloat16 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.90

I did forget that I will be trying to run 128 concurrent requests of 512 in, 256 out. 
thats 98,304 total. The spreadsheet says that we can do 37 concurrent 4K sequences. 
That means 74 2k sequences. or 128 1K sequences. If need be, we can reduce the sequence size to more closely bound the request size. 

I thought that "derived from the model config" in the vLLM docs meant that it would automatically fit the maximum context length to the video memory size. But it actually means that the vLLM server pulls max position embeddings from config.json, which happens to be 40,960 for Qwen3-8B. 

Paged attention means that VLLM does not pre-allocate the maximum context length per request. It creates one shared pool of KV cache blocks and hands out blocks dynamically as each request grows, so setting our maximum context length high will not interfere with 128 concurrent requests. 

I will be using RunPod to rent this L40S. nvm vast.ai

It's been 3 minutes since the instance was created. And it says that this can take anywhere from minutes to hours if the image is not fully cached? 

Status: 1e2ddf0383df: Pull complete

I had to use `supervisor ctl` to kill everything. I don't know if that was good or not. 
Can't get the instance to release its memory. 

I created my own template and put the VLLM model and VLLM args to be what I want it to be, and deleted my old instance and created a new one. 

1. vLLM kv allocation compared to hypothesis?
Hypothesis: 24.95GB and 169,727 tokens in the KV cache
Reality: 23.13GB and 168,448 tokens in the KV cache
2. gap between numbers
~7.3% fewer GB than hypothesized
~0.75% fewer tokens than hypothesized
these numbers being ~1000x away from each other is suspicious to me
(I slipped on my decimal-to-percent conversion. There are 0.75% fewer tokens than hypothesized, not 0.0075%.)
(Similarly, I got by the decimal gigabytes and binary gigabytes when determining KV allocation. in the same units they are 24.95GB and 24.84GB and are 0.4% apart.)
3. Explain the gap
Well I notice That free memory on device is 44.39 GiB. 
Weights take 15.54GiB, 1.28GiB for peak, and 0.05GiB for CUDAGraphs. 
So 1.33GiB of peak and CUDAgraphs.

A "48GB" L40S actually has 44.39GiB after binady conversion and ECC overhead

vLLM 0.32.0, 23.13GB and 168,448 tokens in the KV cache

Exercise 2

run vllm bench serve across concurrency 1, 2, 4, 8, 16, 32, 64, 128 on the random dataset (512 input / 256 output), plot output tok/s vs. p95 TTFT and p95 ITL, and mark the knee.

I will use the concurrency bench script from stage 3

for c in 1 2 4 8 16 32 64 128 200 256; 
    do   
        echo "=== Concurrency: $c ===";
        vllm bench serve --backend openai --base-url http://127.0.0.1:8000 --model Qwen/Qwen3-8B --dataset-name random --random-input-len 512 --random-output-len 256 --num-prompts $((c * 4)) --max-concurrency $c --metric-percentiles 50,95,99;
    done

Predictions:
Where will the knee land and why?
8B paramaeters at bf16, 512 in, 256 out. 
L40S does 362.05 TFLOPS on BF16
768 tokens per user, 128 users = 98,304 tokens
        (knee and OI noodling)
        Operational intensity belongs to the workload. 
        It changes with the model, quantization, and batch size. 
        Total FLOPS / Total Bytes moved

        During decode, every weight parameter does two floating-point operations per token in your batch while reading W bytes per weight.
        For BF16, the twos cancel. 
        
        L40S: 
        362050 GFLOPS / 864GBs
        362050/864 = 419.04 FLOPS/byte (Ridge point)
        BF16 means 2 Bytes per weight
        Operational Intensity = Total FLOPS / Bytes moved
        Total FLOPS = Weights * 2(multiply and add) * batch size
        8,000,000,000 * 2 = 16,000,000,000 FLOPS
        Bytes moved = Weights * Bytes per weight
        8,000,000,000 * 2 = 16,000,000,000

        Operational intensity = 16,000,000,000/16,000,000,000 = 16/16 = 1 FLOPS/Byte at Batch size 1

        Batch size 8
        Total FLOPS = Weights * 2(multiply and add) * Batch Size
        8,000,000,000 * 2 * 8 = 128,000,000,000 FLOPS
        Bytes moved = Weights * Bytes per weight
        8,000,000,000 * 2 = 16,000,000,000

        Operational intensity = 128,000,000,000/16,000,000,000 = 8/1 = 8 FLOPS/Byte at Batch size 8

        Batch size 64
        Total FLOPS = Weights * 2(multiply and add) * Batch Size
        8,000,000,000 * 2 * 64 = 1,024,000,000,000 FLOPS
        Bytes moved = Weights * Bytes per weight
        8,000,000,000 * 2 = 16,000,000,000

        Operational intensity = 1,024,000,000,000/16,000,000,000 = 64/1 = 64 FLOPS/Byte at Batch size 64

        For weight-dominated BF16 decode, flops per byte is just batch size B. 

        So, with a ridge point of 419 flops per byte, theoretically, a batch size of 419 would be possible. 
        However, our maximum KV cache is 168,448, And each user has 768 tokens. 
        168,448 / 768 gives 219.3 repeating, or 219 users before we hit the kv cache wall. 
The knee happens at 219 concurrent users. 

mkdir -p results/ex2_random

for c in 1 2 4 8 16 32 64 128 200 210 219 230 240 256; do
    n=$((c * 4))
    [ $n -lt 20 ] && n=20
    echo "=== Concurrency: $c (prompts: $n) ==="
    vllm bench serve \
        --backend openai \
        --base-url http://127.0.0.1:18000 \
        --model Qwen/Qwen3-8B \
        --dataset-name random \
        --random-input-len 512 \
        --random-output-len 256 \
        --num-prompts $n \
        --max-concurrency $c \
        --seed $c \
        --metric-percentiles 50,95,99 \
        --save-result \
        --result-dir results/ex2_random \
        --result-filename "c_${c}.json"
done

![Synthetic 512/256 Sweep](../results/graphics/ex2_knee.png)
| Concurrency | Output tok/s | p95 TTFT (ms) | p95 ITL (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 45.8 | 42.7 | 25.5 |
| 2 | 86.1 | 54.8 | 23.3 |
| 4 | 169.0 | 62.8 | 26.0 |
| 8 | 315.4 | 334.5 | 29.0 |
| 16 | 570.8 | 653.2 | 30.1 |
| 32 | 960.9 | 1189.4 | 29.3 |
| 64 | 1485.9 | 2177.3 | 64.4 |
| 128 | 2014.5 | 4448.0 | 180.4 |
| 200 | 2230.8 | 7235.0 | 209.4 |
| 210 | 2231.7 | 7874.8 | 216.7 |
| 219 | 2230.0 | 8345.7 | 222.6 |
| 230 | 2181.8 | 8770.5 | 230.6 |
| 240 | 2092.6 | 9328.1 | 231.4 |
| 256 | 2080.4 | 9610.0 | 224.6 |

Total throughput decreased after 219 because, as the number of concurrent users grew past what the KV cache could support, vLLM was preempting blocks from the KV cache and recomputing them on the fly (which is not great because you pay GPU compute for the same tokens twice). 

Big change in inter-token latency between 32 and 64 concurrent users. 
My first thought was that it could be something about hitting a memory hierarchy size limit, but After some research, it was chunked prefill. I'm going to have to do a deep dive into chunked prefill to really work this out. 

Today I learned about another wall. If an application had, say, a hard limit of a 2-second time to first token and 50 ms inter-token latency, instead of 219 users like I had predicted, you can really only support 32, or realistically, probably something like 40, maybe 50. The KV cache wall is indeed 219 users, but the interactive latency wall is 32 users and 16 users if you need to be under a second for time to first token. 

Exercise 3

mkdir -p results/ex3_reasoning
mkdir -p results/ex3_sharegpt

         reasoning 
for c in 1 4 8 16 32 64 96 128; do
    n=$((c * 2))
    [ $n -lt 5 ] && n=5
    echo "=== Reasoning Concurrency: $c (prompts: $n) ==="
    vllm bench serve \
        --backend openai \
        --base-url http://127.0.0.1:18000 \
        --model Qwen/Qwen3-8B \
        --dataset-name random \
        --random-input-len 256 \
        --random-output-len 2048 \
        --num-prompts $n \
        --max-concurrency $c \
        --seed $c \
        --metric-percentiles 50,95,99 \
        --save-result \
        --result-dir results/ex3_reasoning \
        --result-filename "c_${c}.json"
done

chat

wget -nc https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json

for c in 1 4 8 16 32 64 96 128; do
    n=$((c * 2))
    [ $n -lt 20 ] && n=20
    echo "=== ShareGPT Concurrency: $c (prompts: $n) ==="
    vllm bench serve \
        --backend openai \
        --base-url http://127.0.0.1:18000 \
        --model Qwen/Qwen3-8B \
        --dataset-name sharegpt \
        --dataset-path ShareGPT_V3_unfiltered_cleaned_split.json \
        --num-prompts $n \
        --max-concurrency $c \
        --seed $c \
        --metric-percentiles 50,95,99 \
        --save-result \
        --result-dir results/ex3_sharegpt \
        --result-filename "c_${c}.json"
done
2 Workloads:
reasoning workload 256 in / 2048 out
chat distribution with sharegpt dataset

Reasoning:
Where does the KV Capacity wall go?
Well at 2,304 tokens per user, 168,448 / 2,304 gives 73.1x capacity as our kv wall.
Compared to 512/256 will TTFT or ITL become the binding constraing first? 

I would think inter-token latency would become the binding constraint first because, with fewer tokens going in, I think prefill will be much faster, so we'll generate a token much quicker. 

Real Chat:
Where does the KV Capacity wall go?
I guess it's kind of impossible to say, but assuming an equal distribution of token lengths up to 32k, maybe 15? Knowing the distribution of shared GPT would be helpful. ("Lots of turns in the hundreds of tokens, plus a long tail of multi-thousand-token prompts") so higher than 15. 30?

Compared to 512/256 will TTFT or ITL become the binding constraing first? 
It's hard to say, but I would think inter-token latency, because the lengths of the outputs will be considerably longer than 256 sometimes. 


while true; do
    ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
    curl -s http://127.0.0.1:18000/metrics | awk -v ts="$ts" '
        /^vllm:kv_cache_usage_perc[{ ]/      { kv=$NF }
        /^vllm:num_preemptions(_total)?[{ ]/ { pre=$NF }
        /^vllm:num_requests_running[{ ]/     { run=$NF }
        /^vllm:num_requests_waiting[{ ]/     { wait=$NF }
        END { printf "%s,%.4f,%.0f,%.0f,%.0f\n", ts, kv+0, pre+0, run+0, wait+0 }
    ' | tee -a results/ex3_reasoning/metrics.csv
    sleep 1
done

Reasoning Results:
![Reasoning 256/2048 Sweep](../results/graphics/ex3_reasoning.png)
| Concurrency | Output tok/s | p95 TTFT (ms) | p95 ITL (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 45.6 | 40.6 | 22.2 |
| 4 | 166.1 | 110.3 | 24.8 |
| 8 | 317.4 | 191.0 | 26.6 |
| 16 | 573.3 | 354.2 | 30.7 |
| 32 | 971.3 | 675.1 | 38.6 |
| 64 | 1492.2 | 1369.3 | 54.2 |
| 96 | 1575.1 | 4473.4 | 61.2 |
| 128 | 1678.6 | 9149.2 | 64.3 |

ShareGPT Results:
![ShareGPT Sweep](../results/graphics/ex3_sharegpt.png)
| Concurrency | Output tok/s | p95 TTFT (ms) | p95 ITL (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 45.9 | 50.0 | 25.1 |
| 4 | 152.5 | 79.9 | 26.1 |
| 8 | 138.7 | 172.9 | 24.1 |
| 16 | 228.8 | 313.5 | 27.8 |
| 32 | 551.8 | 517.9 | 30.4 |
| 64 | 944.3 | 1241.9 | 58.9 |
| 96 | 1352.8 | 1747.3 | 61.1 |
| 128 | 1326.0 | 2275.2 | 80.6 |


Reasoning Results:
Where did the KV Capacity wall go?
At 2,304 tokens per user, I had predicted a 73.1x capacity as the key value wall. 
The P95 time to first token goes vertical after 64 but before 96, which is in the range of 73. 
Compared to 512/256 did TTFT or ITL become the binding constraing first? 
I thought ITL would go up much faster and become a binding constraint because of how many tokens coming out were required. But looking at the graph, it looks like throughout the concurrency, the inter-token latency only ever makes it to like 65 at concurrency 128. But it does look like the cutoff for 50 ms would be about halfway between 32 and 64. 

Real Chat:
Where did the KV Capacity wall go?
My initial guess was 15, and so my second two guesses were 20 and 30 because I don't know the distribution of ShareGPT. The graphs are really quite weird, but I do see a drop in output throughput and a severe spike in TTFT after 96 concurrent users, so I'm guessing that the KV wall is somewhere in there. The KV wall went up, presumably because of all of the users with small prompts. 

Compared to 512/256 did TTFT or ITL become the binding constraing first? 
I thought inter-token latency, because the lengths of the outputs will be considerably longer than 256 sometimes. 
In this case, inter-token latency goes over 50, somewhere between 32 and 64, maybe 50? And time to first token breaks 1 second around 45 and breaks 2 seconds sometime after 96. So it does seem that 45 satisfies both constraints. 

Conclusions

Inter-token latency on experiment 2 was a lot higher than experiment 3. 180 ms to 64 ms at the same copncurrency
The 1:8 input-to-output ratio meant much fewer interruptions by chunked prefill compared to the 2:1 input-to-output ratio. 
It's also interesting because once we passed 75 or so requests, the inter-token latency stayed pretty flat, but the time to first token spiked. This is because the request comes in and is waiting because there's no room in the KV cache. The time to first token is ticking, but there aren't actually any tokens being generated for that request. 

A possible note for the drop in output tokens per second at concurrency 8 for the ShareGPT benchmark, Is there the possibility that, in the prompt sample of the 8, there might be one or two unusually long prompts that keep running after the rest finish? While those last requests drain at concurrency 1, the average throughput drops off a cliff. For benchmarking variable-length workloads, it probably makes sense to use a larger number of prompts to smooth out tail variance. 

Exercise 4

Running the reasoning workload at concurrency 128, what will these four metrics show during steady state? 
The vLLM benchmarks phases:

    ramp-up phase - Client fires all the initial requests at once. 

    steady-state phase - Running + waiting = 128. Requests are mid-decode, and finishing requests are immediately replaced by new ones from the prompt pool

    ramp-down phase - No new prompts remain in the pool, so waiting hits zero, running trickles down to zero, and the KV cache empties out. 

vllm:kv_cache_usage_perc - This should stay relatively high but fluctuate up and down as results finish and are replaced. Result 1 will take the most KV cache, right as it's finishing up and holding the prompt and all of the reasoning in memory, but when it finishes, it's replaced by a prompt that is only one-ninth as large. I expect it to stay between 70% and 100%.  

vllm:num_requests_running - The number of requests running, I think, is going to go up to about 70 and then stay there because that's the KV concurrency the card can withstand. 

vllm:num_requests_waiting - I would expect to see about 50 of these at any given time, being 128 - the running requests 

vllm:num_preemptions - I think that we're going to see a lot of preemptions at 128 concurrency. We can only hold about 70-something users in memory at once, so I expect the preemptions to be slowly rising during steady state. 

As I'm watching, it looks like it took about 25 seconds for the first preemption to show up after memory hit 98.79%. 

Interestingly enough, the requests running tend to stay at 128. It seems to be evicting all of the KV. As the reasoning grows, the number of requests running is slowly dropping towards about 70. It does appear that it got all the way down to 73 running and 55 waiting. 
measuring exercise 4:
mkdir -p results/ex4_metrics

# Start 1s scraper in background (prints to terminal + saves CSV)
echo "timestamp,kv_cache_perc,preemptions,running,waiting" | tee results/ex4_metrics/c_128_metrics.csv
(while true; do
    ts=$(date -u +"%H:%M:%S")
    curl -s http://127.0.0.1:18000/metrics | awk -v ts="$ts" '
        /^vllm:kv_cache_usage_perc[{ ]/      { kv=$NF }
        /^vllm:num_preemptions(_total)?[{ ]/ { pre=$NF }
        /^vllm:num_requests_running[{ ]/     { run=$NF }
        /^vllm:num_requests_waiting[{ ]/     { wait=$NF }
        END { printf "%s,%.4f,%.0f,%.0f,%.0f\n", ts, kv+0, pre+0, run+0, wait+0 }
    ' | tee -a results/ex4_metrics/c_128_metrics.csv
    sleep 1
done) &
SCRAPER_PID=$!
trap "kill $SCRAPER_PID 2>/dev/null" EXIT

# Run Reasoning (256/2048) at c=128
vllm bench serve \
    --backend openai \
    --base-url http://127.0.0.1:18000 \
    --model Qwen/Qwen3-8B \
    --dataset-name random \
    --random-input-len 256 \
    --random-output-len 2048 \
    --num-prompts 256 \
    --max-concurrency 128 \
    --seed 128 \
    --metric-percentiles 50,95,99 \
    --save-result \
    --result-dir results/ex4_metrics \
    --result-filename "c_128.json"

# Stop scraper cleanly
kill $SCRAPER_PID 2>/dev/null
wait $SCRAPER_PID 2>/dev/null
![Reasoning metrics](../results/graphics/ex4_metrics.png)
KV cache utilization percentage stayed really high until the number of running requests dwindled from 128 down to about 73, and then dropped to 15. I realized that the running requests dropped so suddenly because they all finished at the same time, not because of a problem. They all finished at the same time, and the KV cache dropped below 20% and then began to fill up again as the waiting requests began to run. The preemptions started again once the 128 running requests started to run up against the KV cache wall. It is interesting to watch. At 148 seconds, it is interesting to watch the KV cache utilization rocket from under 20% up to 68% over the course of a few seconds (as VLLM re-prefills the preempted requests), compared to how long it took to go from 20% to 68% KV cache at the beginning. 


The running and waiting numbers did their dance, always totaling about 128, and you could see requests get kicked out of running and back to waiting.


Cool to watch the preemptions happen as the running requests begin to drop. Stay steady as the number of running requests goes back up until the KV cache wall gets hit again. 

Exercise 5 is running Guide LLM.


guidellm run     --backend kind=openai_http,target=http://127.0.0.1:18000,model=Qwen/Qwen3-8B     --data kind=synthetic_text,prompt_tokens=512,output_tokens=256     --profile kind=sweep,sweep_size=8,strategy_type=poisson     --constraint kind=max_duration,seconds=45     --output kind=json,path=results/ex5_guidellm/sweep.json     --output kind=html,path=results/ex5_guidellm/report.html

What is Goodput?
Well, raw throughtput counts everything the GPU spits out. Even if a user waits 8 seconds for the first token. 

goodput is the rate of requests per second or tokens per second that satisfy your SLOs. 

It separates usable capacity from raw capacity. Past a certain point, raw throughput stays high, but goodput collapses because the requests that are coming in aren't finishing fast enough to be useful. 

Looking at exercise 2 numbers...
P95 TTFT < 2000 ms and P95 ITL < 100 ms 
1. Predict the maximum goodput in requests per second. 
It looks like concurrency 32 outputs, 960.9 tokens per second, with 1,189.4 ms P95 TTFT and 29.3 ms P95 ITL. Concurrency: 64, outputs 1,485.9 tokens per second, with 2,177.3 ms p95 TTFT and 64.4 ms p95 ITL. Requests per second is output tokens per second divided by output tokens per request. 256 output tokens per request. Between 3.75 and 5.8 requests per second seem to be doable within the SLOs.
2. Predict what happens to TTFT once the incoming arrival rate crosses the server's max drain rate. 
It's going to start rising as requests have to wait before even being computed. Surely, in the real world, there's a way to keep requests off of the hardware so that goodput stays as high as possible.  
3. Predict: What percentage of the L40S's peak raw throughput do I expect to actually be usable as interactive goodput? 
Just based on looking at the output from exercise 2, I would expect about half.

Looking at the results, it looks like the test didn't run for long enough or wasn't intense enough. I'm rerunning the benchmark. 

pip install guidellm
mkdir -p results/ex5_guidellm
guidellm run \
    --backend kind=openai_http,target=http://127.0.0.1:18000,model=Qwen/Qwen3-8B \
    --data kind=synthetic_text,prompt_tokens=512,output_tokens=256 \
    --profile '{"kind":"poisson","rate":[1,2,3,4,5,6,7,8,9,10,12],"prefetch":250}' \
    --constraint kind=max_duration,seconds=45 \
    --constraint kind=over_saturation,min_seconds=30,mode=enforce \
    --seed kind=static,value=42 \
    --output kind=html,path=results/ex5_guidellm/report.html \
    --output kind=csv,path=results/ex5_guidellm/summary.csv

Questions to answer:
1. Strict goodput? Looser goodput?
The benchmark never runs up against the TTFT SLO. Strict ITL SLO breaks after 8, and loose ITL SLO breaks after 9.
2. What constraint broke first? 
ITL. The ITL broke much earlier than in exercise 2, I think. 
3. closed-loop vs open-loop TTFT?
Thundering herd of all the requests arriving at t=0 for vllm bench serve caused TTFT to be big.
4. If you convert exercise 2 into requests per second, where does the jump in the guide LLM charts land relative to that theoretical ceiling? 
5. What percentage of the peak raw throughput is usable under each SLO tier? 
Poisson at 9 gives us 1879 output tokens per second, which is about 84% of the 2231 tok/s we achieved in exercise 2. poisson at 8 is 1852 or close enough. 
6. Why didn't TTFT explode? 
The 45-second test wasn't long enough to fill all of the KV cache slots. 

