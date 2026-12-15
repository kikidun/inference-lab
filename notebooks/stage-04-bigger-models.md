I've chosen to run Qwen3 8B. 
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

for c in 200 210 219 230 240; do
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

for c in 1 2 4 8 16 32 64 128 200 256; do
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

A possible note for the drop in output tokens per second at concurrency 8 for the synthetic benchmark, Is there the possibility that, in the prompt sample of the 8, there might be one or two unusually long prompts that keep running after the rest finish? While those last requests drain at concurrency 1, the average throughput drops off a cliff. For benchmarking random workloads, it probably makes sense to use a larger number of prompts to smooth out tail variance. 