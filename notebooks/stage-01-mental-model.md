## Experiment 1: KV Cache On vs. Off (CPU vs. RTX 3080 Ti)
# Stage 1: The Mental Model

## Environment
- **Date:** 2026-12-08
- **Hardware:** RTX 3080 Ti (12 GB, 912 GB/s) on WSL2 Ubuntu
- **Stack:** PyTorch (CUDA), Hugging Face `transformers`, `Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2.5-3B`

The object of this experiment is to benchmark and chart the total generation time in milliseconds per token that my personal PC is capable of. 

I will be using the CPU with and without cache and my GPU with and without cache. 

I'm using Qwen2.5-0.5B

The test was generating a set of 50, 200, 500, and 1,000 tokens using the CPU and the GPU, both with cache enabled and disabled. 

As I'm watching it run, I am impressed that the time per token stayed pretty consistent when using the cache. 

CPU

| `use_cache` | Tokens | Total Time (s) | ms / token |
| :---------- | -----: | -------------: | ---------: |
| `True`      |     50 |          4.821 |      96.42 |
| `True`      |    200 |         19.050 |      95.25 |
| `True`      |    500 |         48.303 |      96.61 |
| `True`      |   1000 |         97.728 |      97.73 |
| `False`     |     50 |          6.648 |     132.95 |
| `False`     |    200 |         47.620 |     238.10 |
| `False`     |    500 |        242.889 |     485.78 |
| `False`     |   1000 |        897.722 |     897.72 |
GPU

| `use_cache` | Tokens | Total Time (s) | ms / token |
| :---------- | -----: | -------------: | ---------: |
| `True`      |     50 |          1.885 |      37.71 |
| `True`      |    200 |          7.100 |      35.50 |
| `True`      |    500 |         16.408 |      32.82 |
| `True`      |   1000 |         33.506 |      33.51 |
| `False`     |     50 |          1.532 |      30.64 |
| `False`     |    200 |          7.915 |      39.58 |
| `False`     |    500 |         17.024 |      34.05 |
| `False`     |   1000 |         36.723 |      36.72 |
Without the KV cache on CPU, the ms/token grew linearly with the sequence length. 

The ms/token never really changed on the 3080, so the model must not be big enough. I am overhead bound. I'm gonna run it again with a 3B model. 

Running the 3-billion-parameter model, it looks like the time per token started at 61 ms, then was 51, then 58 ms. The final one was 54 ms per token. 

The 3-billion-parameter model with the cache off finally showed an uptick in time per token at 80 ms for a 1,000-token sequence. 
use_cache  tokens   total_s    ms/tok    
True       50       3.058      61.16     
True       200      10.342     51.71     
True       500      29.353     58.71     
True       1000     54.271     54.27     
False      50       2.485      49.70     
False      200      10.410     52.05     
False      500      29.913     59.83     
False      1000     80.822     80.82     


I'm going to run the 500-million-parameter model at 500, 1,000, 2,000, 4,000, and 8,000 token lengths to get a nice graph. 

use_cache  tokens   total_s    ms/tok    
True       500      18.647     37.29     
True       1000     35.698     35.70     
True       2000     69.576     34.79     
True       4000     141.047    35.26     
True       8000     279.129    34.89     
False      500      19.331     38.66     
False      1000     37.524     37.52     
False      2000     76.454     38.23     
False      4000     214.361    53.59     
False      8000     727.837    90.98  

Honestly not nearly as high as I thought it would get. 

Using the cache, every time the sequence length doubled, the amount of time it took approximately doubled but the time per token stayed the same, meaning we were overhead-bound the entire time. 

Skipping the cache, doubling the sequence length really impacted the time per token when going from 2,000 to 4,000, where it jumped versus cached. 