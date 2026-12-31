Question: as a model generates one new token at a time during decode, how does it produce $Q$, $K$, and $V$, and why do we cache past $K$ and $V$ vectors in VRAM while throwing away past $Q$ vectors?

Answer: The queries, the keys, and the values are used by multiplying the queries by the keys and the queries by the values in order to get the relevant KQ and VQ matrices. It's not worth caching past Q vectors because they are only used to generate their respective keys and values matrices, whereas the resulting key and value matrices are used in subsequent token generation. 

Actual answer: Q is not used in generating K or V. Each token's hidden state vector, or x, is multiplied in parallel by three separate learned weight matrices, WQ, WK, and WV, which produces its own Q, K, and V vectors independently. 

The new token Q is multiplied against all keys to produce attention weights or scoring how relevant every past token is 

Second Those attention weights are multiplied by the values to get a weighted blend of information about the past tokens. 
![alt text](../results/stage-05/qkv.png)

Because decoder-only LLMs are causal (past tokens never look forward at future tokens), earlier tokens' outputs are already finalized, so only the newest token is asking a question Q against the history. So past queries are safe to discard immediately. 

During prefill of prompt length S, there are two different flop regimes competing inside each layer

Linear projections and MLP (computing $Q, K, V$, output projections, and the feed-forward layers) Costs roughly 2p flops per token. So total cost scales linearly with sequence length. It is O(s). 

Attention itsself ($QK^T$ and weighting $V$) Every token attends to every preceding token, so cost scales quadratically. It is O(s²). 

If a customer scales their prompt from 2,000 tokens to 32,000 tokens, which is 16 times longer, roughly how much more compute do the linear layers do versus the attention matrix do? What does that mean for how TTFT behaves at short prompts compared to very long prompts? 

The linear layers will have to do 16 times more compute. 
The attention will go from 2,000² to 32,000². 
4,000,000 to 1,024,000,000 FLOPS? a 31x increase
*did my math wrong, 25x 4m is 100m, not 1B

TTFT is going to be way shorter at short prompts. Presumably up to the prompt length that maxes out the flops per cycle.

Attention Types
![alt text](../results/stage-05/MHA.png)
Multi Head Attention
- MHA computes the query, key, and value matrices for each attention head. 
- During inference, all keys and values are cached for faster inference, but it can limit the max sequence length and batch size. 
- maximum expressiveness, maximum GPU bill

![alt text](../results/stage-05/MQA.png)
Multi Query Attention
- The keys and values are shared across all of the different attention heads, instead of each head having its own set of keys and values. 
- Apparently leads to quality degradation and training instability. 
- Every query head shares 1 KV head. much smaller than GQA, since 1 KV head is always smaller that groups

![alt text](../results/stage-05/GQA.png)
Grouped Query Attention
- A fusion between MHA and MQA by introducing a number of subgroups of query heads, with each having a single key-value head 
- splits query heads into groups, 1 KV cache per group
- Nearly MHA quality at a fraction of the memory

![alt text](../results/stage-05/MLA.png)
Multi Head Latent Attention
- Instead of reducing KV heads like in MQA and GQA, MLA jointly compresses the key and value into a latent vector. 
- "latent" means a compressed representation
- like a tiny zip file in VRAM instead of a raw KV head.
- Before caching, the model projects each token's K and V information down into one small compressed latent vector, caches only that vector, and projects it back up on the fly during attention
- DeepSeek v3 uses it for MHA like quality at a KV footprint comparable to MQA, 90% smaller than MHA

In your Stage 3 L40S benchmarks on Qwen/Qwen3-8B, GQA gave you 147,456 bytes/token because the model uses 32 query heads sharing 8 KV heads. If Qwen3-8B had used MHA instead of GQA, how many times larger would its KV cache per token be—and what would that do to your max concurrency on the L40S?

I do remember putting 32 * 8 in my calculation, so it would be:

1. What's the KV Cache size in kb PER token? 
2 * 2 * 36 * 4096 = 589,824 bytes per token
4. How many MB of KV cache for a 4096 token user?
589,824 * 4096 = 2,415,919,104 = 2.415GB
4. Max concurrent 4k users?
12GB - 1.5GB - 8GB = 2.5GB
VRAM - Overhead - Weights = Remaining VRAM
2.5/2.41 = 1.037, round down to 1 user. 

I see the problem, I calculated it using the 12GB VRAM my 3080Ti has. 

If I do the math based on 40 GB, then I should have about 23 GB free, so I should have about room for 10 users. 

Between weight-only quantization (W4A16, like AWQ/GPTQ) and weight + activation quantization (W8A8, like FP8), which one actually speeds up compute-bound prefill vs. mostly helping memory-bandwidth-bound decode, and why? Take your best intuitive guess.
Weight and activation quantization will speed up compute-bound prefill because prefill needs to load the weights and has to do less computation on quantized activation. Weight-only quantization will help with bandwidth-bound decode because there's fewer bytes of weights to read. 