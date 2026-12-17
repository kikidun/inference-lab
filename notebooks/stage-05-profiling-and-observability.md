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
