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