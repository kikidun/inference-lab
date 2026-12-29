# Inference Lab

I'm learning inference engineering in public. Before each experiment I write down a prediction, then I run it and work out why I was wrong. The notebooks are my raw notes, wrong guesses included.

## Start here: Qwen3-8B on an L40S

Full write-up: [Stage 4](notebooks/stage-04-bigger-models.md)

I rented an L40S, served Qwen3-8B (BF16) with vLLM, and checked my napkin math against reality.

| | Predicted | Measured |
| :--- | ---: | ---: |
| KV cache capacity | 169,727 tokens | 168,448 tokens |
| Throughput rolls over (512 in / 256 out) | 219 concurrent requests | Peaked at 210, fell after 219 |
| Requests that fit in the KV cache (256 in / 2,048 out) | 73 | Fell from 128 running to 73 with the cache full, twice |

The memory math held up. What I missed is that memory wasn't the limit that mattered. On the 512/256 workload, p95 time to first token passed one second between 16 and 32 concurrent requests, long before the KV cache was full.

![p95 latency vs. throughput for Qwen3-8B on an L40S](results/graphics/ex2_knee.png)

## Progress

| Stage | What I did | Status |
| :--- | :--- | :--- |
| [1. Mental model](notebooks/stage-01-mental-model.md) | Timed generation with and without a KV cache. On CPU, the cache made a 1,000-token run about 9x faster. | Complete |
| [2. Memory math](notebooks/stage-02-memory-math.md) | Worked out weight and KV cache sizes by hand, then built a [calculator](scripts/stage2_calc.py). | Complete |
| [3. Run and measure](notebooks/stage-03-run-and-measure.md) | Compared Qwen3-4B on a 3080 Ti and an M4 MacBook Air. Also: [CUDA notes](notebooks/stage-03-CUDA.md). | Complete |
| [4. Bigger models](notebooks/stage-04-bigger-models.md) | Load tested Qwen3-8B on a rented L40S with synthetic, reasoning, and chat workloads. | Complete |
| [5. Profiling and observability](notebooks/stage-05-profiling-and-observability.md) | Built a benchmark client and a Prometheus/Grafana stack. Profiler traces and bottleneck tests are next. | In progress |

## Tools

### Benchmark client

[`scripts/client.py`](scripts/client.py) is an async streaming client for OpenAI-compatible endpoints. It reports time to first token, inter-token latency, throughput, and goodput. In a side-by-side run against `vllm bench serve`, throughput and median inter-token latency were within 3%.

```bash
pip install httpx numpy

python scripts/client.py \
  --url http://localhost:8000/v1/chat/completions \
  --model Qwen/Qwen3-8B \
  --concurrency 16 \
  --num-requests 64 \
  --max-tokens 256
```

### Observability stack

[`observability/`](observability/) runs Prometheus and Grafana locally and scrapes vLLM metrics and NVIDIA DCGM GPU metrics from a remote GPU box over an SSH tunnel. The goal is to tell whether a latency spike came from the client, the scheduler, or the GPU.

```bash
# Forward vLLM (18000) and DCGM exporter (9400) from the GPU host
ssh -N -L 18000:localhost:18000 -L 9400:localhost:9400 root@<host> -p <port>

cd observability
docker compose up -d
```

Grafana runs at `http://localhost:3000`. Add Prometheus (`http://prometheus:9090`) as a data source, then import `dashboard.json`.

## Open questions

- My GuideLLM runs lasted 45 seconds, which wasn't long enough to fill the KV cache. I need longer runs before I trust the goodput numbers.
- How much do chunked prefill settings change inter-token latency under load?

## Repo layout

```
notebooks/      Notes, predictions, and results for each stage
scripts/        Benchmark client, memory calculator, and plotting
observability/  Prometheus, Grafana, and dashboard config
results/        Raw benchmark output and charts
```