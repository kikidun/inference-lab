from __future__ import annotations
import asyncio
from time import perf_counter
import json
from dataclasses import dataclass, field
import httpx
import numpy
import argparse
import os

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Async streaming LLM benchmark client"
    )
    # Connection
    parser.add_argument(
        "--url",
        default="http://localhost:18000/v1/chat/completions",
        help="OpenAI-compatible chat completions endpoint",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-8B",
        help="Model ID served by vLLM (must match /v1/models)",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("VLLM_API_KEY"),
        help="Optional Bearer token (defaults to VLLM_API_KEY env var)",
    )

    # Load profile
    parser.add_argument(
        "-c", "--concurrency",
        type=int,
        default=5,
        help="Max in-flight requests",
    )
    parser.add_argument(
        "-n", "--num-requests",
        type=int,
        default=20,
        help="Total requests to send",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="max_tokens per request",
    )

    # Debugging
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Print HTTP status codes and error bodies on failed requests",
    )
    return parser.parse_args()

API_URL="http://localhost:18000"
API_ENDPOINT="/v1/chat/completions"
ENDPOINT=API_URL+API_ENDPOINT
MODEL="Qwen/Qwen3-8B"

#ARGS to parse
#concurrency c, requests r, output_len o, ttft ttft, itl til, url, model, api_key, verbose, duration
#CONCURRENCY=16
#TOTAL_REQUESTS=300
#OUTPUT_LEN=512
CONCURRENCY=160
TOTAL_REQUESTS=600
OUTPUT_LEN=1024
TTFT_SLO=500
ITL_SLO=50

@dataclass(frozen=True)
class RequestResult:
    ttft: float | None = None
    itls: list[float] = field(default_factory=list)       
    total_latency: float = 0
    output_tokens: int = 0
    error: str | None = None   

async def single_request(client, endpoint, model, prompt, max_tokens):
    params = {
        "model": model,
        "messages": [{
                "role": "user",
                "content": prompt,
            },
            ],
        "max_tokens": max_tokens,
        "stream": True,
        "ignore_eos": True
    }

    #Streaming the response content as text 

    output_tokens = 0
    t_ttft = 0
    t_last_token = 0
    itl_array = []
    t_finish = 0
    t_start = perf_counter()
    try:
        async with client.stream("POST",endpoint, json = params) as response:
            response.raise_for_status()
            async for chunk in response.aiter_lines():
                #We conly care about responses with tokens in them
                if chunk[:4] == "data":
                    payload = chunk[5:].strip() 
                    #if the token is done, we're done
                    if payload == "[DONE]":
                        break
                    data = json.loads(chunk[6:])
                    #skip empty tokens
                    content = data["choices"][0]["delta"].get("content")
                    if not content:
                        continue
                    #record that first token
                    if output_tokens == 0:
                        t_ttft = perf_counter()
                        t_last_token = t_ttft
                    else:
                        this_token = perf_counter()
                        itl_array.append(this_token - t_last_token)
                        t_last_token = this_token
                    output_tokens += 1
                    #print(data["choices"][0]["delta"]["content"])
                    #print("-----")
                if chunk == "[DONE]":
                    break
        t_finish = perf_counter()
        ttft = t_ttft - t_start

        return RequestResult(
            ttft=ttft,
            itls=itl_array,
            total_latency=t_finish - t_start,
            output_tokens=output_tokens,
        )
    except Exception as e:
       return RequestResult(
        total_latency=perf_counter() - t_start,
        error=f"{type(e).__name__}: {e}",
    ) 

async def bounded_request(client, endpoint, model, prompt, max_tokens, semaphore, retries):
    for attempt in range(retries + 1):
        async with semaphore:
            result = await single_request(client, endpoint, model, prompt, max_tokens)
        if result.error is None:
            return result
    return result

def goodput_calc(successes, itl_slo, ttft_slo):
    good_requests = 0
    for success in successes:
        if success.ttft is None or not success.itls:
            continue
        if numpy.percentile(success.itls, 95) * 1000 <= itl_slo:
            if success.ttft*1000 <= ttft_slo:
                good_requests += 1
    return good_requests

async def main(args):
    limits = httpx.Limits(
    max_connections=args.concurrency,
    max_keepalive_connections=args.concurrency,
    )
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    bench_start = perf_counter()
    async with httpx.AsyncClient(limits=limits, headers=headers) as client:
        sem = asyncio.Semaphore(args.concurrency)
        prompt = "Tell me a 500-word story about your uncle."
        print("sending request")
        tasks = [
            bounded_request(client, args.url, args.model, prompt, args.max_tokens, sem, 3)
            for _ in range(args.num_requests)
        ]
        results = await asyncio.gather(*tasks)
        bench_end = perf_counter()

        #aggregations
        successes = [r for r in results if r.error is None]
        failures = [r for r in results if r.error is not None]

        if args.verbose and failures:
            for i, f in enumerate(failures[:5]):
                print(f"[failure {i+1}] {f.error}")

        if not successes:
            print("All requests failed.")
            return
        if not successes:
            print("All requests failed.")
            return
        
        #We're going to add "one" ITL to the array for each success. 
        #that "one" itl happens for every itl in the success itl array
        flat_itls_array = [itl for r in successes for itl in r.itls]
        ttft_array = [r.ttft for r in successes]
        total_tokens = sum([r.output_tokens for r in successes])
        bench_time = bench_end - bench_start
        output_throughput = total_tokens / bench_time
        p50_itl, p95_itl, p99_itl = numpy.percentile(flat_itls_array, [50, 95, 99])
        p50_ttft, p95_ttft, p99_ttft = numpy.percentile(ttft_array, [50, 95, 99])
        good_requests = goodput_calc(successes, ITL_SLO, TTFT_SLO )

        print("Total Requests: " + str(len(results)))
        print("Success Rate: " + str((len(successes)/len(results))*100) + "%")
        print("TTFT: " + "p50: "+ str(p50_ttft*1000) + "ms, p95: " + str(p95_ttft*1000) + "ms, p99: " + str(p99_ttft*1000)+"ms")
        print("ITL: " + "p50: "+ str(p50_itl*1000) + "ms, p95: " + str(p95_itl*1000) + "ms, p99: " + str(p99_itl*1000)+"ms")
        print("Benchmark Elapsed Time: " + str(bench_time) + " seconds")
        print("Total Output Tokens: " + str(total_tokens) + " tokens")
        print("Output Throughput: " + str(output_throughput) + "tok/s")
        print("Number of good requests: " + str(good_requests))
        print("Goodput: " + str(good_requests/bench_time))
        #print("Output tokens: " + str(result.output_tokens)) 
        #print("Time to First Token: " + str(result.ttft)+" seconds")
        #print("Inter-Token Latency: " + str(sum(result.itls)/len(result.itls))+" seconds")
        #print("Total Latency: " + str(result.total_latency) + " seconds")
if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main(args))
