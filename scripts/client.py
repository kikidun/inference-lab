import asyncio
from time import perf_counter
import json
import dataclasses
import httpx

API_URL="http://localhost:8000"
API_ENDPOINT="/v1/chat/completions"
ENDPOINT=API_URL+API_ENDPOINT
MODEL="Qwen/Qwen3-1.7B"


async def single_request(client, endpoint, model, prompt, max_tokens):
    params = {
        "model": model,
        "messages": [{
                "role": "user",
                "content": prompt,
            },
            ],
        "max_tokens": max_tokens,
        "stream": True
    }

    #Streaming the response content as text 

    output_tokens = 0
    t_ttft = 0
    t_last_token = 0
    itl_array = []
    t_finish = 0
    t_start = perf_counter()
    async with client.stream("POST",endpoint, json = params) as response:
        async for chunk in response.aiter_lines():
            #We conly care about responses with tokens in them
            if chunk[:4] == "data":
                payload = chunk[5:].strip() 
                #if the token is done, we're done
                if payload == "[DONE]":
                    break
                data = json.loads(chunk[6:])
                #skip empty tokens
                if data["choices"][0]["delta"]["content"] == "":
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
    print("Output tokens: " + str(output_tokens))
    ttft = t_ttft - t_start
    print("Time to First Token: " + str(ttft)+" seconds")
    print("Inter-Token Latency: " + str(sum(itl_array)/len(itl_array))+" seconds")
    #print("Total Latency: " + str(sum(itl_array)) + " seconds")
    print("Total Latency: " + str(t_finish - t_start) + " seconds")


            

async def main():
    async with httpx.AsyncClient() as client:
        prompt = "Tell me a 500-word story about your uncle."
        response = await single_request(client, ENDPOINT, MODEL, prompt, 1000 )

asyncio.run(main())