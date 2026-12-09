import json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://127.0.0.1:8080/v1/chat/completions"
PAYLOAD = json.dumps({
    "model": "qwen3-4b",
    "messages": [{"role": "user", "content": "Explain why LLM decode is memory-bandwidth bound in 150 words."}],
    "max_tokens": 200,
    "chat_template_kwargs": {"enable_thinking": False},
}).encode()

def send_one(_):
    t0 = time.perf_counter()
    req = urllib.request.Request(URL, data=PAYLOAD, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read())
    dt = time.perf_counter() - t0
    toks = data["usage"]["completion_tokens"]
    return toks, dt

for n in (1, 4):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n) as pool:
        results = list(pool.map(send_one, range(n)))
    wall = time.perf_counter() - t0
    total_toks = sum(t for t, _ in results)
    avg_user_tps = sum(t / dt for t, dt in results) / n
    print(f"Concurrency {n}: total={total_toks/wall:.1f} tok/s | per-user={avg_user_tps:.1f} tok/s | wall={wall:.2f}s")