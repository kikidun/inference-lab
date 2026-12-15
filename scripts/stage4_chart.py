import glob
import json
import matplotlib.pyplot as plt

# Load and sort all c_*.json files by concurrency
rows = []
for path in glob.glob("results/stage-04/ex3_sharegpt/c_*.json"):
    with open(path) as f:
        d = json.load(f)
    rows.append({
        "c": d["max_concurrency"],
        "tok_s": d["output_throughput"],
        "p95_ttft": d["p95_ttft_ms"],
        "p95_itl": d["p95_itl_ms"],
    })
rows.sort(key=lambda r: r["c"])

c = [r["c"] for r in rows]
tok_s = [r["tok_s"] for r in rows]
ttft = [r["p95_ttft"] for r in rows]
itl = [r["p95_itl"] for r in rows]

# Print a Markdown table for your README
print("| Concurrency | Output tok/s | p95 TTFT (ms) | p95 ITL (ms) |")
print("| ---: | ---: | ---: | ---: |")
for r in rows:
    print(f"| {r['c']} | {r['tok_s']:.1f} | {r['p95_ttft']:.1f} | {r['p95_itl']:.1f} |")

# Plot two-panel figure
plt.style.use("seaborn-v0_8-whitegrid")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

# Panel 1: Throughput vs p95 TTFT (The Knee)
ax1.plot(tok_s, ttft, marker="o", linewidth=2)
for r in rows:
    ax1.annotate(f"c={r['c']}", (r["tok_s"], r["p95_ttft"]),
                 textcoords="offset points", xytext=(5, 5), fontsize=8)
ax1.set_xlabel("Output Throughput (tok/s)")
ax1.set_ylabel("p95 TTFT (ms)")
ax1.set_title("Latency vs. Throughput (TTFT)")

# Panel 2: Throughput vs p95 ITL
ax2.plot(tok_s, itl, marker="s", color="tab:orange", linewidth=2)
for r in rows:
    ax2.annotate(f"c={r['c']}", (r["tok_s"], r["p95_itl"]),
                 textcoords="offset points", xytext=(5, 5), fontsize=8)
ax2.set_xlabel("Output Throughput (tok/s)")
ax2.set_ylabel("p95 ITL (ms)")
ax2.set_title("Latency vs. Throughput (ITL)")

fig.suptitle("Qwen3-8B (BF16) on 1x L40S — Synthetic shareGPT Sweep", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("ex3_knee_sharegpt.png", dpi=200)