import csv
import os
from datetime import datetime
import matplotlib.pyplot as plt

CSV_PATH = "results/stage-04/ex4_metrics/c_128_metrics.csv"
OUT_PATH = "results/graphics/ex4_metrics.png"

times, kv_pct, pre_raw, running, waiting = [], [], [], [], []

with open(CSV_PATH) as f:
    reader = csv.DictReader(f)
    t0 = None
    for row in reader:
        dt = datetime.strptime(row["timestamp"], "%H:%M:%S")
        if t0 is None:
            t0 = dt
        elapsed = (dt - t0).total_seconds()
        if elapsed < 0:  # handle UTC midnight rollover
            elapsed += 86400
        times.append(elapsed)
        kv_pct.append(float(row["kv_cache_perc"]) * 100.0)
        pre_raw.append(int(float(row["preemptions"])))
        running.append(int(float(row["running"])))
        waiting.append(int(float(row["waiting"])))

# Zero preemptions to the start of this run
pre_delta = [p - pre_raw[0] for p in pre_raw]

# Quick console summary for your lab notebook
steady = [i for i in range(len(times)) if running[i] + waiting[i] >= 120]
print(f"Duration:          {times[-1]:.0f} s ({len(times)} samples)")
print(f"Peak KV Cache:     {max(kv_pct):.1f}%")
print(f"Total Preemptions: {pre_delta[-1]}")
if steady:
    avg_run = sum(running[i] for i in steady) / len(steady)
    avg_wait = sum(waiting[i] for i in steady) / len(steady)
    avg_kv = sum(kv_pct[i] for i in steady) / len(steady)
    print(f"Steady-State Avg:  KV={avg_kv:.1f}% | running={avg_run:.1f} | waiting={avg_wait:.1f}")

# 3-panel stacked plot with shared time axis
plt.style.use("seaborn-v0_8-whitegrid")
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)

# Panel 1: KV Cache Utilization
ax1.plot(times, kv_pct, color="tab:blue", linewidth=1.8)
ax1.axhline(100, color="tab:red", linestyle="--", linewidth=1, alpha=0.6)
ax1.set_ylabel("KV Cache (%)")
ax1.set_ylim(0, 105)
ax1.set_title("KV Cache Utilization")

# Panel 2: Running vs Waiting Requests
ax2.plot(times, running, label="Running", color="tab:green", linewidth=1.8)
ax2.plot(times, waiting, label="Waiting", color="tab:orange", linewidth=1.8)
ax2.axhline(73, color="gray", linestyle=":", linewidth=1.2, label="Predicted KV Wall (~73)")
ax2.set_ylabel("Requests")
ax2.set_title("Active Batch vs. Queue Depth")
ax2.legend(loc="upper right")

# Panel 3: Cumulative Preemptions
ax3.step(times, pre_delta, where="post", color="tab:red", linewidth=1.8)
ax3.set_ylabel("Preemptions (Δ)")
ax3.set_xlabel("Elapsed Time (seconds)")
ax3.set_title("Cumulative Preemptions (Since Run Start)")

fig.suptitle("Qwen3-8B (BF16) on 1x L40S — Reasoning (256/2048) @ c=128", fontsize=12, fontweight="bold")
plt.tight_layout()
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
print(f"Saved chart to {OUT_PATH}")