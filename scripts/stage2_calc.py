from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    name: str
    params_b: float        # Billions of parameters (e.g., 8.0)
    layers: int            # num_hidden_layers
    kv_heads: int          # num_key_value_heads
    head_dim: int          # head_dim


@dataclass(frozen=True)
class GPUSpec:
    name: str
    vram_gb: float         # Total VRAM in GB
    bandwidth_gbs: float   # Memory bandwidth in GB/s


# --- The 4 core Stage 2 formulas ---

def calc_weights_gb(params_b: float, weight_bytes: float) -> float:
    """Total model weight footprint in GB."""
    return params_b * weight_bytes


def calc_kv_bytes_per_token(model: ModelConfig, kv_bytes: float) -> float:
    """KV cache memory for 1 token across all layers (in bytes)."""
    return 2 * model.layers * model.kv_heads * model.head_dim * kv_bytes


def calc_decode_ceiling_tps(weights_gb: float, bandwidth_gbs: float) -> float:
    """Theoretical single-stream decode ceiling in tokens/sec."""
    return bandwidth_gbs / weights_gb


def calc_max_concurrent_seqs(
    vram_gb: float,
    weights_gb: float,
    overhead_gb: float,
    kv_bytes_per_tok: float,
    context_len: int,
) -> int:
    """Max concurrent sequences at a fixed context length."""
    available_bytes = (vram_gb - weights_gb - overhead_gb) * 1e9
    if available_bytes <= 0:
        return 0
    kv_per_seq_bytes = kv_bytes_per_tok * context_len
    return int(available_bytes // kv_per_seq_bytes)


# --- Wrapper function ---

def size_deployment(
    model: ModelConfig,
    gpu: GPUSpec,
    weight_bytes: float = 2.0,   # FP16=2, FP8=1, INT4=0.5
    kv_bytes: float = 2.0,       # KV cache is usually kept in FP16 even with INT4 weights
    context_len: int = 4096,
    overhead_gb: float = 1.5,    # CUDA runtime, activations, fragmentation buffer
) -> dict:
    weights_gb = calc_weights_gb(model.params_b, weight_bytes)
    kv_per_tok = calc_kv_bytes_per_token(model, kv_bytes)
    max_seqs = calc_max_concurrent_seqs(
        gpu.vram_gb, weights_gb, overhead_gb, kv_per_tok, context_len
    )
    fits = (gpu.vram_gb - weights_gb - overhead_gb) > 0
    tps_ceiling = calc_decode_ceiling_tps(weights_gb, gpu.bandwidth_gbs) if fits else 0.0

    return {
        "model": model.name,
        "gpu": gpu.name,
        "w_bytes": weight_bytes,
        "weights_gb": weights_gb,
        "kv_kb_tok": kv_per_tok / 1e3,
        "kv_mb_seq": (kv_per_tok * context_len) / 1e6,
        "max_seqs": max_seqs,
        "tps_ceiling": tps_ceiling,
        "fits": fits,
    }


# --- Example matrix runner (prints a Markdown table) ---

if __name__ == "__main__":
    models = {
        "qwen3-4b": ModelConfig("Qwen3-4B", 4.0, 36, 8, 128),
        "llama-8b": ModelConfig("Llama 3.1 8B", 8.0, 32, 8, 128),
        "llama-70b": ModelConfig("Llama 3.1 70B", 70.0, 80, 8, 128),
    }

    gpus = {
        "3080ti": GPUSpec("RTX 3080 Ti (12 GB)", 12, 912),
        "l4": GPUSpec("L4 (24 GB)", 24, 300),
        "a100": GPUSpec("A100 (80 GB)", 80, 2039),
        "h100": GPUSpec("H100 (80 GB)", 80, 3350),
    }

    # (model_key, gpu_key, weight_bytes, kv_bytes)
    scenarios = [
        ("qwen3-4b", "3080ti", 2.0, 2.0),   # FP16 on your card
        ("llama-8b", "3080ti", 0.5, 2.0),   # INT4 weights, FP16 KV on your card
        ("llama-8b", "l4", 2.0, 2.0),
        ("llama-8b", "l4", 1.0, 1.0),
        ("llama-8b", "a100", 2.0, 2.0),
        ("llama-8b", "h100", 1.0, 1.0),
        ("llama-70b", "l4", 1.0, 1.0),      # Won't fit
        ("llama-70b", "a100", 2.0, 2.0),    # Won't fit
        ("llama-70b", "h100", 1.0, 1.0),    # Tight fit
    ]

    print("| Model | GPU | W (B) | Weights (GB) | KV/tok (KB) | 4K Seq (MB) | Max 4K Seqs | 1-Stream Ceiling |")
    print("|  :---  |  :---  |  ---:  |  ---:  |  ---:  |  ---:  |  ---:  |  ---:  |")

    for m_key, g_key, w_b, kv_b in scenarios:
        r = size_deployment(models[m_key], gpus[g_key], weight_bytes=w_b, kv_bytes=kv_b)
        seqs_str = str(r["max_seqs"]) if r["fits"] else "OOM"
        tps_str = f"{r['tps_ceiling']:.0f} tok/s" if r["fits"] else "—"
        print(
            f"| {r['model']} | {r['gpu']} | {r['w_bytes']} | "
            f"{r['weights_gb']:.1f} | {r['kv_kb_tok']:.1f} | "
            f"{r['kv_mb_seq']:.0f} | {seqs_str} | {tps_str} |"
        )