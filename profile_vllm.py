#!/usr/bin/env python3
"""
Measures the time of each layer during prefill on vLLM and estimates the upper bound of the speedup
from the "last-layer skip" (no patch needed). Written against the source of vLLM 0.33.0.

- Runs vLLM in the same process (VLLM_ENABLE_V1_MULTIPROCESSING=0) and attaches hooks to each layer of the model
- torch.compile and CUDA Graph are disabled (enforce_eager=True), so that the hooks run reliably and
  the conditions match the patched version
- One request at a time, generating with max_tokens=1 (= prefill only). Prefix caching is disabled
- By default the whole prompt is processed in one forward (no chunking).
  With --max-num-batched-tokens, prefill is chunked as in normal vLLM operation

Usage:
  python profile_vllm.py --model Qwen/Qwen3.5-2B --seq-lens 1024,4096,16384,32768,65536 --json vllm_qwen35.json
  python profile_vllm.py --model Qwen/Qwen3-1.7B --seq-lens 1024,4096,16384,32768 --json vllm_qwen3.json

Text input (--prompt-file; text_prompt.py must be in the same folder):
  python profile_vllm.py --model Qwen/Qwen3.5-2B --seq-lens 1024,4096,16384,32768,65536 \
      --prompt-file war_and_peace.txt --json vllm_qwen35_text.json
  For every seq_len the prompt is cut from the start of the text (--prompt-offset). If the text is too short, it is repeated

Gemma 4 (local = sliding-window attention combined with global attention):
  python profile_vllm.py --model google/gemma-4-12B --seq-lens 1024,4096,16384,32768,65536 --json vllm_gemma4_12b.json
  - Layers are grouped by kind: full (global) / sliding (local) / linear (Gated DeltaNet etc.)
  - For MoE layers (26B A4B etc.), the time of the last layer's MoE (router + experts) is also shown
  - On A100, vLLM switches the attention backend of all layers to TRITON_ATTN (local and global layers have different head_dim)
"""

import os

# Must be set before importing vLLM
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import argparse
import json
import statistics
import time

import torch
import torch.nn as nn

import text_prompt


# ---------------------------------------------------------------------------
# Model structure
# ---------------------------------------------------------------------------

def find_decoder_layers(model: nn.Module):
    """Return (name, ModuleList) of the text decoder layers."""
    best = None
    for name, mod in model.named_modules():
        if (
            isinstance(mod, nn.ModuleList)
            and name.endswith("layers")
            and len(mod) > 1
            and type(mod[0]).__name__.endswith("DecoderLayer")
        ):
            if best is None or len(mod) > len(best[1]):
                best = (name, mod)
    if best is None:
        raise RuntimeError("Decoder layers not found")
    return best


def layer_kind(layer: nn.Module) -> str:
    """full (attention over all tokens) / sliding (sliding-window attention) / linear (linear attention etc.)"""
    if hasattr(layer, "linear_attn"):
        return "linear"
    if hasattr(layer, "self_attn"):
        sa = layer.self_attn
        if getattr(sa, "is_sliding", False):          # Gemma 4 etc.
            return "sliding"
        if getattr(getattr(sa, "attn", None), "sliding_window", None):   # setting of vLLM's Attention layer
            return "sliding"
        return "full"
    return "other"


def wants_language_model_only(model_name: str) -> bool:
    """Whether to load a model distributed as a VLM as text-only (when --language-model-only auto)."""
    name = model_name.lower()
    return any(k in name for k in ("qwen3.5", "qwen3_5", "gemma-4", "gemma4"))


def attn_shapes(layers, kinds) -> str:
    """head_dim and number of KV heads per kind of attention layer (for display)."""
    seen = {}
    for l, k in zip(layers, kinds):
        if k in ("full", "sliding"):
            a = l.self_attn.attn
            seen.setdefault(k, (getattr(a, "head_size", "?"), getattr(a, "num_kv_heads", "?"),
                                getattr(a, "num_heads", "?"), getattr(a, "sliding_window", None)))
    parts = []
    for k, (hd, nkv, nh, sw) in seen.items():
        parts.append(f"{k}: head_dim={hd}, heads={nh}, kv_heads={nkv}" + (f", window={sw}" if sw else ""))
    return " / ".join(parts) if parts else "-"


def qkv_kv_fraction(attn: nn.Module) -> float:
    """Fraction of K and V in the fused qkv_proj output (for estimating the variant that also skips the Q projection)."""
    q_size = getattr(attn, "q_size", None)
    kv_size = getattr(attn, "kv_size", None)
    if q_size is None or kv_size is None:
        return float("nan")
    q_part = q_size * (2 if getattr(attn, "attn_output_gate", False) else 1)
    return 2 * kv_size / (q_part + 2 * kv_size)


# ---------------------------------------------------------------------------
# Timing hooks (CUDA events)
# ---------------------------------------------------------------------------

class Timer:
    def __init__(self):
        self.records: dict[str, list] = {}
        self.handles = []

    def attach(self, name: str, module: nn.Module):
        def pre(mod, inp):
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self.records.setdefault(name, []).append([ev, None])

        def post(mod, inp, out):
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self.records[name][-1][1] = ev

        self.handles.append(module.register_forward_pre_hook(pre))
        self.handles.append(module.register_forward_hook(post))

    def reset(self):
        self.records = {}

    def elapsed_ms(self) -> dict[str, float]:
        torch.cuda.synchronize()
        return {
            name: sum(s.elapsed_time(e) for s, e in pairs if e is not None)
            for name, pairs in self.records.items()
        }

    def attach_span(self, name: str, first: nn.Module, last: nn.Module):
        """Record the time from the start of first to the end of last as one span.
        vLLM's model classes replace __call__, so hooks on the model itself do not fire;
        instead, the first and last decoder layers bracket "the whole decoder-layer stack"."""
        def pre(mod, inp):
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self.records.setdefault(name, []).append([ev, None])

        def post(mod, inp, out):
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self.records[name][-1][1] = ev

        self.handles.append(first.register_forward_pre_hook(pre))
        self.handles.append(last.register_forward_hook(post))

    def calls(self, name: str) -> int:
        return len(self.records.get(name, []))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seq-lens", default="1024,4096,16384,32768,65536")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--max-num-batched-tokens", type=int, default=None,
                    help="if given, prefill is chunked (if not, the largest seq_len is processed in one forward)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--runner", choices=["v1", "v2"], default="v1",
                    help="vLLM model runner. The patch only works with V1, so the baseline is also measured with V1")
    ap.add_argument("--per-layer", action="store_true", help="also print the time of every layer")
    ap.add_argument("--json", help="path to save the results as JSON")
    ap.add_argument("--language-model-only", choices=["auto", "yes", "no"], default="auto",
                    help="load a VLM as text-only (auto: yes for Qwen3.5 and Gemma 4)")
    text_prompt.add_args(ap)
    args = ap.parse_args()

    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1" if args.runner == "v2" else "0"  # must be set before importing vLLM
    from vllm import LLM, SamplingParams
    import vllm

    seq_lens = [int(s) for s in args.seq_lens.split(",")]
    max_len = max(seq_lens) + 16
    budget = args.max_num_batched_tokens or max_len

    llm_kwargs = dict(
        model=args.model,
        dtype=args.dtype,
        enforce_eager=True,
        enable_prefix_caching=False,
        max_model_len=max_len,
        max_num_batched_tokens=budget,
        max_num_seqs=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    # Qwen3.5 and Gemma 4 are distributed as VLMs, so load them as text-only
    lmo = args.language_model_only
    if lmo == "yes" or (lmo == "auto" and wants_language_model_only(args.model)):
        llm_kwargs["language_model_only"] = True
    llm = LLM(**llm_kwargs)

    # --- Get the model and attach hooks (same process, so the reference can be used directly) ---
    state = {}

    def setup(model):
        state["model"] = model
        return None

    llm.apply_model(setup)
    model = state["model"]
    layers_name, layers = find_decoder_layers(model)
    kinds = [layer_kind(l) for l in layers]
    last = layers[-1]

    timer = Timer()
    timer.attach_span("model", layers[0], layers[-1])
    for i, l in enumerate(layers):
        timer.attach(f"layer{i}", l)
    kv_frac = float("nan")
    last_is_attn = kinds[-1] in ("full", "sliding")
    # MoE layers (Gemma 4 26B A4B etc.) have router + experts alongside the usual MLP
    has_moe = last_is_attn and getattr(last, "experts", None) is not None
    if last_is_attn:
        timer.attach("last.qkv_proj", last.self_attn.qkv_proj)
        timer.attach("last.attn", last.self_attn.attn)
        timer.attach("last.o_proj", last.self_attn.o_proj)
        timer.attach("last.self_attn", last.self_attn)
        timer.attach("last.mlp", last.mlp)
        if has_moe:
            timer.attach("last.router", last.router)
            timer.attach("last.experts", last.experts)
        kv_frac = qkv_kv_fraction(last.self_attn)

    # Linear-attention and sliding-window layers are both "cheap layers" that grow linearly with the input length
    cheap_kind = "sliding" if "sliding" in kinds else "linear"
    backend = type(last.self_attn.attn.impl).__name__ if last_is_attn else "-"
    print(f"\nModel: {args.model} / vLLM {vllm.__version__} / torch {torch.__version__}")
    counts = ", ".join(f"{k}={kinds.count(k)}" for k in ("full", "sliding", "linear", "other") if kinds.count(k))
    print(f"Layers: {len(layers)} ({counts}) / last layer: {kinds[-1]}" + (" (with MoE)" if has_moe else "")
          + f" / attention backend: {backend}")
    print(f"Attention layer shapes: {attn_shapes(layers, kinds)}")
    print(f"runner={args.runner} / enforce_eager=True / prefix caching=off / max_num_batched_tokens={budget}"
          + (" (chunked prefill)" if args.max_num_batched_tokens else " (single forward)"))
    print(f"Fraction of K and V in the qkv_proj output: {kv_frac:.2f}")
    if kinds[-1] == "sliding":
        print("⚠ The last layer is sliding-window attention. The method still applies, but "
              "the share of the last layer gets smaller as the input gets longer.")
    elif not last_is_attn:
        print("⚠ The last layer is not an attention layer, so this method does not apply.")
    print()

    vocab = llm.llm_engine.model_config.get_vocab_size()
    src = text_prompt.build_source(args, llm)
    if src is None:
        print("Input: random token ids")
    print()
    sp = SamplingParams(max_tokens=1, temperature=0.0)

    header = (f"{'seq_len':>8} {'generate ms':>11} {'model ms':>9} {'full sum':>9} {cheap_kind + ' sum':>10} "
              f"{'last':>8} {'qkv_proj':>8} {'attn':>8} {'mlp':>8} "
              + (f"{'moe':>8} " if has_moe else "") +
              f"{'bound A':>8} {'bound B':>8} {'forwards':>8}")
    print(header)
    print("-" * len(header))
    results = []

    for n in seq_lens:
        if src is None:
            g = torch.Generator().manual_seed(n)
            ids, repeated = torch.randint(1000, vocab - 1000, (n,), generator=g).tolist(), False
        else:
            ids, repeated = src.take(n, args.prompt_offset)
        rows = []
        try:
            for t in range(args.warmup + args.trials):
                timer.reset()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                llm.generate({"prompt_token_ids": ids}, sp, use_tqdm=False)
                torch.cuda.synchronize()
                wall = (time.perf_counter() - t0) * 1000
                if t >= args.warmup:
                    rows.append((wall, timer.elapsed_ms(), timer.calls("model")))
        except torch.OutOfMemoryError:
            print(f"{n:>8}  skipped (OOM)")
            torch.cuda.empty_cache()
            continue

        def med(key):
            return statistics.median(r[1].get(key, 0.0) for r in rows)

        wall = statistics.median(r[0] for r in rows)
        model_ms = med("model")
        per_layer = [med(f"layer{i}") for i in range(len(layers))]
        full_sum = sum(t for t, k in zip(per_layer, kinds) if k == "full")
        lin_sum = sum(t for t, k in zip(per_layer, kinds) if k == "linear")
        sw_sum = sum(t for t, k in zip(per_layer, kinds) if k == "sliding")
        cheap_sum = sw_sum if cheap_kind == "sliding" else lin_sum
        last_ms = per_layer[-1]
        qkv_ms, attn_ms, mlp_ms = med("last.qkv_proj"), med("last.attn"), med("last.mlp")
        moe_ms = med("last.router") + med("last.experts") if has_moe else 0.0
        n_fwd = rows[0][2]

        if last_is_attn:
            # A: qkv_proj stays at all tokens (uses the fused matrix as is; the simpler variant)
            skip_a = max(last_ms - qkv_ms, 0.0)
            # B: also restricts the Q (and gate) part of qkv_proj to the last tokens
            skip_b = max(last_ms - qkv_ms * kv_frac, 0.0)
        else:
            skip_a = skip_b = 0.0
        # The upper bound is relative to the "model forward time" (excluding overhead such as sampling)
        share_a, share_b = skip_a / model_ms, skip_b / model_ms
        up_a, up_b = 1 / (1 - share_a), 1 / (1 - share_b)

        print(f"{n:>8} {wall:>11.1f} {model_ms:>9.1f} {full_sum:>9.1f} {cheap_sum:>10.1f} "
              f"{last_ms:>8.2f} {qkv_ms:>8.2f} {attn_ms:>8.2f} {mlp_ms:>8.2f} "
              + (f"{moe_ms:>8.2f} " if has_moe else "") +
              f"{up_a:>7.3f}x {up_b:>7.3f}x {n_fwd:>8}" + ("  (built by repeating the text)" if repeated else ""))
        if args.per_layer:
            print("    " + " ".join(f"{k[0]}{i}:{t:.1f}" for i, (t, k) in enumerate(zip(per_layer, kinds))))

        results.append(dict(
            seq_len=n, generate_ms=wall, model_ms=model_ms, full_layers_ms=full_sum, linear_layers_ms=lin_sum,
            sliding_layers_ms=sw_sum, last_moe_ms=moe_ms,
            last_layer_ms=last_ms, last_qkv_proj_ms=qkv_ms, last_attn_ms=attn_ms, last_o_proj_ms=med("last.o_proj"),
            last_mlp_ms=mlp_ms, skippable_a_ms=skip_a, skippable_b_ms=skip_b,
            share_a=share_a, share_b=share_b, upper_bound_a=up_a, upper_bound_b=up_b,
            # Also store bound A under this key name, so that --profile-json of bench_vllm.py --compare can read it
            upper_bound_speedup=up_a,
            num_forwards=n_fwd, per_layer_ms=per_layer,
            prompt_sha=text_prompt.fingerprint(ids), prompt_repeated=repeated,
        ))

    print()
    print("Columns:")
    print("  generate ms = time of the whole llm.generate() (including scheduling and sampling)")
    print("  model ms    = time of the decoder-layer stack (start of the first layer to end of the last). Upper bounds are relative to this")
    print(f"  full sum / {cheap_kind} sum = total time of the layers of that kind"
          + (" (moe = router + experts of the last layer)" if has_moe else ""))
    print("  bound A = qkv_proj stays at all tokens; attention, o_proj and MLP (incl. MoE) only for the last tokens")
    print("  bound B = additionally, the Q (and gate) part of qkv_proj only for the last tokens")
    print("  forwards = number of forwards in one generate (2 or more with chunked prefill)")
    print("  Note: RoPE, q/k norm and the KV-cache write remain, so the upper bound is slightly optimistic")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(model=args.model, vllm=vllm.__version__, backend=backend, runner=args.runner,
                           max_num_batched_tokens=budget, layer_kinds=kinds,
                           prompt_source=src.info() if src else dict(kind="random"), results=results),
                      f, ensure_ascii=False, indent=2)
        print(f"\nSaved JSON: {args.json}")


if __name__ == "__main__":
    main()
