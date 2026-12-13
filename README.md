# Last-layer prefill skip for vLLM (experimental)

During prefill, the output of the final decoder layer is only needed at the **last token of each request**
(to compute next-token logits). The other tokens only need the final layer's **K/V** for the KV cache.

This patch makes the final layer:

- compute `input_layernorm`, `qkv_proj`, q/k norms, RoPE and the **KV-cache write for all tokens**, and
- compute **attention, output gate, `o_proj`, post-attention norm and MLP/MoE only for the last token** of each request.

No weight changes, no distillation. The result is mathematically identical to the baseline
(bf16 rounding can differ slightly because fewer rows go through the matmuls).

This is a **measurement-oriented proof of concept**, not production code. It monkey-patches vLLM 0.33.0
and only works with the V1 model runner and the offline `LLM` API. There are two versions:

| File | Runs with | Results |
|---|---|---|
| `vllm_last_layer_skip_compile.py` | torch.compile + CUDA graphs (vLLM's default) and eager mode | `results/a100_compile/` |
| `vllm_last_layer_skip.py` | eager mode only (`enforce_eager=True`) | `results/a100/` |

The compile version is the one closer to how vLLM is normally run. The eager-only version is the first
implementation; it is kept because the earlier results were measured with it.

## Why hybrid models

- If every layer is full attention, the saving is at most about 1/num_layers of the decoder time
  (e.g. ~3.6% for a 28-layer model).
- In **hybrid models whose last layer is full (global) attention**, such as Qwen3.5 (Gated DeltaNet + full attention)
  and Gemma 4 (sliding-window + global attention), the full-attention layers grow as O(N²) while the others grow as O(N).
  At long context the few full-attention layers dominate, so skipping most of the last one saves more as the prompt grows.
- For the same reason, **attention dominates the last layer at long context**:

| Share of the last layer's time (A100, chunked 8192, eager) | 1K | 4K | 16K | 32K | 64K |
|---|---|---|---|---|---|
| Gemma 4 26B A4B: attention | 18% | 55% | 84% | 91% | 96% |
| Gemma 4 26B A4B: MoE (router + experts) | 52% | 23% | 8% | 4% | 2% |
| Qwen3.5-2B: attention | 20% | 19% | 44% | 60% | 75% |
| Qwen3.5-2B: MLP | 26% | 40% | 27% | 19% | 12% |

  At 64K, skipping only the FFN/MoE of the last layer would save at most ~51 ms (Gemma 4 26B A4B) and ~20 ms (Qwen3.5-2B),
  a rough estimate from this profile. Skipping attention as well saved 1906 ms and 144 ms (measured in eager mode).

## Results (compile version)

A100-SXM4-80GB (Google Colab), vLLM 0.33.0, torch 2.14.0, CUDA 13.0, bf16, V1 model runner,
torch.compile + CUDA graphs (`cudagraph_mode=FULL_AND_PIECEWISE`, the default), compile cache disabled
(`VLLM_DISABLE_COMPILE_CACHE=1`) in both modes, chunked prefill `max_num_batched_tokens=8192`, prefix caching off,
single request, text input (*War and Peace*). The baseline is unpatched vLLM with the same settings.
Prefill time = the whole `llm.generate()` with `max_tokens=1`; decode = per token over 64 generated tokens
(prefill time subtracted). Median of 5 trials per process, mean of 2 processes per mode, run in ABBA order.

"Upper bound" is measured separately by `profile_vllm.py` (no patch, eager): the time of the last layer minus its
`qkv_proj`, as a share of the decoder-layer stack time.

| Model | Attention backend | seq_len | Upper bound | Prefill speedup | Saved |
|---|---|---|---|---|---|
| Qwen3.5-2B | FlashAttention | 16K | 1.052x | 1.039x | 11.5 ms |
| | | 32K | 1.067x | 1.057x | 38.2 ms |
| | | 64K | 1.090x | **1.084x** | 138.0 ms (1772 → 1634 ms) |
| Gemma 4 26B A4B (MoE) | TRITON_ATTN (see caveat) | 16K | 1.108x | 1.102x | 123.9 ms |
| | | 32K | 1.147x | 1.141x | 474.6 ms |
| | | 64K | 1.183x | **1.180x** | 1888.9 ms (12386 → 10497 ms) |

Decode (ms/token):

| | 1K | 4K | 16K | 32K | 64K |
|---|---|---|---|---|---|
| Qwen3.5-2B baseline | 3.74 | 3.76 | 3.88 | 4.07 | 4.36 |
| Qwen3.5-2B patched (difference) | +0.07 | +0.08 | +0.09 | +0.08 | +0.04 (within noise) |
| Gemma 4 26B A4B baseline | 7.47 | 7.85 | 8.93 | 10.47 | 12.01 |
| Gemma 4 26B A4B patched (difference) | +0.08 | +0.09 | +0.11 | +0.13 | +0.16 |

- Decode is 1–2.4% slower with the patch (see "Remaining overhead" below for why).
- Break-even (prefill saving / decode overhead): Gemma 4 26B A4B ~1,100 output tokens at 16K, ~3,800 at 32K and
  ~12,000 at 64K; Qwen3.5-2B ~120 at 16K and ~470 at 32K.
- Short prompts: no meaningful gain. Qwen3.5-2B 0.978x at 1K (within noise), 1.014x at 4K;
  Gemma 4 26B A4B 1.009x at 1K, 1.042x at 4K.
- Chunked prefill does not reduce the gain: the non-last chunks also go through the patched path
  (224 patched forward calls = number of chunks).

KV cache memory available after startup (`Available KV cache memory` in the logs):

| Setting | Baseline | Patched |
|---|---|---|
| Qwen3.5-2B, chunked 8192 | 63.17 GiB | 63.17 GiB |
| Gemma 4 26B A4B, chunked 8192 | 24.19 GiB | 23.90 GiB (−1.2%) |
| Gemma 4 26B A4B, no chunking (up to 67,600 tokens per step), `gpu_memory_utilization=0.95` | 17.91 GiB | 15.46 GiB (−14%) |

With very large per-step token budgets, the patched last layer (which runs outside the compiled graph) and
Gemma 4's fast-prefill buffers need more activation memory during vLLM's memory profiling run.

### Caveat: Gemma 4 on A100 runs on Triton

On A100, vLLM forces `TRITON_ATTN` for all Gemma 4 layers (`FA4 not available, forcing TRITON_ATTN backend.`;
the global layers have head_dim 512). Global attention is relatively slow there, which makes the gain larger.
On Hopper/Blackwell, where vLLM uses FlashAttention 4 for Gemma 4, **the gain is likely smaller. I could not measure this
(no H100 access).** Qwen3.5-2B runs on FlashAttention on A100 and is the closer-to-production data point.

### With prefix caching (chat follow-up turns)

Gemma 4 26B A4B, history in the prefix cache, prefill of the appended tokens only, no chunking,
2 processes per mode (ABBA). Compile version; the eager-only version's results in parentheses:

| history \ appended | 128 | 512 | 2048 |
|---|---|---|---|
| 4K | 0.952x (eager 0.994x) | 1.027x (1.010x) | 1.057x (1.072x) |
| 16K | 0.975x, within noise (1.046x) | 1.071x (1.079x) | 1.113x (1.120x) |
| 64K | 1.078x (1.067x) | 1.120x (1.118x) | **1.177x** (1.183x), 836 → 710 ms |

With a short history and a short appended part, the patch is slightly slower (4K + 128: +3.1 ms), because the
cost of running the last layer outside the compiled graph is larger than the saving.

## Output equivalence

`bench_vllm.py --task check`: 4 concurrent requests, chunked prefill with a 2048-token budget
(so prefill and decode are mixed in the same step), greedy, 32 tokens, top-5 logprobs, text input.

### Compile version

In compile mode, the baseline itself differs from eager mode by rounding (Inductor fuses and reorders operations),
so greedy outputs diverge at near-ties even without the patch. The table shows that difference as a yardstick
(`logs/a100_compile/check_compile_summary.log`; number of identical outputs):

| Setting | eager base vs eager patched | compile base vs compile patched | eager base vs compile base (yardstick) | eager base vs compile patched |
|---|---|---|---|---|
| Qwen3.5-2B, default lengths (300, 1500, 3000, 6000) | 4/4 | 3/4 | 2/4 | 3/4 |
| Qwen3.5-2B, reordered (6000, 3000, 1500, 300) | 4/4 | 3/4 | 3/4 | 2/4 |
| Qwen3.5-2B, odd lengths (777, 4500, 123, 2049) | 4/4 | 4/4 | 0/4 | 0/4 |
| Gemma 4 26B A4B, default lengths | 4/4 | 3/4 | 1/4 | 1/4 |
| Gemma 4 26B A4B, reordered | 4/4 | 4/4 | 2/4 | 2/4 |
| Gemma 4 26B A4B, odd lengths | 3/4 | 3/4 | 0/4 | 0/4 |
| Gemma 4 26B A4B, prefix cache, default (1st + 2nd request) | 8/8 | 5/8 | 3/8 | 4/8 |
| Gemma 4 26B A4B, prefix cache, odd (1st + 2nd request) | 7/8 | 4/8 | 1/8 | 1/8 |

- The patched compile run agrees with the compile baseline far more often (Qwen3.5 10/12, Gemma 4 10/12,
  prefix cache 9/16) than the compile baseline agrees with eager (5/12, 3/12, 4/16), and it is as close to eager
  as the compile baseline is.
- Every divergence between compile base and compile patched is a near-tie: at the divergence step, the baseline's
  top-2 gap is one bf16 step of the logits (0.125 for Gemma 4) or an exact tie, and in the patched run the two
  candidates are exactly tied or one step apart. Max top-1 logprob difference before divergence: ≤0.12.
- The compile version run in eager mode matches the eager baseline 4/4 for both models (default lengths).

Note: the "at or below the logprob error level" message of `bench_vllm.py --compare` is a rough heuristic;
the numbers above were checked directly.

### Eager-only version

| Setting | Qwen3.5-2B | Gemma 4 26B A4B |
|---|---|---|
| Default lengths (300, 1500, 3000, 6000) | 4/4 identical | 4/4 identical |
| Reordered (6000, 3000, 1500, 300) | 4/4 identical | 4/4 identical |
| Odd lengths (777, 4500, 123, 2049; 2049 leaves a 1-token last chunk) | 4/4 identical | 3/4 identical (near-tie, below) |
| Prefix cache: 2nd request = 1st + 256 tokens, prefix read from cache (default and odd lengths) | — | 8/8 identical |

Tolerance: a divergence is treated as a rounding-level near-tie only if the baseline's top-2 logprob gap at the
divergence step is **below one bf16 step of the logits** (~0.125 in logprob for Gemma 4, ~0.0625 for Qwen).
The one divergence (Gemma 4 26B A4B, 777-token prompt, step 3): the baseline gap is 0.0625 (−1.4551 vs −1.5176),
and in the patched run the two candidates are exactly tied (−1.4730 both). It reproduces bit-for-bit across runs,
so it comes from deterministic rounding, not noise.
Max top-1 logprob difference before divergence: ≤0.10 for Gemma 4, ≤0.07 for Qwen3.5, i.e. about one bf16 step.

## Earlier results: eager-only version

Same setup as above, but `enforce_eager=True` for both modes, and the eager-only patch (`results/a100/`):

| Model | seq_len | Upper bound | Prefill speedup | Saved |
|---|---|---|---|---|
| Qwen3.5-2B | 16K | 1.052x | 1.047x | 18.0 ms |
| | 32K | 1.067x | 1.054x | 43.4 ms |
| | 64K | 1.090x | 1.077x | 143.9 ms (2015 → 1871 ms) |
| Gemma 4 26B A4B | 16K | 1.108x | 1.104x | 132.6 ms |
| | 32K | 1.147x | 1.139x | 479.7 ms |
| | 64K | 1.183x | 1.179x | 1905.9 ms (12554 → 10648 ms) |

Decode in eager mode is ~38 ms/token (Qwen3.5-2B) and ~73 ms/token (Gemma 4 26B A4B), about 6–10x slower than
with CUDA graphs (Gemma 4 26B A4B: 7.5–12 ms/token). The patch itself changed eager decode by less than ±1%,
but because the eager-only version requires eager mode, it only pays off for long inputs with very short outputs
(at 64K, the prefill saving is used up after about 28 output tokens compared with a normal compiled vLLM).

## How it works

1. Enable `kv_sharing_fast_prefill=True`. The V1 runner then passes each step's logits indices
   (= the last token of each request) to eligible layers through the attention metadata.
2. Wrap `GPUModelRunner.maybe_add_kv_sharing_layers_to_kv_cache_groups` to add the **last attention layer**
   to `kv_sharing_fast_prefill_eligible_layers`, so it receives query-truncated metadata.
3. Replace the decoder layer `forward`. When its metadata is truncated (a step that contains prefill), it computes the KV
   write for all tokens and everything after attention for the selected rows only, then scatters those rows back into a
   full-size tensor (other rows are zero and never used). Otherwise (pure-decode steps) it runs the original computation.
   - Qwen3 / Qwen3.5: the attention path is re-implemented in the patch.
   - Gemma 4: the original `Gemma4Attention.forward` is called as is; only the inner `Attention` layer's forward is
     temporarily swapped ("write K/V for all tokens, attend for selected rows"). The post-attention part follows
     `Gemma4DecoderLayer.forward`, with the router and experts also computed only for the selected rows.

### Compile version

- The last decoder layer runs inside a custom op, `lls::last_layer_forward`, which is appended to
  `compilation_config.splitting_ops` when the layer is constructed (the same approach as vLLM's
  `bailing_moe_v3.py`). The op always runs eagerly, outside the compiled graph, so the per-step branch and the
  number of selected rows are not frozen by torch.compile. All other layers stay compiled.
- The target layer is decided at construction time, because torch.compile traces the model during the memory
  profiling run, before the KV cache (and the runner's choice of layers) is set up.
- The op writes into output buffers allocated just before it, like `unified_attention_with_output`: piecewise
  CUDA graphs read their inputs from fixed addresses.
- Pure-decode steps replay vLLM's full CUDA graph, which contains the original last-layer computation
  (captured with untruncated metadata). Steps that contain prefill run piecewise or without graphs, and the op takes
  the truncated path. `cudagraph_mode=FULL` (full graphs also for prefill steps) is refused.
- Inside the op, RMSNorm and activations use vLLM's CUDA kernels, as in eager mode, instead of the PyTorch-native
  versions chosen for torch.compile. They are switched only while the op runs, because some modules are shared with
  the compiled layers (the activation registry returns one instance per activation). RoPE stays native: `get_rope()`
  shares one module across layers, and its `forward_cuda` converts the shared cos/sin cache to bf16 in place.
- In pure-decode steps, the last layer reuses the attention metadata of another full-attention layer in the same
  KV cache group instead of rebuilding its own (it would be identical). This is done only when the metadata builder
  keeps no per-builder GPU buffers, so the captured full CUDA graph stays valid.
- `install()` sets `VLLM_DISABLE_COMPILE_CACHE=1` unless it is already set: `kv_sharing_fast_prefill` is excluded from
  vLLM's compile-cache hash, so a cached graph compiled without the patch could otherwise be loaded.
  `LLS_CUDA_KERNELS=0` and `LLS_REUSE_DECODE_METADATA=0` turn off the last two features for comparison.

**Remaining overhead.** The 1–2% decode overhead comes from the last layer not being compiled by Inductor: its
kernels (native RoPE, Qwen3.5's `GemmaRMSNorm` with a float32 weight, which the vLLM kernel does not take, residual
adds, the copy into the output buffers) are captured unfused in the decode CUDA graph. In an intermediate measurement
during development (not included in `results/`), switching Gemma 4's RMSNorm and GELU to CUDA kernels reduced its
decode overhead from about +0.22–0.33 ms to the +0.08–0.16 ms shown above. Reusing the decode metadata removed
~0.08 ms of CPU work per step, but did not change the measured decode time (vLLM's asynchronous scheduling hides it
here). An implementation inside vLLM could compile the last layer and avoid this overhead.

Check that it is active: patched runs print `[last_layer_skip] target attention layer: ...layers.<last>.self_attn.attn`,
`[last_layer_skip] last layer: ... / compile: yes / ...`, and a non-zero count of `patched forward calls`.

## Usage

The patch works with the offline `LLM` API in the same process. Set the environment variables
**before importing vLLM**, call `install()` before creating the `LLM`, and enable `kv_sharing_fast_prefill`:

```python
import os
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"   # the engine must run in this process
os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"         # the patch only works with the V1 model runner

import vllm_last_layer_skip_compile as P
P.install()

from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3.5-2B",          # or "google/gemma-4-26B-A4B" (80GB GPU)
    kv_sharing_fast_prefill=True,     # delivers the last-token positions to the last layer
    language_model_only=True,         # Qwen3.5 and Gemma 4 are distributed as VLMs
)
P.check_installed(llm)                # raises if the model, backend or settings are not supported

out = llm.generate(["Summarize the following text: ..."], SamplingParams(max_tokens=16, temperature=0.0))
print(out[0].outputs[0].text)
print(P.STATS)                        # fast_calls > 0 means the patched path was used
```

`llm.chat(...)` works the same way. Prefix caching (on by default) was checked with Gemma 4 26B A4B;
with Qwen3.5 (`mamba_cache_mode="align"`) it is untested.
Not supported: `vllm serve` / the OpenAI-compatible server (the engine runs in a separate process there; untested),
`prompt_logprobs`, speculative decoding, pooling models.

To see whether it helps for your own prompts and output lengths, use the script in the next subsection: it runs
the baseline and the patched version and reports both the outputs and the time.

### Comparing with the unpatched baseline (outputs and time)

The patch changes vLLM's classes for the whole process, so run the baseline and the patched version in
separate processes and compare the saved outputs and times:

```python
# compare_outputs.py: run the baseline and the patched version on your prompts, then compare outputs and time
#   python compare_outputs.py base; python compare_outputs.py patched; python compare_outputs.py compare
import json, os, statistics, sys, time

mode = sys.argv[1]
if mode == "compare":
    a, b = (json.load(open(f"out_{m}.json")) for m in ("base", "patched"))
    print(f"time: base {a['seconds']:.3f} s, patched {b['seconds']:.3f} s, "
          f"speedup {a['seconds'] / b['seconds']:.3f}x")
    for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])):
        first = next((j for j, (s, t) in enumerate(zip(x, y)) if s != t), None)
        print(f"prompt {i}: " + ("identical" if first is None else f"differs from output token {first}"))
    sys.exit()

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"     # same runner for both, for a fair comparison
if mode == "patched":
    import vllm_last_layer_skip_compile as P
    P.install()
from vllm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen3.5-2B", language_model_only=True,
          kv_sharing_fast_prefill=(mode == "patched"),
          enable_prefix_caching=False)            # otherwise repeated runs read the prompt from the cache
prompts = ["Summarize the following text: ..."]   # your own prompts
sp = SamplingParams(max_tokens=64, temperature=0.0)   # your own output length
llm.generate(prompts, sp, use_tqdm=False)         # warm-up: the first call includes kernel compilation
times = []
for _ in range(3):
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    times.append(time.perf_counter() - t0)
sec = statistics.median(times)
print(f"{mode}: {sec:.3f} s (median of 3) for prefill + up to {sp.max_tokens} output tokens")
json.dump({"seconds": sec, "tokens": [list(o.outputs[0].token_ids) for o in outs]},
          open(f"out_{mode}.json", "w"))
```

This gives a rough end-to-end time (prefill + decode) for your prompts; the gain shows up with long prompts
(16K tokens or more) and short outputs. Timings vary by a few percent between processes; the numbers in this
README were measured with `bench_vllm.py --task speed`, in ABBA order with 2 processes per mode.
With greedy decoding, outputs can still diverge partway at near-tied tokens because bf16 rounding differs
(see "Output equivalence"); `bench_vllm.py --task check` also records top-5 logprobs to check this.

### When it helps in practice

- **Long inputs.** The gain grows with the prompt length and is clear from 16K tokens; below 4K there is no
  meaningful gain, and very short prefills can be slightly slower.
- **Not too many output tokens per long input.** With the compile version, decode is 1–2.4% slower, so the
  prefill saving is used up after about 1,100 output tokens at 16K and ~12,000 at 64K (Gemma 4 26B A4B on A100).
- **Hybrid models whose last layer is full attention.** The gain on A100 is larger for Gemma 4 partly because
  vLLM runs it on Triton there (see the caveat).

## Limitations

- vLLM 0.33.0 only. **V1 model runner** (`VLLM_USE_V2_MODEL_RUNNER=0`; the default V2 runner does not pass logits indices
  for hybrid models). The comparison is against vLLM with the V1 runner, not against the default V2 runner.
- Offline `LLM` API in the same process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`). The server (`vllm serve`) is untested.
- Compile version: `cudagraph_mode` `FULL_AND_PIECEWISE` (default), `PIECEWISE`, `FULL_DECODE_ONLY` or `NONE`;
  `FULL` is refused. If you set `splitting_ops` yourself, add `lls::last_layer_forward`.
  Eager-only version: `enforce_eager=True` only.
- With very large per-step token budgets, less memory is left for the KV cache (see the table above).
- Attention backends that keep the KV-cache update separate from attention
  (refuses to start if `forward_includes_kv_cache_update`); no query quantization.
- Not compatible with anything that needs all positions of the last layer: `prompt_logprobs`, hidden-state outputs,
  EAGLE/MTP speculative decoding, pooling/embedding models.
- Models supported in code: Qwen3, Qwen3.5 (Qwen3-Next), Gemma 4 12B / 26B A4B / 31B.
  Results in this repository cover Qwen3.5-2B and Gemma 4 26B A4B. Qwen3-1.7B and Gemma 4 12B were also tried in earlier
  experiments (eager-only version) but are not included in `results/`; 31B is untested.
  Gemma 4 E2B/E4B are excluded: their KV-shared layers are already handled by vLLM's `kv_sharing_fast_prefill`.
- It reuses the `kv_sharing_fast_prefill` flag, so vLLM prints a warning at startup (expected).
- Tested on A100 only. Speed was measured with a single request; throughput under concurrent load was not measured.

## Files

| Path | Contents |
|---|---|
| `vllm_last_layer_skip_compile.py` | The compile-capable patch. Call `install()` before creating `LLM`, then `check_installed(llm)` |
| `vllm_last_layer_skip.py` | The eager-only patch (same usage, requires `enforce_eager=True`) |
| `profile_vllm.py` | Per-layer timing and the upper bound (no patch needed) |
| `bench_vllm.py` | `--task check` (output equivalence), `--task speed`, `--task append` (prefix cache); `--compare`; `--patch-module` selects the patch (default: the eager-only one) |
| `text_prompt.py` | Builds token prompts from a text file (Gutenberg/Aozora cleanup, BOS for Gemma) |
| `aggregate_decode.py` | Aggregates multiple processes and compares the difference against process-to-process variation |
| `results/a100_compile/`, `logs/a100_compile/` | Compile version: raw JSON results and console output |
| `results/a100/`, `logs/a100/` | Eager-only version: raw JSON results and console output |

Each log starts with its command line; `env.log` has `nvidia-smi` and package versions.
Result names: `v35` = Qwen3.5-2B, `g26` = Gemma 4 26B A4B, `c8k` = chunked prefill 8192,
`_1` / `_2` = process number (ABBA order), `*_compare.log` / `*_aggregate.log` = comparisons.
In `a100_compile/`, `*_check_eager_compilemod_*` is the compile version run in eager mode.
The compile-version logs were produced in a separate working folder: in their command lines, `results/a100/` means
`results/a100_compile/` here, and `../release1/results/a100/` means `results/a100/` here.

## Reproduce

```bash
pip install "vllm==0.33.0"
wget -O war_and_peace.txt https://www.gutenberg.org/cache/epub/2600/pg2600.txt

M=google/gemma-4-26B-A4B
COMMON="--prompt-file war_and_peace.txt --gpu-memory-utilization 0.92"
P="--eager no --patch-module vllm_last_layer_skip_compile"
export VLLM_DISABLE_COMPILE_CACHE=1     # same compile conditions for base and patched

# upper bound (no patch)
python profile_vllm.py --model $M --seq-lens 1024,4096,16384,32768,65536 --max-num-batched-tokens 8192 $COMMON --json profile.json

# output equivalence, compile (separate processes)
python bench_vllm.py --model $M --mode base    $P --task check --prompt-offset 2000 $COMMON --json check_base.json
python bench_vllm.py --model $M --mode patched $P --task check --prompt-offset 2000 $COMMON --json check_patched.json
python bench_vllm.py --compare check_base.json check_patched.json

# speed, compile (ABBA order, separate processes)
for run in "base 1" "patched 1" "patched 2" "base 2"; do set -- $run
  python bench_vllm.py --model $M --mode $1 $P --task speed --seq-lens 1024,4096,16384,32768,65536 \
      --max-num-batched-tokens 8192 $COMMON --json speed_$1_$2.json
done
python aggregate_decode.py --base "speed_base_*.json" --patched "speed_patched_*.json"
```

For the eager-only version, drop `$P` (the default is `--eager yes` and the eager-only patch).
The scripts set `VLLM_ENABLE_V1_MULTIPROCESSING=0` (the patch must run in the same process as the engine)
and select the V1 runner by default. Gemma 4 26B A4B needs an 80GB GPU. For Qwen3.5-2B, drop `--gpu-memory-utilization`.
The exact command of every result is at the top of its log.

## Related

- vLLM issue #68265 / PR #68283: skip only the **FFN** of the last layer (dense, all-full-attention models)
- vLLM PR #59894 (DeepSeek V4.1, decoder replay): the same idea of writing K/V for all rows, then running attention/MoE only on the needed rows
- vLLM PR #60445: Gemma 4 KV-sharing fast prefill (the mechanism this patch reuses)

## Notes

This was done as a personal experiment. The code, analysis and documentation were written with AI assistance (Claude);
all measurements were run by me on Google Colab.

## License

Apache-2.0. Parts of `vllm_last_layer_skip.py` and `vllm_last_layer_skip_compile.py` follow the structure of vLLM's code
(e.g. `Gemma4DecoderLayer.forward`, `Attention.forward`), which is licensed under Apache-2.0.
