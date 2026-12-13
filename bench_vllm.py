#!/usr/bin/env python3
"""
Checks output equivalence and speed of the "last-layer skip" patch on vLLM.
Always run the baseline (base) and the patched version (patched) in separate processes,
then compare the resulting JSON files with --compare.

  --task check  : generates greedily from several prompts of different lengths with chunked prefill and batching,
                  and saves the generated tokens and top logprobs (checks that the patch works with batching and chunking)
  --task speed  : one request at a time, measures the prefill time (max_tokens=1) and the decode time per token
  --task append : with a long history in the prefix cache, measures the prefill of appended tokens (chat follow-up turns)

Usage:
  python bench_vllm.py --model Qwen/Qwen3.5-2B --mode base    --task check --json v35_check_base.json
  python bench_vllm.py --model Qwen/Qwen3.5-2B --mode patched --task check --json v35_check_patched.json
  python bench_vllm.py --compare v35_check_base.json v35_check_patched.json

  python bench_vllm.py --model Qwen/Qwen3.5-2B --mode base    --task speed --json v35_speed_base.json
  python bench_vllm.py --model Qwen/Qwen3.5-2B --mode patched --task speed --json v35_speed_patched.json
  python bench_vllm.py --compare v35_speed_base.json v35_speed_patched.json --profile-json vllm_qwen35.json

Text input (--prompt-file; text_prompt.py must be in the same folder):
  python bench_vllm.py --model Qwen/Qwen3.5-2B --mode base --task check --prompt-file war_and_peace.txt \
      --prompt-offset 2000 --json t35_check_base.json
  check cuts each prompt from a different place in the text, one after another (the first 300 tokens, the next 1500, ...).
  speed cuts every seq_len from the start of the text (--prompt-offset).

Gemma 4 (12B, 26B A4B, 31B):
  python bench_vllm.py --model google/gemma-4-12B --mode base    --task check --prompt-file war_and_peace.txt --prompt-offset 2000 --json g12_check_base.json
  python bench_vllm.py --model google/gemma-4-12B --mode patched --task check --prompt-file war_and_peace.txt --prompt-offset 2000 --json g12_check_patched.json
  - A leading BOS token is added automatically (--prompt-bos). Without it, Gemma's output tends to break down
  - Long history + a few appended tokens (chat follow-up turns, with prefix caching):
      python bench_vllm.py --model google/gemma-4-12B --mode base --task append --prompt-file war_and_peace.txt \
          --seq-lens 4096,16384,65536 --append-tokens 128,512,2048 --json g12_append_base_1.json
  - eager vs. torch.compile / CUDA Graph (baseline only; the patched version is eager only):
      python bench_vllm.py --model google/gemma-4-26B-A4B --mode base --eager no --task speed \
          --prompt-file war_and_peace.txt --max-num-batched-tokens 8192 --json g26c8k_speed_base_eagerno_1.json
  - patched / flagonly enable kv_sharing_fast_prefill, so the Gemma 4 model runs through its KV-sharing path
    (fast_prefill_forward). 12B has no KV-shared layers, so all layers are computed in the first half of that path
"""

import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # so that the patch takes effect in the same process

import argparse
import importlib
import json
import statistics
import sys
import time

import text_prompt

# Top-2 logprob gap regarded as a "near-tie" (about 2 bf16 steps for Qwen, where one step is ~0.0625;
# for Gemma one step is ~0.125)
NEAR_TIE = 0.125


# ---------------------------------------------------------------------------
# Record the time of each runner method (--profile-runner, for finding the cause of differences)
# ---------------------------------------------------------------------------

RUNNER_METHODS = ["execute_model", "_update_states", "_prepare_inputs", "_build_attention_metadata",
                  "_prepare_kv_sharing_fast_prefill", "_preprocess", "_model_forward",
                  "sample_tokens", "_sample", "_bookkeeping_sync"]
RUNNER_PROF = {"enabled": False, "times": {}, "steps": 0}


def patch_module(args):
    return importlib.import_module(args.patch_module)


def install_runner_profiler():
    """Measure the main methods of the V1 runner in CPU time (does not wait for the GPU = Python and kernel-launch time)."""
    from vllm.v1.worker import gpu_model_runner as gmr

    cls = gmr.GPUModelRunner
    for name in RUNNER_METHODS:
        orig = getattr(cls, name, None)
        if orig is None:
            continue

        def make(orig, name):
            def wrapped(self, *a, **kw):
                if not RUNNER_PROF["enabled"]:
                    return orig(self, *a, **kw)
                t0 = time.perf_counter()
                try:
                    return orig(self, *a, **kw)
                finally:
                    RUNNER_PROF["times"][name] = RUNNER_PROF["times"].get(name, 0.0) + time.perf_counter() - t0
                    if name == "execute_model":
                        RUNNER_PROF["steps"] += 1
            return wrapped

        setattr(cls, name, make(orig, name))


def make_llm(args, max_len, budget, max_num_seqs, prefix_caching=False):
    from vllm import LLM

    kwargs = dict(
        model=args.model,
        dtype=args.dtype,
        # With --eager no, use torch.compile and CUDA Graph (base and flagonly only; for comparison)
        enforce_eager=(getattr(args, "eager", "yes") == "yes"),
        enable_prefix_caching=prefix_caching,
        max_model_len=max_len,
        max_num_batched_tokens=budget,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=0,
    )
    # Qwen3.5 and Gemma 4 are distributed as VLMs, so load them as text-only
    lmo = getattr(args, "language_model_only", "auto")
    if lmo == "yes" or (lmo == "auto" and any(
            k in args.model.lower() for k in ("qwen3.5", "qwen3_5", "gemma-4", "gemma4"))):
        kwargs["language_model_only"] = True
    if getattr(args, "profile_runner", False):
        install_runner_profiler()
    if args.mode == "patched":
        P = patch_module(args)
        P.install()
        kwargs["kv_sharing_fast_prefill"] = True
    elif args.mode == "flagonly":
        # For finding the cause: only enables the preparation of the last-token positions; the last layer is computed normally
        kwargs["kv_sharing_fast_prefill"] = True
    llm = LLM(**kwargs)
    if args.mode == "patched":
        P.check_installed(llm)
        P.STATS.update(fast_calls=0, orig_calls=0)  # do not count the dummy runs at startup
    return llm


def random_ids(n, vocab, seed):
    import torch

    g = torch.Generator().manual_seed(seed)
    return torch.randint(1000, vocab - 1000, (n,), generator=g).tolist()


def task_check(args):
    from vllm import SamplingParams

    lens = [int(s) for s in args.check_lens.split(",")]
    extra_len = args.check_append if args.check_cache else 0
    llm = make_llm(args, max_len=max(lens) + extra_len + args.gen_tokens + 16, budget=args.check_budget,
                   max_num_seqs=len(lens), prefix_caching=args.check_cache)
    src = text_prompt.build_source(args, llm)
    ids_list, repeated = [], []
    if src is None:
        vocab = llm.llm_engine.model_config.get_vocab_size()
        bos = text_prompt.detect_bos(llm.get_tokenizer(), args.prompt_bos)
        ids_list = [text_prompt.with_bos(random_ids(n, vocab, 1000 + i), bos, n) for i, n in enumerate(lens)]
        repeated = [False] * len(lens)
    else:
        # Cut each prompt from a different place in the text, one after another (so that the prompts differ)
        off = args.prompt_offset
        for n in lens:
            ids, rep = src.take(n, off)
            ids_list.append(ids)
            repeated.append(rep)
            off += n
        if any(repeated):
            print(f"  ⚠ The text is too short, so some prompts contain repeated text (total {sum(lens):,} tokens > "
                  f"text {src.total:,} tokens)")
    sp = SamplingParams(max_tokens=args.gen_tokens, min_tokens=args.gen_tokens, temperature=0.0, logprobs=5)

    def run(labels, id_lists, reps):
        outs = llm.generate([{"prompt_token_ids": ids} for ids in id_lists], sp, use_tqdm=False)
        res = []
        for label, ids, rep, o in zip(labels, id_lists, reps, outs):
            c = o.outputs[0]
            top = [{str(t): float(lp.logprob) for t, lp in step.items()} for step in (c.logprobs or [])]
            r = dict(prompt_len=label, prompt_sha=text_prompt.fingerprint(ids), prompt_repeated=rep,
                     tokens=list(c.token_ids), top_logprobs=top,
                     cached_tokens=getattr(o, "num_cached_tokens", None))
            cached = "" if r["cached_tokens"] is None or not args.check_cache else f" (cached {r['cached_tokens']})"
            if src is None:
                print(f"  prompt {label:>10}{cached}: first 10 tokens {list(c.token_ids)[:10]}")
            else:
                r["prompt_tail"] = src.preview(ids, head=False)
                r["text"] = c.text
                print(f"  prompt {label:>10}{' (repeated)' if rep else ''}{cached}:")
                print(f"      prompt tail: …{r['prompt_tail']}")
                print(f"      generated  : {c.text[:60].replace(chr(10), '⏎')}")
            res.append(r)
        return res

    if args.check_cache and hasattr(llm, "reset_prefix_cache"):
        llm.reset_prefix_cache()
    results = run(lens, ids_list, repeated)

    if args.check_cache:
        # 2nd run: the same prompts with other text appended. The original prompt part is read from the
        # prefix cache and only the appended part is prefilled (the same situation as a chat follow-up turn)
        print(f"  --- 2nd run (1st prompts + {args.check_append} tokens; the original part comes from the prefix cache) ---")
        vocab = llm.llm_engine.model_config.get_vocab_size()
        far = args.prompt_offset + sum(lens) + 1000
        ids2 = []
        for i, ids in enumerate(ids_list):
            if src is None:
                add = random_ids(args.check_append, vocab, 2000 + i)
            else:
                add = src._take(args.check_append, far + i * args.check_append)[0]
            ids2.append(list(ids) + list(add))
        results2 = run([f"{n}+{args.check_append}" for n in lens], ids2, repeated)
        low = [r["prompt_len"] for r, n in zip(results2, lens)
               if r["cached_tokens"] is not None and r["cached_tokens"] < n * 0.5]
        if low:
            print(f"  ⚠ The prefix cache was barely used in the 2nd run: {low}")
        results += results2
    extra = dict(prompt_source=src.info() if src else dict(
        kind="random", bos=text_prompt.detect_bos(llm.get_tokenizer(), args.prompt_bos)))
    if args.mode == "patched":
        P = patch_module(args)
        extra["stats"] = dict(P.STATS)
        print(f"  patched forward calls: {P.STATS['fast_calls']} / original forward calls: {P.STATS['orig_calls']}")
        if P.STATS["fast_calls"] == 0:
            print("  ⚠ The patched path was never used (check the settings)")
    return dict(task="check", check_budget=args.check_budget, check_cache=args.check_cache,
                results=results, **extra)


def task_append(args):
    """Chat follow-up turns: with a long history (seq_len) in the prefix cache, measure the prefill time
    (max_tokens=1) of a prompt with append tokens added at the end.
    - At the start of each seq_len, the cache is cleared and the history alone is run once (to put it in the cache;
      this time is also recorded for reference)
    - Each trial uses a different appended part (so that the appended part of a previous trial does not hit the cache)
    - The appended parts are taken from a distant place in the text, and are the same tokens for base and patched
    - The number of tokens actually read from the cache (cached) is also recorded"""
    import torch
    from vllm import SamplingParams

    seq_lens = [int(x) for x in args.seq_lens.split(",")]
    appends = [int(x) for x in args.append_tokens.split(",")]
    n_try = args.warmup + args.trials
    max_len = max(seq_lens) + max(appends) + 16
    llm = make_llm(args, max_len=max_len, budget=args.max_num_batched_tokens or max_len, max_num_seqs=1,
                   prefix_caching=True)
    vocab = llm.llm_engine.model_config.get_vocab_size()
    src = text_prompt.build_source(args, llm)
    bos = text_prompt.detect_bos(llm.get_tokenizer(), args.prompt_bos) if src is None else None
    sp1 = SamplingParams(max_tokens=1, temperature=0.0)

    def history(n):
        if src is None:
            return text_prompt.with_bos(random_ids(n, vocab, n), bos, n)
        return src.take(n, args.prompt_offset)[0]

    def append_part(a, ai, t):
        """Appended part (no BOS), taken from a different place for each (append size, trial)"""
        k = ai * n_try + t
        if src is None:
            return random_ids(a, vocab, 10_000_000 + k)
        far = args.prompt_offset + max(seq_lens) + 1000          # a place that does not overlap the history
        return src._take(a, far + k * max(appends))[0]

    def timed(ids):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = llm.generate({"prompt_token_ids": ids}, sp1, use_tqdm=False)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000, getattr(out[0], "num_cached_tokens", None)

    print(f"{'history':>8} {'append':>6} {'cached':>8} {'prefill med ms':>15} {'min':>8} {'stdev':>8} "
          f"{'(ref) history ms':>17}")
    results = []
    for n in seq_lens:
        hist = history(n)
        try:
            if hasattr(llm, "reset_prefix_cache"):
                llm.reset_prefix_cache()
            hist_ms, _ = timed(hist)            # put the history in the cache (prefill without cache)
            for ai, a in enumerate(appends):
                times, cached, parts = [], [], []
                for t in range(n_try):
                    part = append_part(a, ai, t)
                    ms, c = timed(hist + part)
                    if t >= args.warmup:
                        times.append(ms)
                        cached.append(c)
                        parts += part
                r = dict(seq_len=n, append=a, median_ms=statistics.median(times), min_ms=min(times),
                         stdev_ms=statistics.stdev(times) if len(times) > 1 else 0.0, times_ms=times,
                         cached_tokens=cached, history_ms=hist_ms,
                         prompt_sha=text_prompt.fingerprint(hist + parts))
                c_show = "-" if cached[0] is None else str(min(cached))
                print(f"{n:>8} {a:>6} {c_show:>8} {r['median_ms']:>15.1f} {r['min_ms']:>8.1f} "
                      f"{r['stdev_ms']:>8.1f} {hist_ms:>17.1f}")
                if cached[0] is not None and min(cached) < n * 0.5:
                    print("         ⚠ Less than half of the history was read from the cache (the cache may not be working)")
                results.append(r)
        except torch.OutOfMemoryError:
            print(f"{n:>8}  skipped (OOM)")
            torch.cuda.empty_cache()
    extra = dict(prompt_source=src.info() if src else dict(kind="random", bos=bos))
    if args.mode == "patched":
        P = patch_module(args)
        extra["stats"] = dict(P.STATS)
        print(f"patched forward calls: {P.STATS['fast_calls']} / original forward calls: {P.STATS['orig_calls']}")
    print("Note: cached = tokens read from the cache (block-aligned, so it can be slightly less than the history length)")
    return dict(task="append", append_tokens=appends, results=results, **extra)


def task_speed(args):
    import torch
    from vllm import SamplingParams

    seq_lens = [int(s) for s in args.seq_lens.split(",")]
    max_len = max(seq_lens) + args.decode_tokens + 16
    llm = make_llm(args, max_len=max_len, budget=args.max_num_batched_tokens or max_len, max_num_seqs=1)
    vocab = llm.llm_engine.model_config.get_vocab_size()
    src = text_prompt.build_source(args, llm)
    bos = text_prompt.detect_bos(llm.get_tokenizer(), args.prompt_bos) if src is None else None
    sp1 = SamplingParams(max_tokens=1, temperature=0.0)
    spd = SamplingParams(max_tokens=1 + args.decode_tokens, min_tokens=1 + args.decode_tokens, temperature=0.0)

    def timed(prompt, sp):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = llm.generate(prompt, sp, use_tqdm=False)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000, out

    print(f"{'seq_len':>8} {'prefill med ms':>15} {'min':>8} {'stdev':>8} {'Decode ms/tok':>14} {'stdev':>8}")
    results = []
    for n in seq_lens:
        if src is None:
            ids, rep = text_prompt.with_bos(random_ids(n, vocab, n), bos, n), False
        else:
            ids, rep = src.take(n, args.prompt_offset)
        prompt = {"prompt_token_ids": ids}
        try:
            pre, dec, toks = [], [], None
            for t in range(args.warmup + args.trials):
                tp, _ = timed(prompt, sp1)
                RUNNER_PROF["enabled"] = t >= args.warmup
                td, out = timed(prompt, spd)
                RUNNER_PROF["enabled"] = False
                if t >= args.warmup:
                    pre.append(tp)
                    dec.append((td - tp) / args.decode_tokens)   # per token, with the prefill time subtracted
                    toks = list(out[0].outputs[0].token_ids)
        except torch.OutOfMemoryError:
            print(f"{n:>8}  skipped (OOM)")
            torch.cuda.empty_cache()
            continue
        r = dict(seq_len=n,
                 median_ms=statistics.median(pre), min_ms=min(pre),
                 stdev_ms=statistics.stdev(pre) if len(pre) > 1 else 0.0, times_ms=pre,
                 decode_ms_per_token=statistics.median(dec), decode_min_ms=min(dec),
                 decode_stdev_ms=statistics.stdev(dec) if len(dec) > 1 else 0.0, decode_tokens=toks,
                 prompt_sha=text_prompt.fingerprint(ids), prompt_repeated=rep)
        print(f"{n:>8} {r['median_ms']:>15.1f} {r['min_ms']:>8.1f} {r['stdev_ms']:>8.1f} "
              f"{r['decode_ms_per_token']:>14.3f} {r['decode_stdev_ms']:>8.3f}"
              + ("  (text repeated)" if rep else ""))
        results.append(r)
    extra = dict(prompt_source=src.info() if src else dict(
        kind="random", bos=text_prompt.detect_bos(llm.get_tokenizer(), args.prompt_bos)))
    if args.mode == "patched":
        P = patch_module(args)
        extra["stats"] = dict(P.STATS)
        print(f"patched forward calls: {P.STATS['fast_calls']} / original forward calls: {P.STATS['orig_calls']}")
    if RUNNER_PROF["steps"]:
        steps = RUNNER_PROF["steps"]
        prof = {k: v * 1000 / steps for k, v in RUNNER_PROF["times"].items()}
        extra["runner_profile_ms_per_step"] = prof
        print(f"\n[Runner time] (mean over {steps} steps of generation including decode; CPU time, ms/step)")
        for k in RUNNER_METHODS:
            if k in prof:
                print(f"  {k:<34} {prof[k]:>8.3f}")
    return dict(task="speed", decode_tokens=args.decode_tokens, results=results, **extra)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def describe_source(src):
    if not src or src.get("kind") == "random":
        return "random token ids"
    files = ", ".join(f["file"] for f in src.get("files", []))
    return f"text ({files}, {src.get('total_tokens', 0):,} tokens in total)"


def check_same_inputs(base, pat):
    """Check that base and patched used the same input (old JSON files have no hash; then this check is skipped)."""
    sb, sp = describe_source(base.get("prompt_source")), describe_source(pat.get("prompt_source"))
    print(f"Input: base = {sb}" + ("" if sb == sp else f" / patched = {sp}"))
    bad = [b.get("prompt_len", b.get("seq_len")) for b, p in zip(base["results"], pat["results"])
           if "prompt_sha" in b and "prompt_sha" in p and b["prompt_sha"] != p["prompt_sha"]]
    if bad or sb != sp:
        print("⚠ The inputs differ between base and patched" + (f" (lengths {bad})" if bad else "")
              + ". Re-run with the same --prompt-file and --prompt-offset")
    rep = [b.get("prompt_len", b.get("seq_len")) for b in base["results"] if b.get("prompt_repeated")]
    if rep:
        print(f"Note: inputs containing repeated text (too little text): lengths {rep}")
    print()


def top_gaps(steps):
    """Gap between the top-2 logprobs (top1 - top2) at each step."""
    out = []
    for d in steps:
        v = sorted(d.values(), reverse=True)
        if len(v) >= 2:
            out.append(v[0] - v[1])
    return out


def compare(base_path, pat_path, profile_path=None):
    base, pat = json.load(open(base_path)), json.load(open(pat_path))
    if base["task"] != pat["task"]:
        sys.exit("Cannot compare JSON files from different tasks")
    check_same_inputs(base, pat)
    if base["task"] == "check":
        print(f"[Output equivalence] (chunked prefill {base['check_budget']} tokens, "
              f"{len(base['results']) // (2 if base.get('check_cache') else 1)} requests processed together"
              + ("; prefix cache on: rows \"len+append\" are the 2nd run, with the original prompt read from the cache" if base.get("check_cache") else "")
              + ")")
        print(f"{'prompt len':>10} {'tokens':>12} {'first diverge':>16} {'max top1 lp diff':>18} "
              f"{'min top2 gap':>16} {'median':>8} {f'near(<{NEAR_TIE})':>12}")
        for b, p in zip(base["results"], pat["results"]):
            same = b["tokens"] == p["tokens"]
            first = next((i for i, (x, y) in enumerate(zip(b["tokens"], p["tokens"])) if x != y), None)
            diffs = []
            for i, (lb, lpp) in enumerate(zip(b["top_logprobs"], p["top_logprobs"])):
                if first is not None and i > first:
                    break   # after the divergence the inputs differ, so do not compare
                tok = str(b["tokens"][i])
                if tok in lb and tok in lpp:
                    diffs.append(abs(lb[tok] - lpp[tok]))
            # Top-2 gap in the baseline (up to the divergence). The smaller it is, the more easily rounding swaps them
            n_cmp = len(b["top_logprobs"]) if first is None else first + 1
            gaps = top_gaps(b["top_logprobs"][:n_cmp])
            near = sum(g < NEAR_TIE for g in gaps)
            print(f"{b['prompt_len']:>10} {'match' if same else 'MISMATCH':>12} "
                  f"{('-' if first is None else str(first)):>16} {max(diffs) if diffs else float('nan'):>18.2e} "
                  f"{min(gaps) if gaps else float('nan'):>16.4f} "
                  f"{statistics.median(gaps) if gaps else float('nan'):>8.3f} {f'{near}/{len(gaps)}':>12}")
            if "text" in b:
                print(f"{'':>10}   base output   : {b['text'][:50].replace(chr(10), '⏎')}")
                if not same and "text" in p:
                    print(f"{'':>10}   patched output: {p['text'][:50].replace(chr(10), '⏎')}")
            if first is not None:
                # At the divergence step, show the logprobs of both choices (to judge whether it is a near-tie)
                tb, tp = str(b["tokens"][first]), str(p["tokens"][first])
                lb, lpp = b["top_logprobs"][first], p["top_logprobs"][first]
                fmt = lambda d, t: f"{d[t]:.4f}" if t in d else "not in top 5"
                print(f"{'':>10}   details at divergence step {first}:")
                print(f"{'':>10}     base   : base's choice {tb} = {fmt(lb, tb)}, patched's choice {tp} = {fmt(lb, tp)}")
                print(f"{'':>10}     patched: base's choice {tb} = {fmt(lpp, tb)}, patched's choice {tp} = {fmt(lpp, tp)}")
                if tb in lb and tp in lb:
                    gap = lb[tb] - lb[tp]
                    print(f"{'':>10}     -> top-2 gap in base: {gap:.4f}"
                          + (" (at or below the logprob error level = swap of near-tied candidates)" if gap <= max(max(diffs or [0]) * 1.5, NEAR_TIE)
                             else " (much larger than the error = possible bug in the patch)"))
        if "stats" in pat:
            print(f"patched forward calls: {pat['stats']['fast_calls']}")
        print("Note: in bf16, a different computation order can change logprobs by ~1e-2, "
              "and when the top-2 candidates are nearly tied, the outputs can diverge partway")
        print(f"Note: top2 gap = gap between the top-1 and top-2 logprobs at each generation step of the baseline (up to the divergence). "
              f"near = number of steps where that gap is below {NEAR_TIE} (about 2 bf16 steps for Qwen, 1 step for Gemma)")
        return

    if base["task"] == "append":
        print("[Long history + append] (prefix cache on; prefill of the appended part, max_tokens=1)")
        print(f"{'history':>8} {'append':>6} {'cached':>8} {'base ms':>9} {'patch ms':>9} {'speedup':>8} {'diff ms':>8} "
              f"{'noise':>9}")
        pm = {(r["seq_len"], r["append"]): r for r in pat["results"]}
        for b in base["results"]:
            p = pm.get((b["seq_len"], b["append"]))
            if p is None:
                continue
            noise = ((b["stdev_ms"] / b["median_ms"]) ** 2 + (p["stdev_ms"] / p["median_ms"]) ** 2) ** 0.5
            c = b.get("cached_tokens") or [None]
            c_show = "-" if c[0] is None else str(min(c))
            print(f"{b['seq_len']:>8} {b['append']:>6} {c_show:>8} {b['median_ms']:>9.1f} {p['median_ms']:>9.1f} "
                  f"{b['median_ms'] / p['median_ms']:>7.3f}x {p['median_ms'] - b['median_ms']:>+8.1f} "
                  f"{'±' + format(noise * 100, '.1f') + '%':>9}")
        if "stats" in pat:
            print(f"patched forward calls: {pat['stats']['fast_calls']}")
        print("Note: speedup = base / patched (>1 means the patched version is faster). cached = tokens read from the cache")
        return

    bound = {}
    if profile_path:
        try:
            bound = {r["seq_len"]: r["upper_bound_speedup"] for r in json.load(open(profile_path))["results"]}
        except FileNotFoundError:
            print(f"⚠ {profile_path} not found; upper bounds are not shown")
    bm = {r["seq_len"]: r for r in base["results"]}
    pm = {r["seq_len"]: r for r in pat["results"]}
    common = sorted(set(bm) & set(pm))
    print("[Prefill] (whole generate, max_tokens=1)")
    print(f"{'seq_len':>8} {'base ms':>10} {'patch ms':>10} {'x (median)':>12} {'x (min)':>10} {'noise':>10}"
          + (f" {'bound A':>8}" if bound else ""))
    for n in common:
        b, p = bm[n], pm[n]
        noise = ((b["stdev_ms"] / b["median_ms"]) ** 2 + (p["stdev_ms"] / p["median_ms"]) ** 2) ** 0.5
        line = (f"{n:>8} {b['median_ms']:>10.1f} {p['median_ms']:>10.1f} {b['median_ms'] / p['median_ms']:>11.3f}x "
                f"{b['min_ms'] / p['min_ms']:>9.3f}x {'±' + format(noise * 100, '.1f') + '%':>10}")
        if bound:
            line += f" {bound.get(n, float('nan')):>7.3f}x"
        print(line)
    print(f"\n[Decode] (per token, {base['decode_tokens']} tokens generated; about 1.000x means no effect)")
    print(f"{'seq_len':>8} {'base ms/tok':>11} {'patch ms/tok':>12} {'speedup':>8} {'tokens':>10}")
    for n in common:
        b, p = bm[n], pm[n]
        same = "match" if b["decode_tokens"] == p["decode_tokens"] else "MISMATCH"
        print(f"{n:>8} {b['decode_ms_per_token']:>11.3f} {p['decode_ms_per_token']:>12.3f} "
              f"{b['decode_ms_per_token'] / p['decode_ms_per_token']:>7.3f}x {same:>10}")
    if "runner_profile_ms_per_step" in base and "runner_profile_ms_per_step" in pat:
        bp, pp = base["runner_profile_ms_per_step"], pat["runner_profile_ms_per_step"]
        print(f"\n[Runner time] (ms/step, CPU time; {base.get('mode')} -> {pat.get('mode')})")
        print(f"{'method':<34} {base.get('mode', 'A'):>10} {pat.get('mode', 'B'):>10} {'diff':>8}")
        for k in RUNNER_METHODS:
            if k in bp or k in pp:
                a, b = bp.get(k, 0.0), pp.get(k, 0.0)
                print(f"{k:<34} {a:>10.3f} {b:>10.3f} {b - a:>+8.3f}")
    print("\nNote: bound A is the value from profile_vllm.py (relative to the decoder-layer time). The whole generate "
          "also includes work outside the decoder layers, so the measured speedup is naturally a bit smaller")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--mode", choices=["base", "patched", "flagonly"],
                    help="flagonly: only enable kv_sharing_fast_prefill (no patch; for finding the cause of differences)")
    ap.add_argument("--task", choices=["check", "speed", "append"], default="speed",
                    help="append: put a long history in the prefix cache and measure the prefill of appended tokens "
                         "(chat follow-up turns)")
    ap.add_argument("--append-tokens", default="128,512,2048",
                    help="append: number of tokens appended to the history (comma-separated)")
    ap.add_argument("--seq-lens", default="1024,4096,16384,32768,65536")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--max-num-batched-tokens", type=int, default=None,
                    help="speed: if given, prefill is chunked (if not, it is processed in one forward)")
    ap.add_argument("--check-lens", default="300,1500,3000,6000", help="check: lengths of the prompts processed together")
    ap.add_argument("--check-budget", type=int, default=2048, help="check: token budget per step (chunked prefill)")
    ap.add_argument("--gen-tokens", type=int, default=32, help="check: number of tokens to generate")
    ap.add_argument("--check-cache", action="store_true",
                    help="check: enable the prefix cache and also generate a 2nd time with text appended to each prompt "
                         "(checks that the computation after reading from the cache is correct)")
    ap.add_argument("--check-append", type=int, default=256, help="check --check-cache: tokens appended in the 2nd run")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--runner", choices=["v1", "v2"], default="v1",
                    help="vLLM model runner. The patch only works with V1, so the baseline is also measured with V1")
    ap.add_argument("--patch-module", default="vllm_last_layer_skip",
                    help="patch module (vllm_last_layer_skip_compile also supports --eager no)")
    ap.add_argument("--language-model-only", choices=["auto", "yes", "no"], default="auto",
                    help="load a VLM as text-only (auto: yes for Qwen3.5 and Gemma 4)")
    ap.add_argument("--eager", choices=["yes", "no"], default="yes",
                    help="yes: enforce_eager=True (default; the only option for the patched version). "
                         "no: use torch.compile and CUDA Graph (for comparing the baseline with eager)")
    ap.add_argument("--profile-runner", action="store_true",
                    help="speed: record the time of each vLLM runner method (ms/step)")
    text_prompt.add_args(ap)
    ap.add_argument("--json")
    ap.add_argument("--compare", nargs=2, metavar=("BASE_JSON", "PATCHED_JSON"))
    ap.add_argument("--profile-json", help="JSON from profile_vllm.py (shows the upper bounds side by side)")
    args = ap.parse_args()

    if args.compare:
        return compare(*args.compare, args.profile_json)
    if not args.model or not args.mode:
        ap.error("specify --model and --mode (or --compare to only compare)")

    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1" if args.runner == "v2" else "0"  # must be set before importing vLLM
    if args.mode == "patched" and args.runner == "v2":
        ap.error("the patch only works with the V1 runner (--runner v1)")
    if args.mode == "patched" and args.eager == "no":
        if not getattr(importlib.import_module(args.patch_module), "SUPPORTS_COMPILE", False):
            ap.error(f"{args.patch_module} does not support torch.compile / CUDA Graph (run with --eager yes)")
    import torch
    import vllm

    print(f"Model: {args.model} / mode={args.mode} / patch={args.patch_module} / task={args.task} / runner={args.runner} / "
          f"eager={args.eager} / "
          f"vLLM {vllm.__version__} / torch {torch.__version__}")
    res = {"check": task_check, "speed": task_speed, "append": task_append}[args.task](args)
    res.update(model=args.model, mode=args.mode, runner=args.runner, eager=args.eager, patch_module=args.patch_module)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(f"Saved JSON: {args.json}")


if __name__ == "__main__":
    sys.exit(main())
