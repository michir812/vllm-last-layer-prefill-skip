#!/usr/bin/env python3
"""
Aggregates the JSON results of bench_vllm.py --task speed measured in several processes, and compares
the decode / prefill time of the baseline and the patched version.

Timings vary by about ±4% from process to process, so instead of a 1-to-1 comparison this compares
"the mean over all baseline processes" with "the mean over all patched processes", and judges whether
the difference is meaningful against the process-to-process variation (standard deviation).

Usage:
  python aggregate_decode.py --base dec_q35_base_*.json --patched dec_q35_patched_*.json
  python aggregate_decode.py --base "g12_append_base_*.json" --patched "g12_append_patched_*.json"
    (results of --task append are aggregated per (history, append) pair)
"""

import argparse
import glob
import json
import statistics


def load(patterns):
    files = sorted({f for p in patterns for f in glob.glob(p)})
    return files, [json.load(open(f)) for f in files]


def collect(runs, key):
    out = {}
    for r in runs:
        for row in r["results"]:
            if key in row:
                # results of --task append are keyed by (history length, append length)
                k = (row["seq_len"], row["append"]) if "append" in row else row["seq_len"]
                out.setdefault(k, []).append(row[key])
    return out


def summarize(b, p, label, unit):
    if not (set(b) & set(p)):
        return
    print(f"\n[{label}] (median per process, averaged across processes)")
    print(f"{'seq_len':>12} {'base mean':>10} {'± (procs)':>12} {'patch mean':>11} {'± (procs)':>12} "
          f"{'speedup':>8} {'diff':>9} {'verdict':>14}")
    for n in sorted(set(b) & set(p), key=lambda k: k if isinstance(k, tuple) else (k, 0)):
        mb, mp = statistics.mean(b[n]), statistics.mean(p[n])
        sb = statistics.stdev(b[n]) if len(b[n]) > 1 else float("nan")
        sp = statistics.stdev(p[n]) if len(p[n]) > 1 else float("nan")
        # Standard error of the difference of the means (rough). A difference above twice this is "significant"
        se = ((sb ** 2) / len(b[n]) + (sp ** 2) / len(p[n])) ** 0.5
        diff = mp - mb
        verdict = "significant" if se == se and abs(diff) > 2 * se else "within noise"
        name = f"{n[0]}+{n[1]}" if isinstance(n, tuple) else str(n)
        print(f"{name:>12} {mb:>10.3f} {sb:>12.3f} {mp:>11.3f} {sp:>12.3f} {mb / mp:>7.3f}x "
              f"{diff:>+8.3f}{unit} {verdict:>14}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", nargs="+", required=True, help="baseline JSON files (wildcards allowed)")
    ap.add_argument("--patched", nargs="+", required=True, help="patched JSON files (wildcards allowed)")
    args = ap.parse_args()

    fb, rb = load(args.base)
    fp, rp = load(args.patched)
    print(f"base: {len(fb)} processes: {', '.join(fb)}")
    print(f"patched: {len(fp)} processes: {', '.join(fp)}")
    if len(fb) < 2 or len(fp) < 2:
        print("⚠ At least 2 processes per mode are needed to estimate the process-to-process variation")

    summarize(collect(rb, "decode_ms_per_token"), collect(rp, "decode_ms_per_token"),
              "Decode ms/token", "ms")
    is_append = any(r.get("task") == "append" for r in rb + rp)
    summarize(collect(rb, "median_ms"), collect(rp, "median_ms"),
              "Prefill ms of the appended part (history+append, prefix cache on)" if is_append
              else "Prefill ms (whole generate)", "ms")
    print("\nspeedup = base / patched (>1 means the patched version is faster). "
          "verdict: whether the difference of the means exceeds about twice the error expected from the process-to-process variation")

    profs_b = [r["runner_profile_ms_per_step"] for r in rb if "runner_profile_ms_per_step" in r]
    profs_p = [r["runner_profile_ms_per_step"] for r in rp if "runner_profile_ms_per_step" in r]
    if profs_b and profs_p:
        print("\n[Runner time] (ms/step, CPU time, mean across processes)")
        keys = [k for k in profs_b[0] if k in profs_p[0]]
        print(f"{'method':<34} {'base':>9} {'patched':>9} {'diff':>8}")
        for k in keys:
            a = statistics.mean(x[k] for x in profs_b)
            c = statistics.mean(x[k] for x in profs_p)
            print(f"{k:<34} {a:>9.3f} {c:>9.3f} {c - a:>+8.3f}")


if __name__ == "__main__":
    main()
