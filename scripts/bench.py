#!/usr/bin/env python3
"""Benchmark a locally-served OpenAI-compatible model.

Usage:
    python bench.py                          # 3 rounds, default URL
    python bench.py --rounds 10
    python bench.py --tokens 512
    python bench.py --url http://192.168.31.200:8090

Prints per-round decode/prefill speed and a summary.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:8090"
DEFAULT_MODEL = "Qwen4-35B-A3B"

PROMPTS = [
    "Explain how ocean currents regulate global climate in detail.",
    "Describe the lifecycle of a star from nebula to supernova.",
    "Write a technical explanation of how transformer attention works.",
]


def post_json(url, payload, timeout=600):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_ready(base):
    try:
        with urllib.request.urlopen(f"{base}/v1/status", timeout=10) as r:
            d = json.loads(r.read().decode("utf-8"))
            return d.get("state"), d.get("model"), d.get("resident_mib")
    except urllib.error.URLError as e:
        print(f"[ERROR] 无法连接 {base}: {e}", file=sys.stderr)
        return None, None, None


def main():
    ap = argparse.ArgumentParser(description="Benchmark local LLM server")
    ap.add_argument("--url", default=DEFAULT_URL, help="server base URL")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="model id")
    ap.add_argument("--rounds", type=int, default=3, help="number of rounds")
    ap.add_argument("--tokens", type=int, default=256, help="max tokens per round")
    ap.add_argument("--warmup", type=int, default=1, help="warmup rounds (not counted)")
    ap.add_argument("--thinking", action="store_true", help="enable thinking mode")
    args = ap.parse_args()

    base = args.url.rstrip("/")
    state, model, resident = check_ready(base)
    if state is None:
        sys.exit(1)
    print(f"server : {base}")
    print(f"state  : {state}")
    print(f"model  : {model}  (resident {resident} MiB)")
    if state != "ready":
        print("[WARN] server not ready; results may be meaningless")
    print()

    def run(prompt, max_tokens):
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        }
        if not args.thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        t0 = time.time()
        d = post_json(f"{base}/v1/chat/completions", payload)
        wall = time.time() - t0
        return d, wall

    # warmup: first request pulls experts from disk
    if args.warmup:
        print(f"warming up ({args.warmup} round(s)) ...", end="", flush=True)
        for i in range(args.warmup):
            run("warmup", 32)
            print(".", end="", flush=True)
        print(" done\n")

    decodes, prefills, walls = [], [], []
    print(f"{'round':>5}  {'decode':>10}  {'prefill':>10}  {'tokens':>7}  {'wall':>8}")
    print("-" * 48)

    for i in range(args.rounds):
        prompt = PROMPTS[i % len(PROMPTS)]
        try:
            d, wall = run(prompt, args.tokens)
        except Exception as e:
            print(f"{i+1:>5}  ERROR: {e}")
            continue

        t = d.get("timings") or {}
        dec = t.get("predicted_per_second", 0.0)
        pre = t.get("prompt_per_second", 0.0)
        n = t.get("predicted_n", 0)
        decodes.append(dec)
        prefills.append(pre)
        walls.append(wall)
        print(f"{i+1:>5}  {dec:>9.1f}t  {pre:>9.1f}t  {n:>7}  {wall:>7.2f}s")

    if not decodes:
        print("\n[ERROR] no successful rounds")
        sys.exit(1)

    print("-" * 48)
    print(f"{'mean':>5}  {statistics.mean(decodes):>9.1f}t  "
          f"{statistics.mean(prefills):>9.1f}t  {'':>7}  {statistics.mean(walls):>7.2f}s")
    if len(decodes) > 1:
        print(f"{'min':>5}  {min(decodes):>9.1f}t")
        print(f"{'max':>5}  {max(decodes):>9.1f}t")
        if len(decodes) > 2:
            print(f"{'stdev':>5}  {statistics.stdev(decodes):>9.1f}t")

    m = statistics.mean(decodes)
    if m < 10:
        print("\n[!] below 10 tok/s - check for VRAM paging (see docs/tuning.md)")
    elif m < 35:
        print("\n[!] low - check power plan is Turbo and RAM is not exhausted")
    elif m >= 50:
        print("\n[OK] healthy")


if __name__ == "__main__":
    main()
