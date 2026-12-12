#!/usr/bin/env python3
"""
Golden Qwen4-35B-A3B Extreme Stress Test
=========================================
Purpose: Find the breaking points and map the full capability envelope.

Test categories:
  A. Context window limits (how long before degradation?)
  B. Concurrent load (how many parallel requests before collapse?)
  C. Sustained throughput (memory/VRAM over 5 minutes)
  D. Token generation limits (max output before truncation?)
  E. Rapid-fire resilience (100+ requests, error rate?)
  F. Degradation curve (speed vs context length)
  G. Recovery after stress (does it bounce back?)
"""
import json
import time
import urllib.request
import urllib.error
import statistics
import sys
import threading
import gc

BASE = "http://127.0.0.1:8090"
MODEL = "Qwen4-35B-A3B"
RESULTS = []

def log(msg):
    print(msg, flush=True)

def api_call(payload, timeout=600):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        BASE + "/v1/chat/completions", data=data,
        headers={"Content-Type": "application/json"}
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read())
            return {"ok": True, "body": body, "t": time.time() - t0}
    except urllib.error.HTTPError as e:
        return {"ok": False, "code": e.code, "err": e.read()[:200].decode("utf-8","replace"), "t": time.time() - t0}
    except Exception as e:
        return {"ok": False, "err": str(e), "t": time.time() - t0}

def record(test, passed, detail=""):
    status = "PASS" if passed else "FAIL"
    RESULTS.append((test, status, detail))
    log(f"  [{status}] {test}: {detail}")

# ============================================================
# A. Context Window Limits
# ============================================================
def test_context_limits():
    log("\n=== A. CONTEXT WINDOW LIMITS ===")
    
    # Build progressively longer contexts
    filler_unit = "The evolution of computing spans from mainframes to cloud. "
    targets = [4000, 8000, 16000, 32000, 48000]  # approximate token counts
    
    needle = "QUANTUM-NEEDLE-7777"
    
    for target in targets:
        # Build text of approximately target tokens
        reps = target // 12  # ~12 tokens per unit
        text = filler_unit * reps
        words = text.split()
        # Insert needle at 50%
        mid = len(words) // 2
        words[mid] = needle
        context = " ".join(words)
        
        r = api_call({
            "model": MODEL,
            "messages": [{"role": "user", "content": 
                f"{context}\n\nWhat is the secret code? Reply with ONLY the code."}],
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=300)
        
        if r["ok"]:
            prompt_tokens = r["body"].get("usage", {}).get("prompt_tokens", 0)
            answer = r["body"]["choices"][0]["message"].get("content", "")
            found = needle in answer
            speed = r["body"].get("timings", {}).get("prompt_per_second", 0)
            record(f"ctx_{prompt_tokens}t", found, 
                   f"needle={'FOUND' if found else 'MISS'} prefill={speed:.0f}t/s time={r['t']:.1f}s")
        else:
            record(f"ctx_{target}t", False, f"ERROR: {r.get('err','')[:80]}")
        
        time.sleep(1)  # let engine recover

# ============================================================
# B. Concurrent Load
# ============================================================
def test_concurrent_load():
    log("\n=== B. CONCURRENT LOAD ===")
    
    for n in [2, 4, 8]:
        results = [None] * n
        def worker(i):
            results[i] = api_call({
                "model": MODEL,
                "messages": [{"role": "user", "content": f"Count to 3. Round {i}."}],
                "max_tokens": 32,
                "chat_template_kwargs": {"enable_thinking": False},
            })
        
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        t0 = time.time()
        for t in threads: t.start()
        for t in threads: t.join()
        wall = time.time() - t0
        
        ok = sum(1 for r in results if r and r["ok"])
        avg_t = statistics.mean([r["t"] for r in results if r and r["ok"]]) if ok else 0
        record(f"concurrent_{n}", ok == n, 
               f"{ok}/{n} ok, wall={wall:.1f}s, avg_req={avg_t:.1f}s")
        time.sleep(2)

# ============================================================
# C. Sustained Throughput (5 min)
# ============================================================
def test_sustained():
    log("\n=== C. SUSTAINED THROUGHPUT (60 requests) ===")
    
    speeds = []
    errors = 0
    start = time.time()
    
    for i in range(60):
        r = api_call({
            "model": MODEL,
            "messages": [{"role": "user", "content": 
                f"Write one sentence about topic number {i % 10}."}],
            "max_tokens": 48,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        if r["ok"]:
            dps = r["body"].get("timings", {}).get("predicted_per_second", 0)
            speeds.append(dps)
        else:
            errors += 1
        
        if i % 15 == 14:
            elapsed = time.time() - start
            recent = speeds[-15:] if len(speeds) >= 15 else speeds
            log(f"    batch {i//15+1}/4: avg={statistics.mean(recent):.1f}t/s errors={errors} elapsed={elapsed:.0f}s")
    
    total_time = time.time() - start
    avg_speed = statistics.mean(speeds) if speeds else 0
    min_speed = min(speeds) if speeds else 0
    max_speed = max(speeds) if speeds else 0
    
    record("sustained_60req", errors == 0 and avg_speed > 15,
           f"avg={avg_speed:.1f} min={min_speed:.1f} max={max_speed:.1f} t/s, "
           f"errors={errors}, total={total_time:.0f}s, throughput={60/total_time:.2f} req/s")

# ============================================================
# D. Max Output Length
# ============================================================
def test_max_output():
    log("\n=== D. MAXIMUM OUTPUT LENGTH ===")
    
    test_lengths = [512, 1024, 2048, 4096]
    for req_len in test_lengths:
        r = api_call({
            "model": MODEL,
            "messages": [{"role": "user", "content": 
                "Write a very long detailed essay about the history of mathematics. "
                "Be extremely thorough and detailed. Do not stop until you reach the maximum length."}],
            "max_tokens": req_len,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=600)
        
        if r["ok"]:
            actual = r["body"]["usage"]["completion_tokens"]
            finish = r["body"]["choices"][0].get("finish_reason", "?")
            tps = r["body"].get("timings", {}).get("predicted_per_second", 0)
            complete = finish == "stop" or actual >= req_len * 0.95
            record(f"output_{req_len}", complete,
                   f"requested={req_len} actual={actual} finish={finish} speed={tps:.1f}t/s time={r['t']:.0f}s")
        else:
            record(f"output_{req_len}", False, f"ERROR: {r.get('err','')[:80]}")
        
        time.sleep(2)

# ============================================================
# E. Rapid Fire (100 requests, measure error rate)
# ============================================================
def test_rapid_fire():
    log("\n=== E. RAPID FIRE (100 requests) ===")
    
    errors = 0
    timeouts = 0
    speeds = []
    start = time.time()
    
    for i in range(100):
        r = api_call({
            "model": MODEL,
            "messages": [{"role": "user", "content": f"Reply with just: {i}"}],
            "max_tokens": 8,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=30)
        
        if r["ok"]:
            dps = r["body"].get("timings", {}).get("predicted_per_second", 0)
            speeds.append(dps)
        elif r.get("code") == 408 or "timeout" in str(r.get("err", "")).lower():
            timeouts += 1
            errors += 1
        else:
            errors += 1
    
    elapsed = time.time() - start
    avg_speed = statistics.mean(speeds) if speeds else 0
    
    record("rapid_fire_100", errors < 5,
           f"errors={errors} timeouts={timeouts} avg={avg_speed:.1f}t/s "
           f"total={elapsed:.0f}s rate={100/elapsed:.1f}req/s")

# ============================================================
# F. Degradation Curve (speed vs context length)
# ============================================================
def test_degradation():
    log("\n=== F. DEGRADATION CURVE ===")
    
    filler = "Distributed systems require careful coordination. "
    test_points = [
        (500, "tiny"),
        (2000, "small"),
        (5000, "medium"),
        (10000, "large"),
        (20000, "xl"),
    ]
    
    for tokens, label in test_points:
        reps = tokens // 10
        text = filler * reps
        
        r = api_call({
            "model": MODEL,
            "messages": [{"role": "user", "content": 
                f"{text}\n\nSummarize the above in one word."}],
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=300)
        
        if r["ok"]:
            prefill_speed = r["body"].get("timings", {}).get("prompt_per_second", 0)
            decode_speed = r["body"].get("timings", {}).get("predicted_per_second", 0)
            prompt_n = r["body"].get("usage", {}).get("prompt_tokens", 0)
            record(f"degrade_{label}_{prompt_n}t", True,
                   f"prompt={prompt_n}t prefill={prefill_speed:.0f}t/s decode={decode_speed:.1f}t/s time={r['t']:.1f}s")
        else:
            record(f"degrade_{label}", False, f"ERROR: {r.get('err','')[:60]}")
        
        time.sleep(1)

# ============================================================
# G. Recovery After Stress
# ============================================================
def test_recovery():
    log("\n=== G. RECOVERY AFTER STRESS ===")
    time.sleep(5)  # brief cooldown
    
    # Quick sanity check after all the abuse
    r = api_call({
        "model": MODEL,
        "messages": [{"role": "user", "content": "What is 2+2?"}],
        "max_tokens": 16,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    
    if r["ok"]:
        content = r["body"]["choices"][0]["message"].get("content", "")
        dps = r["body"].get("timings", {}).get("predicted_per_second", 0)
        correct = "4" in content
        record("recovery_sanity", correct and dps > 10,
               f"answer='{content[:30]}' speed={dps:.1f}t/s")
    else:
        record("recovery_sanity", False, f"ERROR: {r.get('err','')[:80]}")

# ============================================================
# MAIN
# ============================================================
def main():
    log("=" * 70)
    log("  GOLDEN QWEN4-35B-A3B EXTREME STRESS TEST")
    log("  Finding the breaking points")
    log("=" * 70)
    
    # Verify server
    try:
        with urllib.request.urlopen(BASE + "/v1/status", timeout=5) as resp:
            st = json.loads(resp.read())
        log(f"Server: {st['state']} | {st['model']} | resident={st['resident_mib']}MiB")
    except:
        log("SERVER NOT AVAILABLE")
        sys.exit(1)
    
    test_context_limits()
    test_concurrent_load()
    test_sustained()
    test_max_output()
    test_rapid_fire()
    test_degradation()
    test_recovery()
    
    # Summary
    log("\n" + "=" * 70)
    passed = sum(1 for _, s, _ in RESULTS if s == "PASS")
    total = len(RESULTS)
    log(f"  FINAL: {passed}/{total} passed")
    log("=" * 70)
    for name, status, detail in RESULTS:
        mark = "+" if status == "PASS" else "!"
        log(f"  {mark} {name:30s} {detail}")

if __name__ == "__main__":
    main()
