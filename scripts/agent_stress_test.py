#!/usr/bin/env python3
"""Agent scenario stress test for Golden Qwen4 on SlenderEngine.
Tests: short chat, long context, tool calling, rapid fire, long gen,
       conversation park/resume, streaming latency, cold start.
"""
import json
import time
import urllib.request
import urllib.error
import sys

BASE = "http://127.0.0.1:8090"
MODEL = "Qwen4-35B-A3B"
RESULTS = []

def call(path, payload, timeout=300, stream=False):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, headers={
        "Content-Type": "application/json",
    })
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if stream:
                first_tok = None
                chunks = 0
                for line in r:
                    if line.startswith(b"data:"):
                        chunks += 1
                        if first_tok is None and b'"content"' in line:
                            first_tok = time.time() - t0
                return {"ok": True, "total": time.time() - t0,
                        "first_tok": first_tok, "chunks": chunks}
            body = json.loads(r.read())
            return {"ok": True, "total": time.time() - t0, "body": body}
    except urllib.error.HTTPError as e:
        return {"ok": False, "code": e.code, "err": e.read()[:200].decode("utf-8", "replace")}
    except Exception as e:
        return {"ok": False, "err": f"{type(e).__name__}: {e}"}

def record(name, result, extra=""):
    status = "PASS" if result.get("ok") else "FAIL"
    line = f"{status:4s} | {name:35s} | {result.get('total', 0):7.2f}s | {extra}"
    print(line, flush=True)
    RESULTS.append((name, result, extra))
    return result

def bench_short_chat():
    """S1: single short exchanges (typical chat turn)"""
    for i in range(3):
        r = call("/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": f"Say hello #{i} in one word."}],
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        record(f"S1.short_chat_{i}", r,
               f"gen={r.get('body',{}).get('usage',{}).get('completion_tokens','?')}tok")

def bench_streaming():
    """S2: streaming latency (agent UI responsiveness)"""
    for i in range(3):
        r = call("/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": f"Count from {i} to 5, one per line."}],
            "max_tokens": 64,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }, stream=True)
        record(f"S2.streaming_{i}", r, f"first_tok={r.get('first_tok')}s")

def bench_tool_calling():
    """S3: function/tool calling (agent core capability)"""
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }
        }
    }]
    for city in ["Beijing", "Shanghai", "Shenzhen"]:
        r = call("/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": f"What's the weather in {city}?"}],
            "tools": tools,
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        body = r.get("body", {})
        tc = body.get("choices", [{}])[0].get("message", {}).get("tool_calls")
        has_tc = bool(tc)
        record(f"S3.tool_call_{city}", r,
               f"tool_calls={'YES' if has_tc else 'NO'} args={tc[0]['function']['arguments'] if has_tc else '-'}")

def bench_multi_turn_tool():
    """S4: multi-turn tool loop (agent: call tool -> get result -> continue)"""
    tools = [{
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
        }
    }]
    msgs = [
        {"role": "user", "content": "Read the file /tmp/test.py and tell me what it does."},
    ]
    # Turn 1: model should call read_file
    r1 = call("/v1/chat/completions", {
        "model": MODEL, "messages": msgs, "tools": tools, "max_tokens": 128,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    record("S4.turn1_tool_request", r1)
    if r1.get("ok"):
        msg = r1["body"]["choices"][0]["message"]
        msgs.append(msg)
        # Simulate tool result
        msgs.append({"role": "tool", "tool_call_id": msg["tool_calls"][0]["id"],
                     "content": "def main():\n    print('hello')\n\nif __name__ == '__main__':\n    main()"})
        # Turn 2: model should summarize
        r2 = call("/v1/chat/completions", {
            "model": MODEL, "messages": msgs, "tools": tools, "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        record("S4.turn2_after_tool_result", r2)
        content = r2.get("body", {}).get("choices", [{}])[0].get("message", {}).get("content", "")
        print(f"     -> model said: {content[:120]}")

def bench_long_context():
    """S5: long context handling (agent accumulates history)"""
    # Build ~8K token context
    filler = "The quick brown fox jumps over the lazy dog. " * 2000
    msgs = [
        {"role": "user", "content": filler[:32000]},
        {"role": "assistant", "content": "I see a long text about a fox."},
        {"role": "user", "content": "In one sentence, what was that text about?"},
    ]
    r = call("/v1/chat/completions", {
        "model": MODEL, "messages": msgs, "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False},
    }, timeout=300)
    prompt_n = r.get("body", {}).get("usage", {}).get("prompt_tokens", "?")
    record("S5.long_context_8k", r, f"prompt_tokens={prompt_n}")

def bench_rapid_fire():
    """S6: rapid sequential requests (agent tool loop speed)"""
    times = []
    for i in range(10):
        t0 = time.time()
        r = call("/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": f"Reply with just the number {i}."}],
            "max_tokens": 8,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        dt = time.time() - t0
        times.append(dt)
        if not r.get("ok"):
            record(f"S6.rapid_{i}", r)
            return
    avg = sum(times) / len(times)
    record("S6.rapid_fire_10x", {"ok": True, "total": sum(times)},
           f"avg={avg:.2f}s min={min(times):.2f}s max={max(times):.2f}s")

def bench_long_generation():
    """S7: sustained long generation (agent writing code/report)"""
    r = call("/v1/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Write a detailed guide on Python async programming, covering asyncio, await, tasks, and error handling. Be thorough."}],
        "max_tokens": 1024,
        "chat_template_kwargs": {"enable_thinking": False},
    }, timeout=300)
    gen = r.get("body", {}).get("usage", {}).get("completion_tokens", "?")
    record("S7.long_gen_1024", r, f"generated={gen}tok")

def bench_concurrent():
    """S8: parallel requests (agent sub-tasks)"""
    import threading
    results = [None] * 3
    def worker(i):
        results[i] = call("/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": f"Write one sentence about topic {i}."}],
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
        })
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
    t0 = time.time()
    for t in threads: t.start()
    for t in threads: t.join()
    total = time.time() - t0
    oks = sum(1 for r in results if r and r.get("ok"))
    record("S8.concurrent_3 ", {"ok": oks == 3, "total": total},
           f"{oks}/3 ok, wall={total:.1f}s")

def bench_cold_start():
    """S9: fresh conversation after idle (simulates agent session resumption)"""
    import subprocess
    # Park: send a request, wait, then send another (tests KV cache eviction)
    r1 = call("/v1/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Remember: the magic word is PURPLE-ELEPHANT."}],
        "max_tokens": 32,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    record("S9a.park_write", r1)
    time.sleep(3)
    # New conversation (no context) - should not see the magic word
    r2 = call("/v1/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": "What is the magic word?"}],
        "max_tokens": 32,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    content = r2.get("body", {}).get("choices", [{}])[0].get("message", {}).get("content", "")
    leaked = "PURPLE-ELEPHANT" in content
    record("S9b.isolation_check", r2, f"leaked={leaked} said='{content[:60]}'")

def main():
    print("=" * 80)
    print("Golden Qwen4 Agent Stress Test")
    print(f"Target: {BASE}")
    print("=" * 80)

    # Check server (GET, not POST)
    try:
        with urllib.request.urlopen(BASE + "/v1/status", timeout=5) as resp:
            st = json.loads(resp.read())
        print(f"Server: {st.get('state')} | loaded: {st.get('loaded')} | resident: {st.get('resident_mib')} MiB")
    except Exception as e:
        print(f"SERVER NOT READY: {e}")
        sys.exit(1)
    print()

    bench_short_chat()
    bench_streaming()
    bench_tool_calling()
    bench_multi_turn_tool()
    bench_long_context()
    bench_rapid_fire()
    bench_long_generation()
    bench_concurrent()
    bench_cold_start()

    print()
    print("=" * 80)
    passed = sum(1 for _, r, _ in RESULTS if r.get("ok"))
    total = len(RESULTS)
    print(f"RESULT: {passed}/{total} passed")
    for name, r, extra in RESULTS:
        mark = "✓" if r.get("ok") else "✗"
        print(f"  {mark} {name} {extra}")

if __name__ == "__main__":
    main()
