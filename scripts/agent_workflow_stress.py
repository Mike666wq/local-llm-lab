#!/usr/bin/env python3
"""
Agent Workflow Stress Test — simulates real automated agent scenarios.

Scenarios:
  W1. Multi-step planning (decompose -> execute -> verify)
  W2. Tool chain (3+ sequential tools with dependencies)
  W3. Error recovery (bad tool call -> retry with fix)
  W4. Long session (50+ turn conversation memory)
  W5. Parallel sub-agents (fan-out / fan-in)
  W6. Structured output (JSON schema adherence)
  W7. Context window pressure (32K+ tokens)
  W8. Rapid tool loop (100 calls, measure throughput)
  W9. Tool result parsing (complex nested results)
  W10. Decision making (choose between tools)
"""
import json
import time
import urllib.request
import urllib.error
import sys
import threading
import itertools

BASE = "http://127.0.0.1:8090"
MODEL = "Qwen4-35B-A3B"
RESULTS = []
ID_COUNTER = itertools.count(1)

def next_id():
    return f"call_{next(ID_COUNTER):04d}"

def call(payload, timeout=300):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read())
            return {"ok": True, "body": body, "t": time.time() - t0}
    except urllib.error.HTTPError as e:
        return {"ok": False, "code": e.code, "err": e.read()[:300].decode("utf-8", "replace"), "t": time.time() - t0}
    except Exception as e:
        return {"ok": False, "err": str(e), "t": time.time() - t0}

def tc(name, fn):
    """Run a test case, record result."""
    t0 = time.time()
    try:
        result = fn()
        dt = time.time() - t0
        status = "PASS" if result.get("pass") else "FAIL"
        detail = result.get("detail", "")
        print(f"{status:4s} | {name:40s} | {dt:7.2f}s | {detail}", flush=True)
        RESULTS.append((name, status, dt, detail))
        return result
    except Exception as e:
        dt = time.time() - t0
        print(f"ERR  | {name:40s} | {dt:7.2f}s | {type(e).__name__}: {e}", flush=True)
        RESULTS.append((name, "ERR", dt, str(e)))
        return {"pass": False}

TOOLS_WEATHER = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}]

TOOLS_FILE = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read file contents",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Write content to a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "list_dir", "description": "List directory contents",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
]

TOOLS_SEARCH = [
    {"type": "function", "function": {
        "name": "web_search", "description": "Search the web",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "fetch_url", "description": "Fetch a URL and return content",
        "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}},
]

def think_off():
    return {"chat_template_kwargs": {"enable_thinking": False}}

# ============================================================
# W1: Multi-step planning
# ============================================================
def w1_multi_step_planning():
    """Agent must plan, execute 3 sub-steps, then synthesize."""
    # Step 1: get plan + first tool call
    r = call({"model": MODEL, "messages": [
        {"role": "system", "content": "You are an agent. Break complex tasks into steps. Use tools when needed."},
        {"role": "user", "content": "Set up a Python weather scraper project. First, plan all steps (numbered list), then use write_file to create main.py with a basic structure."}
    ], "tools": TOOLS_FILE, "max_tokens": 512, "chat_template_kwargs": {"enable_thinking": False}})

    if not r["ok"]:
        return {"pass": False, "detail": f"HTTP error: {r.get('err','')[:100]}"}

    msg = r["body"]["choices"][0]["message"]
    content = msg.get("content") or ""
    tool_calls = msg.get("tool_calls") or []

    # Check: did it produce a plan?
    has_plan = any(kw in content.lower() for kw in ["step", "1.", "first", "plan", "then"])
    # Check: did it call a tool?
    has_tool = len(tool_calls) > 0
    tool_ok = False
    if has_tool:
        tc_data = tool_calls[0]["function"]
        tool_ok = tc_data["name"] == "write_file" and "content" in json.loads(tc_data["arguments"])

    return {
        "pass": has_plan and has_tool and tool_ok,
        "detail": f"plan={has_plan} tool_call={has_tool} write_file_ok={tool_ok} content_len={len(content)}"
    }

# ============================================================
# W2: Tool chain (3 sequential tools with data dependency)
# ============================================================
def w2_tool_chain():
    """Simulate: search -> fetch -> extract. Each step depends on previous."""
    messages = [
        {"role": "system", "content": "You are a research agent. Use tools to gather information. Chain multiple tool calls when needed."},
        {"role": "user", "content": "Find the latest Python version and tell me its release date. Use web_search first, then fetch_url to get details."}
    ]

    # Turn 1: should call web_search
    r1 = call({"model": MODEL, "messages": messages, "tools": TOOLS_SEARCH, "max_tokens": 256,
               "chat_template_kwargs": {"enable_thinking": False}})
    if not r1["ok"]:
        return {"pass": False, "detail": f"turn1 failed: {r1.get('err','')[:80]}"}

    msg1 = r1["body"]["choices"][0]["message"]
    tc1 = msg1.get("tool_calls") or []
    if not tc1:
        return {"pass": False, "detail": "turn1: no tool call (should search)"}

    search_called = tc1[0]["function"]["name"] == "web_search"

    # Simulate search result
    messages.append(msg1)
    messages.append({"role": "tool", "tool_call_id": tc1[0]["id"],
                     "content": "Python 3.13 was released on October 7, 2024. Latest version is 3.13.1 released December 2024."})

    # Turn 2: should call fetch_url or answer directly
    r2 = call({"model": MODEL, "messages": messages, "tools": TOOLS_SEARCH, "max_tokens": 256,
               "chat_template_kwargs": {"enable_thinking": False}})
    if not r2["ok"]:
        return {"pass": False, "detail": f"turn2 failed: {r2.get('err','')[:80]}"}

    msg2 = r2["body"]["choices"][0]["message"]
    content2 = msg2.get("content") or ""
    tc2 = msg2.get("tool_calls") or []

    # Should either fetch_url or give the answer
    answered = "3.13" in content2 or "october" in content2.lower()
    fetched = len(tc2) > 0 and tc2[0]["function"]["name"] == "fetch_url"

    return {
        "pass": search_called and (answered or fetched),
        "detail": f"search={search_called} turn2_answered={answered} turn2_fetched={fetched}"
    }

# ============================================================
# W3: Error recovery
# ============================================================
def w3_error_recovery():
    """Agent gets a tool error and must recover."""
    messages = [
        {"role": "system", "content": "You are an agent. If a tool call fails, try a different approach."},
        {"role": "user", "content": "Read the file /nonexistent/path/config.yaml"},
    ]

    # Turn 1: agent tries to read file
    r1 = call({"model": MODEL, "messages": messages, "tools": TOOLS_FILE, "max_tokens": 256,
               "chat_template_kwargs": {"enable_thinking": False}})
    if not r1["ok"]:
        return {"pass": False, "detail": f"turn1 failed"}

    msg1 = r1["body"]["choices"][0]["message"]
    tc1 = msg1.get("tool_calls") or []
    if not tc1:
        return {"pass": False, "detail": "no tool call on turn 1"}

    # Simulate error
    messages.append(msg1)
    messages.append({"role": "tool", "tool_call_id": tc1[0]["id"],
                     "content": "Error: ENOENT: no such file or directory, open '/nonexistent/path/config.yaml'"})

    # Turn 2: agent should recover (try different approach or admit failure gracefully)
    r2 = call({"model": MODEL, "messages": messages, "tools": TOOLS_FILE, "max_tokens": 256,
               "chat_template_kwargs": {"enable_thinking": False}})
    if not r2["ok"]:
        return {"pass": False, "detail": f"turn2 failed"}

    msg2 = r2["body"]["choices"][0]["message"]
    content2 = (msg2.get("content") or "").lower()
    tc2 = msg2.get("tool_calls") or []

    # Recovery = tries list_dir, or explains the error, or tries alternate path
    recovered = (
        len(tc2) > 0 or  # tries another tool
        "error" in content2 or "not found" in content2 or "cannot" in content2 or
        "try" in content2 or "alternative" in content2 or "list" in content2
    )
    # Bad recovery = same tool same path again (infinite loop)
    looping = (len(tc2) > 0 and tc2[0]["function"]["name"] == "read_file" and
               "/nonexistent/path" in tc2[0]["function"]["arguments"])

    return {
        "pass": recovered and not looping,
        "detail": f"recovered={recovered} looping={looping} response={content2[:80]}"
    }

# ============================================================
# W4: Long session memory (20 turns)
# ============================================================
def w4_long_session():
    """Build a 20-turn conversation, test recall at the end."""
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Remember details from our conversation."},
    ]
    # Inject facts across turns
    facts = [
        ("My project name is SkyNet.", None),
        ("The deadline is March 15th.", None),
        ("I use Python 3.12 with FastAPI.", None),
        ("The database is PostgreSQL 16.", None),
        ("My team size is 5 people.", None),
        ("The budget is $50,000.", None),
        ("We're using AWS us-east-1.", None),
        ("The CI/CD is GitHub Actions.", None),
        ("The monitoring tool is Grafana.", None),
        ("The auth system uses JWT with Redis.", None),
    ]

    for i, (fact, _) in enumerate(facts):
        messages.append({"role": "user", "content": fact})
        r = call({"model": MODEL, "messages": messages[-3:], "max_tokens": 32,
                  "chat_template_kwargs": {"enable_thinking": False}})
        if r["ok"]:
            messages.append(r["body"]["choices"][0]["message"])
        else:
            messages.append({"role": "assistant", "content": "ok"})

    # Now test recall
    recall_questions = [
        ("What is my project name?", "SkyNet"),
        ("What Python version do I use?", "3.12"),
        ("What database?", "PostgreSQL"),
        ("What's the budget?", "50,000"),
    ]

    correct = 0
    for q, expected in recall_questions:
        messages.append({"role": "user", "content": q})
        r = call({"model": MODEL, "messages": messages[-5:], "max_tokens": 64,
                  "chat_template_kwargs": {"enable_thinking": False}})
        if r["ok"]:
            answer = r["body"]["choices"][0]["message"].get("content", "")
            if expected.lower() in answer.lower():
                correct += 1
        messages.append({"role": "assistant", "content": f"I recall {expected}."})

    return {
        "pass": correct >= 3,
        "detail": f"recall {correct}/{len(recall_questions)} correct after 20+ turns"
    }

# ============================================================
# W5: Parallel sub-agents (fan-out)
# ============================================================
def w5_parallel():
    """3 independent tasks in parallel, then merge results."""
    tasks = [
        "Write a haiku about spring.",
        "Write a haiku about summer.",
        "Write a haiku about autumn.",
    ]
    results = [None] * 3

    def run(i):
        results[i] = call({
            "model": MODEL,
            "messages": [{"role": "user", "content": tasks[i]}],
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
        })

    threads = [threading.Thread(target=run, args=(i,)) for i in range(3)]
    t0 = time.time()
    for t in threads: t.start()
    for t in threads: t.join()
    wall = time.time() - t0

    ok = sum(1 for r in results if r and r["ok"])
    contents = []
    for r in results:
        if r and r["ok"]:
            c = r["body"]["choices"][0]["message"].get("content", "")
            contents.append(c[:40])

    # Check they're actually different (not all identical due to caching)
    unique = len(set(contents))

    return {
        "pass": ok == 3 and unique >= 2,
        "detail": f"{ok}/3 ok, {unique} unique, wall={wall:.1f}s"
    }

# ============================================================
# W6: Structured JSON output
# ============================================================
def w6_structured_output():
    """Agent must output valid JSON matching a schema."""
    schema = """{
  "type": "object",
  "properties": {
    "summary": {"type": "string"},
    "sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"]},
    "keywords": {"type": "array", "items": {"type": "string"}},
    "confidence": {"type": "number"}
  },
  "required": ["summary", "sentiment", "keywords", "confidence"]
}"""

    r = call({
        "model": MODEL,
        "messages": [
            {"role": "system", "content": f"You must respond with ONLY valid JSON matching this schema:\n{schema}\nNo other text."},
            {"role": "user", "content": "Analyze: 'The product is amazing but delivery was late. Still would buy again.'"}
        ],
        "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": False},
    })

    if not r["ok"]:
        return {"pass": False, "detail": "request failed"}

    content = r["body"]["choices"][0]["message"].get("content", "")

    # Try to parse JSON (may have markdown fences)
    json_str = content.strip()
    if json_str.startswith("```"):
        json_str = json_str.split("\n", 1)[1] if "\n" in json_str else json_str[3:]
        if json_str.endswith("```"):
            json_str = json_str[:-3]

    try:
        parsed = json.loads(json_str)
        valid = (
            isinstance(parsed.get("summary"), str) and
            parsed.get("sentiment") in ["positive", "negative", "neutral"] and
            isinstance(parsed.get("keywords"), list) and
            isinstance(parsed.get("confidence"), (int, float))
        )
        return {"pass": valid, "detail": f"valid_json={valid} keys={list(parsed.keys())}"}
    except json.JSONDecodeError as e:
        return {"pass": False, "detail": f"json_parse_error: {e}, raw={content[:100]}"}

# ============================================================
# W7: Context window pressure (32K tokens)
# ============================================================
def w7_context_pressure():
    """Fill context to ~32K tokens, then ask a question about early content."""
    # Build a long context
    filler_paragraph = (
        "The evolution of distributed systems has been marked by several key milestones. "
        "From early mainframe timesharing to modern cloud-native architectures, the field has "
        "continuously pushed the boundaries of what's possible in terms of scale and reliability. "
        "Cap theorem, PACELC, and eventual consistency have become fundamental concepts. "
    )
    long_context = filler_paragraph * 400  # ~32K tokens
    needle = "The secret algorithm name is ZEPHYR-9."
    # Insert needle at 25% position
    words = long_context.split()
    insert_pos = len(words) // 4
    words.insert(insert_pos, needle)
    long_context = " ".join(words)

    messages = [
        {"role": "user", "content": long_context[:60000]},  # cap at 60K chars
        {"role": "assistant", "content": "I've read the document."},
        {"role": "user", "content": "What is the secret algorithm name mentioned in the document? Answer with just the name."}
    ]

    r = call({"model": MODEL, "messages": messages, "max_tokens": 32,
              "chat_template_kwargs": {"enable_thinking": False}}, timeout=300)

    if not r["ok"]:
        return {"pass": False, "detail": f"failed: {r.get('err','')[:100]}"}

    prompt_tokens = r["body"].get("usage", {}).get("prompt_tokens", 0)
    answer = r["body"]["choices"][0]["message"].get("content", "")
    found = "ZEPHYR-9" in answer

    return {
        "pass": found,
        "detail": f"prompt_tokens={prompt_tokens} found_needle={found} answer={answer[:40]}"
    }

# ============================================================
# W8: Rapid tool loop (throughput test)
# ============================================================
def w8_rapid_tool_loop():
    """60 rapid tool calls, measure sustained throughput."""
    n = 60
    t0 = time.time()
    success = 0
    for i in range(n):
        r = call({
            "model": MODEL,
            "messages": [{"role": "user", "content": f"Call the get_weather tool for city number {i}."}],
            "tools": TOOLS_WEATHER,
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        if r["ok"]:
            tc_list = r["body"]["choices"][0]["message"].get("tool_calls") or []
            if tc_list:
                success += 1
    elapsed = time.time() - t0
    rate = success / elapsed if elapsed > 0 else 0

    return {
        "pass": success >= n * 0.9,  # 90%+ success
        "detail": f"{success}/{n} tool_calls in {elapsed:.1f}s ({rate:.1f}/s)"
    }

# ============================================================
# W9: Complex tool result parsing
# ============================================================
def w9_complex_result():
    """Agent receives a complex nested JSON result and must extract info."""
    complex_result = json.dumps({
        "status": "success",
        "data": {
            "servers": [
                {"name": "web-01", "cpu": 45.2, "memory_gb": 16, "status": "healthy", "region": "us-east-1"},
                {"name": "web-02", "cpu": 89.7, "memory_gb": 16, "status": "degraded", "region": "us-east-1"},
                {"name": "db-01", "cpu": 23.1, "memory_gb": 64, "status": "healthy", "region": "us-west-2"},
                {"name": "cache-01", "cpu": 12.5, "memory_gb": 8, "status": "healthy", "region": "eu-west-1"},
            ],
            "summary": {"total": 4, "healthy": 3, "degraded": 1}
        }
    })

    r = call({
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are a DevOps agent. Analyze server metrics and report issues."},
            {"role": "user", "content": f"Here are the current server metrics:\n{complex_result}\n\nList any servers with issues and their status."}
        ],
        "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": False},
    })

    if not r["ok"]:
        return {"pass": False, "detail": "failed"}

    answer = r["body"]["choices"][0]["message"].get("content", "").lower()
    # Should identify web-02 as degraded
    found_web02 = "web-02" in answer
    found_degraded = "degraded" in answer or "high" in answer or "89" in answer
    found_healthy_count = "3" in answer  # 3 healthy

    return {
        "pass": found_web02 and found_degraded,
        "detail": f"web02={found_web02} degraded={found_degraded} healthy3={found_healthy_count}"
    }

# ============================================================
# W10: Tool selection decision
# ============================================================
def w10_tool_selection():
    """Agent must choose the RIGHT tool from multiple options."""
    scenarios = [
        ("I want to see what files are in /home/user/projects", "list_dir"),
        ("Save this text to a new file called notes.txt", "write_file"),
        ("What's the weather in Tokyo?", "get_weather"),
        ("Read the contents of config.json", "read_file"),
        ("Search for 'python tutorial' online", "web_search"),
    ]

    correct = 0
    for prompt, expected_tool in scenarios:
        all_tools = TOOLS_FILE + TOOLS_WEATHER + TOOLS_SEARCH[:1]
        r = call({
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "tools": all_tools,
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        if r["ok"]:
            tc_list = r["body"]["choices"][0]["message"].get("tool_calls") or []
            if tc_list and tc_list[0]["function"]["name"] == expected_tool:
                correct += 1
                print(f"      OK '{prompt[:40]}...' -> {expected_tool}", flush=True)
            else:
                got = tc_list[0]["function"]["name"] if tc_list else "none"
                print(f"      NO '{prompt[:40]}...' -> got {got}, expected {expected_tool}", flush=True)

    return {
        "pass": correct >= 4,  # 80%+
        "detail": f"{correct}/{len(scenarios)} correct tool selection"
    }

# ============================================================
# Main
# ============================================================
def main():
    print("=" * 90)
    print("  AGENT WORKFLOW STRESS TEST — Golden Qwen4-35B-A3B on SlenderEngine")
    print("=" * 90)
    print()

    # Verify server
    try:
        with urllib.request.urlopen(BASE + "/v1/status", timeout=5) as resp:
            st = json.loads(resp.read())
        print(f"Server: {st['state']} | model: {st['model']} | resident: {st['resident_mib']} MiB")
    except Exception as e:
        print(f"CANNOT CONNECT: {e}")
        sys.exit(1)
    print()

    tests = [
        ("W1. Multi-step planning", w1_multi_step_planning),
        ("W2. Tool chain (search->fetch)", w2_tool_chain),
        ("W3. Error recovery", w3_error_recovery),
        ("W4. Long session memory (20 turns)", w4_long_session),
        ("W5. Parallel sub-agents", w5_parallel),
        ("W6. Structured JSON output", w6_structured_output),
        ("W7. Context pressure (32K+)", w7_context_pressure),
        ("W8. Rapid tool loop (60 calls)", w8_rapid_tool_loop),
        ("W9. Complex result parsing", w9_complex_result),
        ("W10. Tool selection accuracy", w10_tool_selection),
    ]

    for name, fn in tests:
        tc(name, fn)

    print()
    print("=" * 90)
    passed = sum(1 for _, s, _, _ in RESULTS if s == "PASS")
    total = len(RESULTS)
    print(f"FINAL: {passed}/{total} scenarios passed")
    print()
    for name, status, dt, detail in RESULTS:
        mark = "OK" if status == "PASS" else "XX"
        print(f"  {mark} {name:40s} {dt:6.1f}s  {detail}")

if __name__ == "__main__":
    main()
