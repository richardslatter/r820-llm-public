#!/usr/bin/env python3
"""draftbench.py URL LABEL [seeds]: decode speed at temperature 1.0 with thinking on, three kinds of agent output over
one cached ~16k-token code context. Prints tok/s, tokens per round and ms per round."""
import json, os, sys, time, urllib.request
url, label = sys.argv[1].rstrip("/"), sys.argv[2]; seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 2
def post(body):
    return json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=7200))
text = open(os.path.expanduser("~/src/ik_llama.cpp/examples/server/server-context.cpp"), errors="replace").read()[60000:108000]
S = {"type": "string"}
tools = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": p, "required": list(p)}}} for n, d, p in (
    ("bash", "Run a shell command in the workspace and return its output.", {"command": S}),
    ("read_file", "Read a file.", {"path": S}),
    ("edit_file", "Replace old_text, which must be unique in the file, with new_text.", {"path": S, "old_text": S, "new_text": S}))]
base = [{"role": "system", "content": "You are a coding agent working in a C++ repository. Use the tools to read, search and edit files. Be concise and correct. " * 6},
        {"role": "user", "content": "Read examples/server/server-context.cpp, then wait for my instructions."},
        {"role": "assistant", "content": "", "reasoning_content": "I should read the file first.", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"examples/server/server-context.cpp\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": text},
        {"role": "assistant", "content": "I have read it. What should I do?", "reasoning_content": "Wait for instructions."}]
asks = {"review": "Find the most likely bug in how a slot's cached prompt is reused. Explain your reasoning step by step.",
        "write": "Write a new C++ function that prints a one-line summary of every slot (id, state, n_past, cached tokens), and show where to call it.",
        "edit": "Use edit_file to add a debug log line at the start of each function that loads or applies a checkpoint."}
def ask(q, seed, n):
    return post({"messages": base + [{"role": "user", "content": q}], "tools": tools, "max_tokens": n, "temperature": 1.0, "seed": seed, "chat_template_kwargs": {"enable_thinking": True}})
t0 = time.time(); t = ask(asks["review"], 1, 8)["timings"]; print(f"{label}: read {t['prompt_n']} tokens in {t['prompt_ms']/1e3:.1f} s", flush=True)
tot = [0, 0.0, 0, 0]
for k, q in asks.items():
    s = [0, 0.0, 0, 0]
    for seed in range(11, 11 + seeds):
        r = ask(q, seed, 400); t = r["timings"]
        for i, v in enumerate((t["predicted_n"], t["predicted_ms"], t.get("draft_n") or 0, t.get("draft_n_accepted") or 0)): s[i] += v; tot[i] += v
    print(f"{label}: {k:7} {s[0]/s[1]*1e3:6.2f} tok/s  {s[0]/max(1, s[0]-s[3]):.2f} tok/round  {s[1]/max(1, s[0]-s[3]):6.1f} ms/round  drafted {s[2]} accepted {s[3]}", flush=True)
n, ms, d, a = tot
print(f"{label}: ALL     {n/ms*1e3:6.2f} tok/s  {n/max(1, n-a):.2f} tok/round  {ms/max(1, n-a):6.1f} ms/round  drafted {d} accepted {a}", flush=True)
