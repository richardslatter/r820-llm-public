#!/usr/bin/env python3
"""agentbench.py URL [max_ctx] [out.json]: a coding-agent session through the chat API: thinking on, temperature 1.0,
tools defined. One conversation grows by file reads of real sizes (small 430-token and 1.2k results, big ones to reach
each depth); after each the model writes up to 300 tokens. Prints the server's own timings per request."""
import json, os, sys, time, urllib.request, glob, random
url = sys.argv[1].rstrip("/"); top = int(sys.argv[2]) if len(sys.argv) > 2 else 100000; out = sys.argv[3] if len(sys.argv) > 3 else None
GEN = 300
def post(path, body):
    return json.load(urllib.request.urlopen(urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=7200))
src = []
for f in sorted(glob.glob(os.path.expanduser("~") + "/src/ik_llama.cpp/src/*.cpp") + glob.glob(os.path.expanduser("~") + "/src/ik_llama.cpp/examples/server/*.cpp")):
    src.append((f, open(f, errors="replace").read()))
text = "\n".join(t for _, t in src); pos = [200000]
def chunk(ntok):
    s = text[pos[0]:pos[0] + int(ntok * 3.2)]; pos[0] += len(s); return s
tool = lambda n, d, p, r: {"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": p, "required": r}}}
S = {"type": "string"}; I = {"type": "integer"}
tools = [tool("bash", "Run a shell command in the workspace and return its output.", {"command": S, "timeout_ms": I}, ["command"]),
         tool("read_file", "Read a file, optionally a line range.", {"path": S, "offset": I, "limit": I}, ["path"]),
         tool("edit_file", "Replace old_text, which must be unique in the file, with new_text.", {"path": S, "old_text": S, "new_text": S}, ["path", "old_text", "new_text"]),
         tool("grep", "Search file contents with a regular expression.", {"pattern": S, "path": S}, ["pattern"])]
msgs = [{"role": "system", "content": "You are a coding agent working in a C++ repository. Use the tools to read, search and edit files. Be concise and correct. " * 6},
        {"role": "user", "content": "Review the KV cache and the server's slot handling in this repository for bugs. Read the files you need, then explain in detail what you found, with code for each fix."}]
rows = []; n_call = [0]
def ask(label):
    t0 = time.time()
    r = post("/v1/chat/completions", {"messages": msgs, "tools": tools, "max_tokens": GEN, "temperature": 1.0, "seed": 7 + len(rows), "chat_template_kwargs": {"enable_thinking": True}})
    w = time.time() - t0; t = r["timings"]; u = r["usage"]; m = r["choices"][0]["message"]
    row = dict(label=label, ctx=u["prompt_tokens"], read=t["prompt_n"], read_s=round(t["prompt_ms"] / 1e3, 2), read_tps=round(t["prompt_per_second"], 1), wrote=t["predicted_n"],
               write_tps=round(t["predicted_per_second"], 2), draft=t.get("draft_n"), acc=t.get("draft_n_accepted"), wall=round(w, 1), finish=r["choices"][0]["finish_reason"])
    rows.append(row); print(json.dumps(row), flush=True)
    if out: json.dump(rows, open(out, "w"), indent=1)
    return m
def result(ntok, m):
    """the model's turn, its tool call (made up when it wrote none) and a tool result of about ntok tokens"""
    a = {"role": "assistant", "content": m.get("content") or "", "reasoning_content": m.get("reasoning_content") or ""}
    n_call[0] += 1; cid = f"call_{n_call[0]}"
    a["tool_calls"] = [{"id": cid, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/part_{n_call[0]}.cpp"})}}]
    msgs.append(a); msgs.append({"role": "tool", "tool_call_id": cid, "content": chunk(ntok)})
m = ask("first request")
for depth in (4000, 16000, 32000, 64000, 100000, 150000):
    if depth > top: break
    result(max(500, depth - rows[-1]["ctx"] - 1900), m); m = ask(f"big read to {depth // 1000}k")
    result(430, m); m = ask("small read (430)")
    result(1200, m); m = ask("medium read (1.2k)")
