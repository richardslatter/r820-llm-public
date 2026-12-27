"""API features on the real engine, short generations. api.py URL"""
import base64, json, re, struct, sys, time, urllib.request, urllib.error, zlib
u = sys.argv[-1]; bad = 0
def req(p, b=None, raw=False):
    r = urllib.request.Request(u + p, None if b is None else json.dumps(b).encode(), {"Content-Type": "application/json"})
    try: d = urllib.request.urlopen(r, timeout=80).read(); return 200, (d.decode() if raw else json.loads(d))
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read() or b"{}")
def check(what, ok, got=""):
    global bad; bad += not ok; print(("ok   " if ok else "FAIL ") + what, "" if ok else repr(got)[:300], flush=True)
off = {"chat_template_kwargs": {"enable_thinking": False}}
def chat(t, **k): c, r = req("/v1/chat/completions", dict({"messages": [{"role": "user", "content": t}], "max_tokens": 60, "temperature": 0}, **off, **k)); return r["choices"][0] if c == 200 else {"message": {"content": str(r)}, "finish_reason": c}
x = chat("Name three colours as JSON.", response_format={"type": "json_schema", "json_schema": {"name": "c", "schema": {"type": "object", "properties": {"colours": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3}, "count": {"type": "integer"}}, "required": ["colours", "count"], "additionalProperties": False}}})
try: j = json.loads(x["message"]["content"]); check("json_schema", len(j["colours"]) == 3 and isinstance(j["count"], int), x)
except Exception as e: check("json_schema", False, x)
x = chat("Is the sky blue? Answer.", grammar='root ::= "yes" | "no"'); check("grammar", x["message"]["content"] in ("yes", "no"), x)
x = chat("Count from 1 to 10 separated by spaces.", stop=[" 5"]); check("stop string", x["message"]["content"].strip().endswith("4") and x["finish_reason"] == "stop", x)
x = chat("Write a long story.", max_tokens=9); check("length", x["finish_reason"] == "length", x)
x = chat("Say hi.", logprobs=True, top_logprobs=3, max_tokens=3); lp = x.get("logprobs") or {}; check("logprobs", len(lp.get("content", [])) >= 1 and len(lp["content"][0]["top_logprobs"]) == 3 and lp["content"][0]["logprob"] <= 0, x)
for name, k in {"top_k 1 = greedy": dict(temperature=1.0, top_k=1), "top_p": dict(temperature=0.8, top_p=0.9, seed=4), "min_p + penalties": dict(temperature=0.7, min_p=0.05, repeat_penalty=1.1, presence_penalty=0.2, seed=4), "mirostat 2": dict(mirostat=2, temperature=0.8, seed=4), "dry": dict(dry_multiplier=0.5, temperature=0.7, seed=4)}.items():
    x = chat("What is the capital of Japan? One word.", max_tokens=8, **k); check("sampler " + name, "Tokyo" in x["message"]["content"], x)
a = [chat("Invent a name for a cat. Just the name.", temperature=1.0, seed=s, max_tokens=8)["message"]["content"] for s in (1, 1, 2)]; check("same seed, same text", a[0] == a[1], a)
c, r = req("/completion", {"prompt": "1, 2, 3, 4,", "n_predict": 6, "temperature": 0, "n_probs": 2}); check("/completion", c == 200 and "5" in r["content"] and "completion_probabilities" in r, r)
c, r = req("/v1/completions", {"prompt": "A, B, C, D,", "max_tokens": 5, "temperature": 0}); check("/v1/completions", c == 200 and "E" in r["choices"][0]["text"], r)
c, r = req("/v1/messages", {"model": "x", "max_tokens": 20, "messages": [{"role": "user", "content": "Say exactly: pong"}], "temperature": 0, **off}); check("/v1/messages", c == 200 and "pong" in json.dumps(r["content"]), r)
c, r = req("/v1/responses", {"model": "x", "max_output_tokens": 20, "input": "Say exactly: pong", "temperature": 0, **off}); check("/v1/responses", c == 200 and "pong" in json.dumps(r["output"]), r)
c, s = req("/v1/chat/completions", dict({"messages": [{"role": "user", "content": "Count: 1 2 3"}], "max_tokens": 30, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}, **off), raw=True)
ev = [json.loads(l[6:]) for l in s.splitlines() if l.startswith("data: {")]; check("stream", s.rstrip().endswith("data: [DONE]") and ev[0]["choices"][0]["delta"].get("role") == "assistant" and "usage" in ev[-1] and any(e["choices"] and e["choices"][0]["finish_reason"] for e in ev), s[-300:])
S = {"type": "string"}; tools = [{"type": "function", "function": {"name": "write_file", "description": "Write a file", "parameters": {"type": "object", "properties": {"path": S, "content": S, "mode": {"type": "integer"}}, "required": ["path", "content"]}}}]
c, r = req("/v1/chat/completions", dict({"messages": [{"role": "user", "content": "Write a two-line shell script that prints hello to /tmp/a.sh with mode 493. Use the tool."}], "tools": tools, "max_tokens": 120, "temperature": 1.0, "seed": 9}, **off))
try: t = r["choices"][0]["message"]["tool_calls"][0]["function"]; g = json.loads(t["arguments"]); check("tool call with several types", t["name"] == "write_file" and g["path"] == "/tmp/a.sh" and "hello" in g["content"] and g.get("mode", 493) == 493, r)
except Exception: check("tool call with several types", False, r)
c, r = req("/v1/chat/completions", dict({"messages": [{"role": "user", "content": "hello"}], "tools": tools, "tool_choice": "required", "max_tokens": 80, "temperature": 0}, **off)); check("tool_choice required", c == 200 and r["choices"][0]["message"].get("tool_calls"), r)
def events(p, b): # of a stream: the data objects
    c, s = req(p, dict(b, stream=True), raw=True); return [json.loads(l[6:]) for l in s.splitlines() if l.startswith("data: {")]
ask = "Write the word hello to /tmp/b.txt. Use the tool."
ev = events("/v1/chat/completions", dict({"messages": [{"role": "user", "content": ask}], "tools": tools, "max_tokens": 120, "temperature": 0}, **off))
d = [t["function"] for e in ev if e["choices"] for t in e["choices"][0]["delta"].get("tool_calls") or []]; g = "".join(x.get("arguments") or "" for x in d)
try: check("streamed tool call", d[0]["name"] == "write_file" and json.loads(g)["path"] == "/tmp/b.txt" and len(d) > 2 and any(e["choices"][0]["finish_reason"] == "tool_calls" for e in ev if e["choices"]), ev[-3:])
except Exception: check("streamed tool call", False, ev)
at = [{"name": "write_file", "description": "Write a file", "input_schema": tools[0]["function"]["parameters"]}]; am = [{"role": "user", "content": ask}]
c, r = req("/v1/messages", {"model": "x", "max_tokens": 120, "messages": am, "tools": at, "temperature": 0, **off}); u1 = [b for b in r.get("content", []) if b["type"] == "tool_use"]
check("messages: tool_use", c == 200 and r["stop_reason"] == "tool_use" and u1 and u1[0]["input"]["path"] == "/tmp/b.txt", r)
if u1:
    c, r = req("/v1/messages", {"model": "x", "max_tokens": 60, "messages": am + [{"role": "assistant", "content": r["content"]}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": u1[0]["id"], "content": "error: disk full"}]}], "tools": at, "temperature": 0, **off})
    check("messages: tool_result", c == 200 and re.search("full|space", json.dumps(r["content"])), r)
ev = events("/v1/messages", {"model": "x", "max_tokens": 20, "messages": [{"role": "user", "content": "Say exactly: pong"}], "temperature": 0, **off}); k = [e["type"] for e in ev]
check("messages: stream", k[0] == "message_start" and k[-1] == "message_stop" and "pong" in "".join(e["delta"].get("text", "") for e in ev if e["type"] == "content_block_delta"), k)
ev = events("/v1/responses", {"model": "x", "max_output_tokens": 20, "input": "Say exactly: pong", "temperature": 0, **off}); k = [e["type"] for e in ev]
check("responses: stream", k[0] == "response.created" and k[-1] == "response.completed" and "pong" in "".join(e["delta"] for e in ev if e["type"] == "response.output_text.delta"), k)
c, r = req("/infill", {"input_prefix": "def add(a, b):\n    return ", "input_suffix": "\n\nprint(add(1, 2))\n", "n_predict": 12, "temperature": 0}); check("infill", c == 200 and "a + b" in r["content"], r)
c, r = req("/v1/models"); check("models", c == 200 and r["data"][0]["id"].startswith("deepseek"), r)
c, r = req("/props"); check("props", c == 200 and "chat_template" in r and r["default_generation_settings"]["n_ctx"] > 0, str(r)[:200])
n = req("/tokenize", {"content": "hello world"})[1]["tokens"]; check("tokenize round trip", req("/detokenize", {"tokens": n})[1]["content"] == "hello world", n)
c, r = req("/slots/0?action=save", {"filename": "t1.bin"}); check("slot save", c == 200 and r.get("n_saved", 0) > 0, r); k = r.get("n_saved")
c, r = req("/slots/0?action=erase", {}); check("slot erase", c == 200, r)
c, r = req("/slots/0?action=restore", {"filename": "t1.bin"}); check("slot restore", c == 200 and r.get("n_restored") == k, r)
def png(w, h, f): # f(x, y) -> (r, g, b)
    d = b"".join(b"\0" + bytes(v for x in range(w) for v in f(x, y)) for y in range(h)); k = lambda t, b: struct.pack(">I", len(b)) + t + b + struct.pack(">I", zlib.crc32(t + b))
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + k(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + k(b"IDAT", zlib.compress(d)) + k(b"IEND", b"")).decode()
if req("/props")[1]["modalities"]["vision"]:
    C = {"red": (220, 20, 20), "blue": (20, 40, 220), "green": (20, 160, 40), "yellow": (240, 220, 20)}
    two = lambda l, r: png(640, 480, lambda x, y: C[l if x < 320 else r]); A, B = two("red", "blue"), two("green", "yellow"); url = lambda p: {"type": "image_url", "image_url": {"url": "data:image/png;base64," + p}}
    q = "Which colour is on the left, which on the right? Two words."; T = lambda t: {"type": "text", "text": t}
    def see(parts, more=[]): c, r = req("/v1/chat/completions", dict({"messages": [{"role": "user", "content": parts}] + more, "max_tokens": 12, "temperature": 0}, **off)); return (r["choices"][0]["message"]["content"].lower(), r["usage"]) if c == 200 else (str(r), {})
    said = lambda t, *w: [t.find(x) for x in w] == sorted(t.find(x) for x in w) and all(x in t for x in w)
    x, n = see([url(A), T(q)]); check("image", said(x, "red", "blue"), x)
    y, m = see([url(B), T(q)]); check("another one of the same size", said(y, "green", "yellow") and m["prompt_tokens"] == n["prompt_tokens"], (y, m))
    y, m = see([url(A), T(q)], [{"role": "assistant", "content": x}, {"role": "user", "content": "And the left one again? One word."}]); check("next turn, the image is not read again", "red" in y and m["prompt_tokens_details"]["cached_tokens"] >= n["prompt_tokens"] - 20, (y, m))
    x, _ = see([T("First:"), url(B), T("Second:"), url(A), T("Name the left colour of the first picture, then the left colour of the second. Two words.")]); check("two images in order", said(x, "green", "red"), x)
    ma = [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": A}}, T(q)]}]; c, r = req("/v1/messages", {"model": "x", "max_tokens": 12, "messages": ma, "temperature": 0, **off}); check("messages: image", c == 200 and said(json.dumps(r["content"]).lower(), "red", "blue"), r)
    k = r.get("usage", {}); c, r = req("/v1/messages/count_tokens", {"model": "x", "messages": ma, **off}); check("messages: count_tokens with an image", c == 200 and r["input_tokens"] == k["input_tokens"] + k["cache_read_input_tokens"], (r, k))
    mt = [{"role": "user", "content": "Take a screenshot and tell me the left colour."}, {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "shot", "input": {}}]}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [T("done"), {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": B}}]}]}]
    c, r = req("/v1/messages", {"model": "x", "max_tokens": 40, "messages": mt, "tools": [{"name": "shot", "description": "Screenshot", "input_schema": {"type": "object", "properties": {}}}], "temperature": 0, **off}); check("messages: image in a tool result", c == 200 and "green" in json.dumps(r["content"]).lower(), r)
    c, r = req("/v1/responses", {"model": "x", "max_output_tokens": 12, "input": [{"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64," + A}, {"type": "input_text", "text": q}]}], "temperature": 0, **off}); check("responses: image", c == 200 and said(json.dumps(r["output"]).lower(), "red", "blue"), r)
    c, r = req("/slots/0?action=save", {"filename": "t2.bin"}); req("/slots/0?action=erase", {}); c2, r2 = req("/slots/0?action=restore", {"filename": "t2.bin"}); y, m = see([url(A), T(q)], [{"role": "assistant", "content": "Red, blue."}, {"role": "user", "content": "The right one? One word."}])
    check("a saved chat with an image", c == c2 == 200 and "blue" in y and m["prompt_tokens_details"]["cached_tokens"] >= n["prompt_tokens"] - 40, (r, r2, y, m))
    for what, u2 in {"no base64": "data:image/png;base64,@@@@", "no image": "data:image/png;base64,aGVsbG8gd29ybGQ=", "cut image": "data:image/png;base64," + A[:900], "a path": "/etc/passwd", "file URL": "file:///etc/passwd", "nobody there": "http://127.0.0.1:9/x.png"}.items():
        c, r = req("/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u2}}]}], "max_tokens": 2}); check("refused: " + what, c == 400 and "image" in r["error"]["message"], (c, r))
c, r = req("/v1/chat/completions", {"messages": "nope"}); check("bad request", c >= 400 and "error" in r, r)
c, r = req("/completion", {"prompt": [5] * 70000, "n_predict": 1}); check("too long a prompt is refused", c == 400 and r["error"].get("type") == "exceed_context_size_error", r)
t = time.time(); x = chat("Say ok.", max_tokens=4); check("and the next request runs at once", time.time() - t < 6 and x["message"]["content"], x)
c, m = req("/metrics", raw=True); check("metrics", c == 200 and "tokens" in m, m)
print("%d failed" % bad); sys.exit(bad)
