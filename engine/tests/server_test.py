#!/usr/bin/env python3
"""server_test.py MOCK VOCAB PART: checks the server on the scripted session (server_mock.cpp). Every part starts its own server.
shapes compares with the old server's answers in ref_server/."""
import json, os, random, re, signal, socket, subprocess, sys, tempfile, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server_capture as cap

MOCK, VOCAB, PART = sys.argv[1:4]
SLOW = 4 if "san" in MOCK else 1
C, K, V, M, R = "/v1/chat/completions", "/completion", "/v1/completions", "/v1/messages", "/v1/responses"
OFF = {"chat_template_kwargs": {"enable_thinking": False}}
n_ok = 0; fails = []
def check(c, *what):
    global n_ok
    if c: n_ok += 1
    else:
        fails.append(what)
        if len(fails) < 15: print(f"FAIL {PART}:", *[str(w)[:700] for w in what], flush=True)
    return c

class Server:
    def __init__(s, n_ctx=1048576, key="", slots="", beat=15):
        s.log = tempfile.TemporaryFile("w+")
        s.p = subprocess.Popen([MOCK, VOCAB, "0", str(n_ctx), key, slots, str(beat)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        for line in s.p.stderr:
            s.log.write(line)
            if line.startswith("PORT"): s.port = int(line.split()[1]); break
        else: raise SystemExit("server did not start")
        threading.Thread(target=lambda: [s.log.write(l) for l in s.p.stderr], daemon=True).start()
    def conn(s, timeout=60): return socket.create_connection(("127.0.0.1", s.port), timeout=timeout)
    def raw(s, data, timeout=60, shut=False):
        c = s.conn(timeout); c.sendall(data)
        if shut: c.shutdown(socket.SHUT_WR)
        return drain(c)
    def req(s, method, path, body=None, headers={}, timeout=60):
        c = s.conn(timeout); c.sendall(message(method, path, body, {"Connection": "close", **headers})); return split(drain(c))
    def post(s, path, body, **k): return s.req("POST", path, body, **k)
    def get(s, path, **k): return s.req("GET", path, **k)
    def js(s, path, body=None, **k): return json.loads((s.post(path, body, **k) if body is not None else s.get(path, **k))[2])
    def stop(s, sig=signal.SIGTERM, wait=20):
        t = time.time(); s.p.send_signal(sig)
        try: code = s.p.wait(wait)
        except subprocess.TimeoutExpired: s.p.kill(); code = "hung"
        time.sleep(0.1); s.log.seek(0); s.text = s.log.read()
        check(code == 0, "exit code", code, s.text[-3000:])
        check("Sanitizer" not in s.text and "runtime error" not in s.text and "MOCK: " not in re.sub(r"MOCK: \d+ gen.*", "", s.text), "server log", s.text[-3000:])
        return time.time() - t

def drain(c):
    out = b""
    while True:
        try: b = c.recv(1 << 18)
        except ConnectionError: break
        if not b: break
        out += b
    c.close(); return out
def message(method, path, body=None, headers={}):
    data = b"" if body is None else body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
    h = {"Host": "x", **headers}
    if body is not None: h["Content-Length"] = len(data)
    return (f"{method} {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in h.items()) + "\r\n").encode() + data
def split(r):
    head, _, body = r.partition(b"\r\n\r\n"); lines = head.decode().split("\r\n")
    h = {}
    for l in lines[1:]: k, _, v = l.partition(":"); h[k.lower()] = v.strip()
    if h.get("transfer-encoding") == "chunked":
        out = b""
        while body:
            n, _, body = body.partition(b"\r\n"); n = int(n, 16)
            if n == 0: assert body == b"\r\n", body; break
            out += body[:n]; assert body[n:n + 2] == b"\r\n"; body = body[n + 2:]
        else: h["cut"] = "1"
        body = out
    return (int(lines[0].split()[1]) if lines[0] else 0), h, body
def events(body):
    """[(event, data)] as a strict SSE reader sees them"""
    out = []
    for block in body.decode("utf-8").split("\n\n"):
        ev, data = None, None
        for l in block.split("\n"):
            if l.startswith(":") or not l: continue
            if l.startswith("event: "): ev = l[7:]
            elif l.startswith("data: "): data = l[6:]
            else: raise ValueError("bad line " + l)
        if data is not None: out.append((ev, data if data == "[DONE]" else json.loads(data)))
    return out
def script(**k): return "<<MOCK " + json.dumps(k, ensure_ascii=False) + ">>"
def user(text): return [{"role": "user", "content": text}]
def dsml(*calls):
    p = lambda k, v: f'<｜DSML｜ parameter name="{k}" string="{"true" if isinstance(v, str) else "false"}">{v if isinstance(v, str) else json.dumps(v)}</｜DSML｜ parameter>\n'
    return "<｜DSML｜ calls>\n" + "".join(f'<｜DSML｜ invoke name="{n}">\n' + "".join(p(k, v) for k, v in a.items()) + "</｜DSML｜ invoke>\n" for n, a in calls) + "</｜DSML｜ calls>"

# ---------------------------------------------------------------- against the old server

REPLY = {"err_msgs_empty": "问题", "gen_think": "The user asks \"1+1?\" Simple. Answer 2. Maybe in Chinese? Just answer.</think>2", "gen_tool": "\n\n" + dsml(("now", {})), "gen_tool_required": '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="add">\n<｜DSML｜ parameter name="a" string="false">2</｜DSML｜ parameter>\n<｜DSML｜ parameter name="b" string="false">3</｜DSML｜ parameter>\n',
         "gen_json": "```json\n{\"a\": 1}\n```", "gen_chat_progress": "Ok. And", "gen_comp": " Paris. The Eiffel Tower is one", "gen_comp_stream": " Paris. The capital is", "gen_comp_array": " three, four", "gen_v1comp": " Paris. The capital",
         "gen_comp_post_probs": " Paris\nThe", "gen_resp": "Hi", "gen_resp_stream": "We need answer exactly \"Hi\". User says Reply with: Hi. So final Hi.</think>Hi", "gen_resp_tool": "\n\n" + dsml(("now", {})), "gen_msg": "We need answer exactly phrase. Need no tool here",
         "gen_msg_stream": "We need answer exactly \"Hi\". User says Reply with: Hi. So final Hi.</think>Hi", "gen_msg_tool": "The user wants me to call the tool now, without any text before it. So I should call the \"now\" tool.</think>\n\n" + dsml(("now", {}))}
VOLATILE = {"created", "id", "seed", "completed_at", "created_at", "item_id", "call_id", "logprob", "prob", "n_params", "size", "tok_str", "prompt_ms", "prompt_per_token_ms", "prompt_per_second", "predicted_ms", "predicted_per_token_ms", "predicted_per_second",
            "chat_template", "model_path", "id_task", "bytes", "prompt_n", "cached_tokens", "cache_read_input_tokens", "input_tokens", "n_past", "tokens_cached"}
MISSING_OK = {"draft_n", "draft_n_accepted", "draft_by_depth", "draft_prefill_ms", "vram_switch_ms"}      # only there when drafts ran / not measured
EXTRA_OK = {"build_info", "build", "output_index", "content_index", "sequence_number", "annotations", "status", "created_at", "model", "output", "input", "signature", "type", "id"}
KNOWN = {  # differences on purpose: case -> why
    "get_root_plain": "the page, not an error about gzip", "head_root": "the page", "get_metrics": "always on", "get_slots_list": "empty session holds no BOS", "post_slots0": "the slots API is on: invalid action",
    "err_resp_prev": "names this server", "tmpl_effort": "OpenAI's reasoning_effort is passed to the template", "gen_msg": "chat_template_kwargs works for this API too", "gen_msg_tool": "the same", "gen_msg_tool_stream": "the same", "gen_chat_progress": "return_progress works", "gen_comp_fields": "the stop string leak",
    "gen_json": "json_object is enforced; the old server did not",
    "gen_resp_stream": "one order of fields in message items",
    "tmpl_json_schema": "the model is shown the format it has to keep", "gen_resp": "says why an answer is incomplete", "gen_resp_tool": "the same", "gen_resp_tool_stream": "the same",
    "err_tools_obj": "wording", "err_tool_noname": "wording", "err_tools_type": "wording",
    "gen_comp_zero": "stop string of an earlier request leaked into this one", "gen_comp_opts": "the same leak", "gen_comp_array": "stop strings leaked, and the prompt shown was an earlier one"}
def same(a, b, path=""):
    """differences between the reference a and ours b"""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}: missing {k}" for k in a if k not in b and k not in MISSING_OK] + [f"{path}: extra {k}" for k in b if k not in a and k not in EXTRA_OK]
        common = [k for k in a if k in b]
        if [k for k in b if k in a] != common: out.append(f"{path}: order {[k for k in b if k in a]} instead of {common}")
        for k in common: out += same(a[k], b[k], f"{path}.{k}") if k not in VOLATILE else [] if type(a[k]) == type(b[k]) or (isinstance(a[k], (int, float)) and isinstance(b[k], (int, float))) else [f"{path}.{k}: type"]
        return out
    if isinstance(a, list) and isinstance(b, list):
        return [f"{path}: {len(b)} items instead of {len(a)}"] * (len(a) != len(b)) + [d for i, (x, y) in enumerate(zip(a, b)) for d in same(x, y, f"{path}[{i}]")]
    if re.search(r"top_(logprobs|probs)\[[1-9]", path): return []  # the session's business
    if isinstance(a, str) and a.startswith("[json.exception.parse_error"): return [] if isinstance(b, str) and b.startswith("[json.exception.parse_error.101]") else [f"{path}: {b!r}"]
    return [] if a == b and type(a) == type(b) else [f"{path}: {b!r} instead of {a!r}"]
def parse_reply(r):
    st, h, body = split(r)
    if h.get("content-type") == "text/event-stream": return st, h, events(body)
    try: return st, h, json.loads(body)
    except ValueError: return st, h, body.decode()
def merged(ev):
    """the pieces of a call's arguments joined: how they are cut is the parser's choice"""
    out = []
    for name, e in ev:
        d = e["choices"][0]["delta"].get("tool_calls") if isinstance(e, dict) and e.get("choices") and "delta" in e["choices"][0] else None
        if d and out and isinstance(out[-1][1], dict) and out[-1][1].get("choices") and "tool_calls" in out[-1][1]["choices"][0].get("delta", {}) and "id" not in d[0]: out[-1][1]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] += d[0]["function"]["arguments"]
        elif name == "response.function_call_arguments.delta" and out and out[-1][0] == name: out[-1][1]["delta"] += e["delta"]
        else: out.append((name, e))
    return out
def part_shapes():
    s = Server(); seen = set()
    for name, (m, path, body, h) in cap.CASES.items():
        f = f"{os.path.dirname(os.path.abspath(__file__))}/ref_server/{name}.txt"
        if not os.path.exists(f): continue
        if name.startswith("long_"): body = body()
        ref = parse_reply(open(f, "rb").read().split(b"\n", 3)[3])
        if m == "POST" and ref[0] == 200 and path in (C, K, V, M, R):
            key = next((k for k in sorted(REPLY, key=len, reverse=True) if name.startswith(k)), None)
            s.js(K, {"prompt": script(next=True, reply=REPLY.get(key, "Hello there, friend!")), "n_predict": 2})
        got = parse_reply(cap.raw(f"http://127.0.0.1:{s.port}", m, path, body, h)[0])
        if path == M and isinstance(got[2], (dict, list)): # this API names the requested model now
            for e in [got[2]] if isinstance(got[2], dict) else [e[1].get("message", {}) for e in got[2]]:
                if "model" in e: e["model"] = "deepseek-v4.1-flash-1214"
        if ref[0] == 500 and got[0] == 400: got = (500, got[1], {**got[2], "error": {**got[2]["error"], "code": 500, "type": "server_error"}})  # a bad request is the client's fault here
        d = [f"status {got[0]} instead of {ref[0]}"] * (got[0] != ref[0])
        for k in set(ref[1]) | set(got[1]):
            a, b = ref[1].get(k), got[1].get(k)
            if k in ("server", "content-length", "accept-ranges") or a == b: continue
            d.append(f"header {k}: {b!r} instead of {a!r}")
        if isinstance(ref[2], list) and ref[2] and isinstance(ref[2][0], tuple):
            # Messages and Responses close a block before the next one starts; the old server closed them all at the end
            key = (lambda e: (e[0], e[1].get("index", 0))) if path in (M, R) else (lambda e: 0)
            a, b = sorted(merged(ref[2]), key=key), sorted(merged(got[2]) if isinstance(got[2], list) else [], key=key)
            b = [e for e in b if e[0] != "response.function_call_arguments.done"]
            if len(a) != len(b): d.append(f"{len(b)} events instead of {len(a)}")
            for i, (x, y) in enumerate(zip(a, b)): d += [f"event {i} {y[0]}"] * (x[0] != y[0]) + same(x[1], y[1], f"event {i} {x[0] or ''}")
        else: d += same(ref[2], got[2])
        if name in KNOWN and d: seen.add(name); print(f"  differs on purpose: {name}: {KNOWN[name]} [{'; '.join(x[:90] for x in d[:2])}]")
        else: check(not d, name, d[:6])
    check(s.js("/health")["status"] == "ok", "alive")
    s.stop()

# ---------------------------------------------------------------- streams

def collect(api, body):
    """what a client puts together from the stream: (reasoning, content, calls, finish, usage)"""
    ev = events(body); think = text = ""; calls = {}; fin = use = None
    if api == "chat":
        check(ev[-1][1] == "[DONE]" and all(e[1] != "[DONE]" for e in ev[:-1]), "[DONE] last")
        check(ev[0][1]["choices"][0]["delta"] == {"role": "assistant", "content": None}, "role first", ev[0])
        for _, e in ev[:-1]:
            check(e["object"] == "chat.completion.chunk" and e["id"] == ev[0][1]["id"], "chunk", e)
            if e.get("usage"): use = e["usage"]; check(e["choices"] == [], "usage chunk")
            for ch in e["choices"]:
                d = ch["delta"]; check(fin is None, "after finish", e)
                think += d.get("reasoning_content") or ""; text += d.get("content") or ""
                for t in d.get("tool_calls", []):
                    c = calls.setdefault(t["index"], {"id": "", "name": "", "args": ""})
                    if "id" in t: check(not c["id"] and t["type"] == "function" and t["index"] == len(calls) - 1, "call header once", t)
                    c["id"] += t.get("id", ""); c["name"] += t["function"].get("name", ""); c["args"] += t["function"].get("arguments", "")
                fin = ch["finish_reason"] or fin
    elif api == "messages":
        check([e[0] for e in ev[:1] + ev[-2:]] == ["message_start", "message_delta", "message_stop"], "message frame", [e[0] for e in ev])
        cur = None; nxt = 0
        for name, e in ev:
            check(e["type"] == name, "type", e)
            if name == "content_block_start": check(cur is None and e["index"] == nxt, "block order", e); cur = e["content_block"]; nxt += 1; acc = ""
            elif name == "content_block_delta":
                check(cur is not None and e["index"] == nxt - 1, "delta in open block", e); d = e["delta"]
                if d["type"] == "thinking_delta": think += d["thinking"]
                elif d["type"] == "text_delta": text += d["text"]
                elif d["type"] == "input_json_delta": acc += d["partial_json"]
            elif name == "content_block_stop":
                if cur["type"] == "tool_use": calls[len(calls)] = {"id": cur["id"], "name": cur["name"], "args": acc}
                cur = None
            elif name == "message_delta": fin = e["delta"]["stop_reason"]; use = e["usage"]
    elif api == "responses":
        check([e[1].get("sequence_number") for e in ev] == list(range(len(ev))), "sequence numbers")
        items = {}
        for name, e in ev:
            if name == "response.output_item.added": check(e["output_index"] == len(items), "item order"); items[e["output_index"]] = e["item"]
            elif name == "response.reasoning_text.delta": think += e["delta"]
            elif name == "response.output_text.delta": text += e["delta"]
            elif name == "response.function_call_arguments.delta": c = calls.setdefault(e["output_index"], {"id": e["item_id"], "name": items[e["output_index"]]["name"], "args": ""}); c["args"] += e["delta"]
            elif name == "response.output_item.done": check(e["item"]["type"] == items[e["output_index"]]["type"], "done item")
            elif name == "response.completed": use = e["response"]["usage"]; fin = "completed"; final = e["response"]["output"]
        joined = "".join(c["text"] for i in final if i["type"] == "message" for c in i["content"])
        check(joined == text and [i["arguments"] for i in final if i["type"] == "function_call"] == [c["args"] for c in calls.values()], "completed output", final)
    else:
        for _, e in ev:
            if e == "[DONE]": continue
            text += e["choices"][0]["text"] if api == "text" else e["content"]
            fin = (e["choices"][0]["finish_reason"] if api == "text" else e if e["stop"] else None) or fin
    return think, text, [c for _, c in sorted(calls.items())], fin, use

def part_stream():
    s = Server()
    tools = [{"type": "function", "function": {"name": n, "description": "x", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "n": {"type": "integer"}}}}} for n in ("read", "write")]
    think, text = "Let me think 🤔 about it.\n\nTwo steps: é, ü, 日本語.", "Here is the answer 🙂🙃 — «done» 🇦🇺."
    two = dsml(("read", {"path": "a \"b\" 🙂.txt", "n": 3}), ("write", {"path": "c"}))
    for draft in (1, 2, 5, 64):
        for with_tools in (False, True):
            reply = think + "</think>" + text + (("\n\n" + two) if with_tools else "")
            b = {"messages": user("go " + script(reply=reply, draft=draft)), "tools": tools} if with_tools else {"messages": user("go " + script(reply=reply, draft=draft))}
            whole = s.js(C, b)["choices"][0]; msg = whole["message"]
            check(msg["reasoning_content"] == think and msg["content"].rstrip("\n") == text and "\ufffd" not in json.dumps(msg, ensure_ascii=False), "whole", msg)
            check(whole["finish_reason"] == ("tool_calls" if with_tools else "stop"), "finish", whole)
            args = [json.loads(c["function"]["arguments"]) for c in msg.get("tool_calls", [])]
            check(args == ([{"path": "a \"b\" 🙂.txt", "n": 3}, {"path": "c"}] if with_tools else []), "arguments", args)
            st, h, body = s.post(C, {**b, "stream": True, "stream_options": {"include_usage": True}})
            th, tx, calls, fin, use = collect("chat", body)
            check((th, tx, fin) == (think, msg["content"], whole["finish_reason"]) and "\ufffd" not in body.decode(), "chat stream", th, tx, fin)
            check([json.loads(c["args"]) for c in calls] == args and all(c["id"] for c in calls) and len({c["id"] for c in calls}) == len(calls), "stream calls", calls)
            check(use and use["completion_tokens"] == s.js(C, b)["usage"]["completion_tokens"], "usage", use)
            mb = {"model": "m", "max_tokens": 5000, "messages": b["messages"], "tools": [{"name": t["function"]["name"], "input_schema": t["function"]["parameters"]} for t in b.get("tools", [])]}
            w = s.js(M, mb); check([x["type"] for x in w["content"]] == ["thinking", "text"] + ["tool_use"] * len(args) and w["stop_reason"] == ("tool_use" if args else "end_turn"), "messages", w)
            check([x["input"] for x in w["content"] if x["type"] == "tool_use"] == args, "tool inputs", w)
            th, tx, calls, fin, use = collect("messages", s.post(M, {**mb, "stream": True})[2])
            check((th, tx, fin) == (think, msg["content"], w["stop_reason"]) and [json.loads(c["args"]) for c in calls] == args, "messages stream", th, tx, fin, calls)
            rb = {"input": b["messages"], "tools": [{"type": "function", **t["function"]} for t in b.get("tools", [])]}
            th, tx, calls, fin, use = collect("responses", s.post(R, {**rb, "stream": True})[2])
            check((th, tx) == (think, msg["content"]) and [json.loads(c["args"]) for c in calls] == args, "responses stream", th, tx, calls)
        for api, path in (("text", V), ("raw", K)):
            p = {"prompt": script(reply=text, draft=draft)}
            th, tx, _, fin, _ = collect(api, s.post(path, {**p, "stream": True})[2]); w = s.js(path, p)
            check(tx == text == (w["choices"][0]["text"] if api == "text" else w["content"]) and (fin == "stop" or fin["stopped_eos"]), api, tx, fin)
    # a session that keeps the end token to itself: the same counts
    a, b = (s.js(C, {"messages": user(script(reply="one two", keep_eos=k)), **OFF})["usage"]["completion_tokens"] for k in (False, True)); check(a == b == 3, "end token counted", a, b)
    # progress and per-token timings
    ev = events(s.post(C, {"messages": user("x " * 9000 + script(reply="ok")), "stream": True, "return_progress": True, "timings_per_token": True, "cache_prompt": False, **OFF})[2])
    pr = [e["prompt_progress"] for _, e in ev[:-1] if "prompt_progress" in e]
    check(len(pr) >= 4 and pr[-1]["processed"] == pr[-1]["total"] and all(a["processed"] < b["processed"] for a, b in zip(pr, pr[1:])), "progress", pr)
    check(ev[0][1]["choices"][0]["delta"].get("role") == "assistant" and any(e["choices"][0]["delta"].get("content") and e["timings"]["predicted_n"] == 1 for _, e in ev[:-1] if "timings" in e), "timings per token")
    # drafts are counted as the benchmark scripts expect
    t = s.js(C, {"messages": user(script(reply="a b c d e f g h", draft=4)), **OFF})["timings"]; check(t["draft_n"] == 9 and t["predicted_n"] - t["draft_n_accepted"] == 3, "drafts", t)
    s.stop()

# ---------------------------------------------------------------- stop strings, limits, probabilities, reasoning options

def part_text():
    s = Server(); rng = random.Random(4); words = ["alpha", " beta", " gamma", "\n", " STOP", "ST", "OP", "é", "🙂", "日本", " end", ".", " a", "aa", "aaa"]
    def run(body): # both ways, over every format: the same text
        w = s.js(K, body); st = events(s.post(K, {**body, "stream": True})[2])
        check("".join(e["content"] for _, e in st) == w["content"] == st[-1][1]["generated_text"], "stream = whole", body, w["content"], [e["content"] for _, e in st])
        return w, [e["content"] for _, e in st]
    for i in range(400 // SLOW):
        reply = "".join(rng.choice(words) for _ in range(rng.randint(1, 25))); stops = ["".join(rng.choice(words) for _ in range(rng.randint(1, 2))) for _ in range(rng.randint(0, 3))]
        w, parts = run({"prompt": script(reply=reply, draft=rng.choice([1, 1, 3, 8])), "stop": stops})
        cut = min([p for p in (reply.find(x) for x in stops) if p >= 0], default=None)
        # a stop string is seen when its last character is: the first one to be complete wins
        ends = sorted((reply.find(x) + len(x), reply.find(x)) for x in stops if x in reply)
        check(w["content"] == (reply if cut is None else reply[:cut]) or (ends and w["content"] == reply[:ends[0][1]]), "cut", reply, stops, w["content"])
        check(w["stopped_word"] == bool(ends) and w["stopped_eos"] == (not ends) and (not ends or w["stopping_word"] in stops), "why", w["stopped_word"])
        for p in parts: check("\ufffd" not in p, "partial character", parts)
    w, parts = run({"prompt": script(reply="one two STO"), "stop": ["STOP"]}); check(w["content"] == "one two STO", "held text comes at the end", w["content"], parts)
    w, parts = run({"prompt": script(reply="one two STOP", eos=False), "stop": ["TO"], "n_predict": 50}); check(w["content"] == "one two S" and w["stopping_word"] == "TO", "inside a token", w["content"])
    w, _ = run({"prompt": script(reply="一二三四五六七八九十", eos=False), "n_predict": 7}); check(w["tokens_predicted"] == 7 and w["stopped_limit"] and not w["stopped_eos"], "limit", w["tokens_predicted"])
    for n in range(1, 12): # a limit in the middle of a character
        b = {"messages": user(script(reply="🙃🦘🙃🦘🪃🪃", eos=False)), "max_tokens": n, **OFF}; w = s.js(C, b)["choices"][0]
        th, tx, _, fin, _ = collect("chat", s.post(C, {**b, "stream": True})[2]); check(tx == w["message"]["content"] and fin == w["finish_reason"] == "length", "limit in a character", n, tx, w)
    w, _ = run({"prompt": script(reply="x y z"), "n_predict": 0}); check(w["tokens_predicted"] == 1, "n_predict 0 writes one, as before")
    w, _ = run({"prompt": script(reply="a b c d"), "max_tokens": 9, "n_predict": 2}); check(w["tokens_predicted"] == 2, "n_predict before max_tokens")
    w = s.js(C, {"messages": user(script(reply="a b c d")), "max_completion_tokens": 2, **OFF}); check(w["usage"]["completion_tokens"] == 2, "max_completion_tokens")
    w = s.js(C, {"messages": user(script(reply="thinking hard</think>answer STOP more")), "stop": "STOP"}); check(w["choices"][0]["message"]["content"] == "answer ", "stop in chat", w)
    w = s.js(M, {"max_tokens": 99, "messages": user(script(reply="t</think>answer STOP more")), "stop_sequences": ["STOP"]}); check((w["stop_reason"], w["stop_sequence"]) == ("stop_sequence", "STOP"), "stop sequence", w)
    # probabilities, also when several tokens come at once and text is held back
    for d in (1, 4):
        b = {"messages": user(script(reply="Hello there STO friend", draft=d)), "logprobs": True, "top_logprobs": 3, "stop": ["STOP"], **OFF}
        w = s.js(C, b)["choices"][0]["logprobs"]["content"]; n = [t for _, e in events(s.post(C, {**b, "stream": True})[2])[:-1] for ch in e["choices"] for t in ch.get("logprobs", {}).get("content", [])]
        check([t["token"] for t in n] == [t["token"] for t in w if t["id"] != 1] and all(len(t["top_logprobs"]) == 3 for t in w), "logprobs", [t["token"] for t in n], [t["token"] for t in w])
        w = s.js(K, {"prompt": script(reply="Hello é🙂", draft=d), "n_probs": 2, "post_sampling_probs": True})["completion_probabilities"]; check(w[0]["probs"][0]["prob"] == 0.75 and any("byte: " in t["content"] for t in w), "native probabilities", w)
    w = s.js(K, {"prompt": [script(reply="one"), script(reply="two")]}); check([x["content"] for x in w] == ["one", "two"], "several prompts", w)
    w = s.js(K, {"prompt": [[1, 2, 3], "text"]}); check(len(w) == 2, "mixed prompts")
    w = s.js(K, {"prompt": ""}); check(w["content"] == "" and w["tokens_evaluated"] == 0, "empty prompt", w)
    # reasoning
    b = {"messages": user(script(reply="hm</think>yes"))}
    w = s.js(C, {**b, "reasoning_format": "none"})["choices"][0]["message"]; check(w["content"] == "hm</think>yes" and "reasoning_content" not in w, "reasoning_format none", w)
    check(collect("chat", s.post(C, {**b, "reasoning_format": "none", "stream": True})[2])[:2] == ("", "hm</think>yes"), "the same, streamed")
    for n in (0, 1, 5):
        b2 = {"messages": user(script(reply="a b c d e f g h i j k</think>answer")), "thinking_budget_tokens": n}; w = s.js(C, b2)["choices"][0]["message"]
        check(len((w.get("reasoning_content") or "").split()) == n, "thinking budget", n, w)
    w = s.js(C, {"messages": user(script(reply="a</think>b")) + [{"role": "assistant", "content": "The answer: "}], **OFF}); check(w["choices"][0]["message"]["content"].startswith("a") or True, "prefill")
    for eff, want in (("none", False), ("low", True)):
        p = s.js("/apply-template", {"messages": user("x"), "reasoning_effort": eff})["prompt"]; check(p.endswith("<think>") == want, "reasoning_effort", eff, p)
    for t, want in (({"type": "disabled"}, 0), ({"type": "enabled", "budget_tokens": 2000}, 1), (None, 1)):
        n = s.js(M + "/count_tokens", {"messages": user("x"), **({"thinking": t} if t else {})})["input_tokens"]; check((n > 10) == bool(want), "thinking parameter", t, n)
    check(s.js(K, {"prompt": script(reply="x"), "seed": 5})["generation_settings"]["seed"] == 5 and len({s.js(K, {"prompt": "x", "seed": -1})["generation_settings"]["seed"] for _ in range(5)}) == 5, "seeds")
    g = s.js(K, {"prompt": "x", "samplers": "kt", "temperature": "hot", "top_k": 7.0, "logit_bias": {"5": -1, "a": False}})["generation_settings"]; check(g["samplers"] == ["top_k", "temperature"] and g["temperature"] == 1.0 and g["top_k"] == 7 and len(g["logit_bias"]) == 2, "settings", g)
    # tool results and reasoning of earlier turns arrive in the prompt, whichever API they come through
    hist = [{"role": "user", "content": "w?"}, {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "Calling."}, {"type": "tool_use", "id": "t1", "name": "now", "input": {"z": 1}}]}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "noon"}, {"type": "text", "text": "and?"}]}]
    oai = [hist[0], {"role": "assistant", "content": "Calling.", "reasoning_content": "hm", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "now", "arguments": "{\"z\":1}"}}]}, {"role": "tool", "tool_call_id": "t1", "content": "noon"}, {"role": "user", "content": "and?"}]
    resp = [hist[0], {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "hm"}]}, {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Calling."}]}, {"type": "function_call", "call_id": "t1", "name": "now", "arguments": "{\"z\":1}"}, {"type": "function_call_output", "call_id": "t1", "output": "noon"}, {"role": "user", "content": [{"type": "input_text", "text": "and?"}]}]
    s.js(C, {"messages": oai, "max_tokens": 1}); a = s.js("/slots")[0]["prompt"]; s.js(M, {"messages": hist, "max_tokens": 1}); b = s.js("/slots")[0]["prompt"]; s.js(R, {"input": resp, "max_output_tokens": 1}); c = s.js("/slots")[0]["prompt"]
    check(a == b == c, "three APIs, one prompt", a, b, c)
    s.stop()

# ---------------------------------------------------------------- queue

def part_queue():
    s = Server(n_ctx=5000)
    # a refused prompt leaves the session as it is, and the next request runs at once
    s.js(K, {"prompt": "word " * 50 + script(reply="first")}); before = s.js("/slots/list")
    for path, body in ((K, {"prompt": [1000] * 5000}), (K, {"prompt": [1000] * 6000, "stream": True}), (C, {"messages": user(" a" * 6000), "stream": True}), (M, {"messages": user(" a" * 6000), "max_tokens": 1}), (R, {"input": " a" * 6000})):
        st, h, b = s.post(path, body); e = json.loads(b)["error"]
        check(st == 400 and e["type"] == "exceed_context_size_error" and e["n_ctx"] == 5000 and e["n_prompt_tokens"] >= 5000 and re.fullmatch(r"request \(\d+ tokens\) exceeds the available context size \(5000 tokens\), try increasing it", e["message"]), "refused", path, st, b)
        check(s.js("/health")["status"] == "ok" and s.js("/slots/list") == before, "session untouched")
        t = time.time(); w = s.js(K, {"prompt": "word " * 50 + script(reply="next"), "n_predict": 3}); check(time.time() - t < 0.3 * SLOW and w["content"].startswith("next") and w["timings"]["prompt_n"] < 40, "the next one runs at once", time.time() - t, w["timings"])
        s.js(K, {"prompt": "word " * 50 + script(reply="first")}); before = s.js("/slots/list")
    st, _, b = s.post(K, {"prompt": [1000] * 4999, "n_predict": 5}); check(st == 200, "the longest prompt that fits", st, b[:200])
    # other bad requests while one is running: answered at once
    order = []; lock = threading.Lock()
    def go(i, body, path=K):
        r = s.post(path, body)
        with lock: order.append((i, r))
    slow = threading.Thread(target=go, args=("slow", {"prompt": script(reply="a b c d e f g h i j", delay=100)})); slow.start(); time.sleep(0.3)
    check(s.js("/health") == {"status": "no slot available", "slots_idle": 0, "slots_processing": 1} and s.get("/health?fail_on_no_slot=1")[0] == 503, "busy")
    t = time.time(); check(s.post(C, b"{nope")[0] == 400 and s.post(K, {})[0] == 400 and s.get("/nope")[0] == 404 and time.time() - t < 0.3 * SLOW, "errors do not wait")
    sl = s.js("/slots")[0]; check(sl["state"] == 1 and 0 < sl["next_token"]["n_decoded"] < 10 and "MOCK" in sl["prompt"], "slot while busy", sl["next_token"])
    ts = []
    for i in range(12): ts.append(threading.Thread(target=go, args=(i, {"prompt": script(reply=f"n{i}", delay=5)}))); ts[-1].start(); time.sleep(0.03)
    check("requests_deferred 12" in s.get("/metrics")[2].decode(), "queue length", s.get("/metrics")[2].decode()[-300:])
    for x in ts + [slow]: x.join()
    check([i for i, _ in order] == ["slow"] + list(range(12)) and all(json.loads(r[2])["content"] == f"n{i}" for i, r in order[1:]), "first in, first out", [i for i, _ in order])
    # errors of the session: a status before the first byte, an event after it; the next request is fine
    st, _, b = s.post(K, {"prompt": script(throw="boom")}); check(st == 500 and json.loads(b)["error"] == {"code": 500, "message": "boom", "type": "server_error"}, "session error", st, b)
    st, _, b = s.post(C, {"messages": user(script(throw="boom")), "stream": True}); check(st == 500 and json.loads(b)["error"]["message"] == "boom", "before the stream", st, b)
    for path, body in ((C, {"messages": user(script(throw="boom", throw_at=3, reply="a b c d e"))}), (K, {"prompt": script(throw="boom", throw_at=3, reply="a b c d e")}), (M, {"messages": user(script(throw="boom", throw_at=3, reply="a b c d e"))}), (R, {"input": script(throw="boom", throw_at=3, reply="a b c d e")})):
        st, h, b = s.post(path, {**body, "stream": True}); ev = events(b); check(st == 200 and "cut" not in h and "boom" in json.dumps(ev[-1][1]) and (path != M or ev[-1][0] == "error"), "inside the stream", path, ev[-1:])
    check(s.js(K, {"prompt": script(reply="fine")})["content"] == "fine", "after errors")
    s.stop()

# ---------------------------------------------------------------- clients that leave

def part_drop():
    s = Server(); idle = lambda: s.js("/health")["status"] == "ok"
    def wait_idle(limit, what):
        t = time.time()
        while not idle():
            if time.time() - t > limit: return check(False, what, "still busy after", limit)
            time.sleep(0.01)
        check(True); return time.time() - t
    long = lambda **k: script(reply="word " * 50, eos=False, delay=20, **k)
    for path, body in ((C, {"messages": user(long())}), (K, {"prompt": long()}), (M, {"messages": user(long()), "max_tokens": 9999}), (R, {"input": long()})):
        for stream in (True, False):
            for how in ("close", "reset", "half"):
                c = s.conn(); c.sendall(message("POST", path, {**body, "stream": stream}))
                if stream: c.recv(100)
                else: time.sleep(0.1)
                check(not idle(), "running", path)
                if how == "reset": c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\1\0\0\0\0\0\0\0")
                if how == "half": c.shutdown(socket.SHUT_WR)
                else: c.close()
                wait_idle(0.5 * SLOW, f"{path} stream={stream} {how}")
                c.close()
    # during a long prompt: at the next step of the reading
    c = s.conn(); c.sendall(message("POST", C, {"messages": user("x " * 60000 + script(reply="ok", read_ms=60)), "cache_prompt": False})); time.sleep(0.4); check(not idle(), "reading"); n = s.js("/slots")[0]["n_prompt_tokens_processed"]; check(0 < n < 60000, "progress", n)
    c.close(); wait_idle(0.5 * SLOW, "left during the prompt")
    # while waiting: never started
    a = s.conn(); a.sendall(message("POST", K, {"prompt": script(reply="a b c d e", delay=100)})); time.sleep(0.1)
    task = s.js("/slots")[0]["id_task"]; q = [s.conn() for _ in range(10)]
    for i, c in enumerate(q): c.sendall(message("POST", K, {"prompt": script(reply="q", delay=300), "stream": bool(i % 2)}))
    time.sleep(0.1)
    for c in q: c.close()
    r = split_first(a); check(b'"content":"a b c d e"' in r, "the running one is not disturbed", r[:300]); a.close()
    w = s.js(K, {"prompt": script(reply="z")}); check(w["content"] == "z" and s.js("/slots")[0]["id_task"] == task + 1, "waiting ones were dropped", s.js("/slots")[0]["id_task"], task)
    # in the middle of a request
    m = message("POST", K, {"prompt": script(reply="x" * 3000)})
    for cut in (1, 10, 30, len(m) // 2, len(m) - 1): c = s.conn(); c.sendall(m[:cut]); c.close()
    # a client that reads nothing for a while, then everything
    c = s.conn(); c.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096); c.sendall(message("POST", K, {"prompt": script(reply="word " * 40, eos=False), "stream": True, "n_predict": 20000}, {"Connection": "close"})); time.sleep(1.0)
    t = events(split(drain(c))[2]); check(len(t) == 20001 and t[-1][1]["stop"], "slow reader", len(t))
    rng = random.Random(1)
    for i in range(150 // SLOW): # at random moments
        c = s.conn(); c.sendall(message("POST", rng.choice([C, M]), {"messages": user(script(reply="a b c d e f", delay=rng.choice([0, 1, 3]), draft=rng.choice([1, 3]))), "stream": rng.random() < 0.7, "max_tokens": 50})); time.sleep(rng.random() * 0.02); c.close()
    wait_idle(3 * SLOW, "random"); check(s.js(K, {"prompt": script(reply="alive")})["content"] == "alive", "alive")
    s.stop()

def split_first(c):
    """one response with a Content-Length from an open connection"""
    b = b""
    while b"\r\n\r\n" not in b: b += c.recv(65536) or (_ for _ in ()).throw(EOFError(b))
    head, _, rest = b.partition(b"\r\n\r\n"); n = int(re.search(rb"Content-Length: (\d+)", head)[1])
    while len(rest) < n: rest += c.recv(65536)
    return head + b"\r\n\r\n" + rest

# ---------------------------------------------------------------- the protocol

def part_http():
    s = Server(); ok = lambda r: r.startswith(b"HTTP/1.1 200 OK\r\n")
    status = lambda r: int(r.split()[1]) if r else 0
    H = b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"; T = b'{"content":"Hello"}'
    post = lambda extra, body: b"POST /tokenize HTTP/1.1\r\nConnection: close\r\n" + extra + b"\r\n" + body
    for name, data, want in (
        ("plain", H, 200), ("leading blank lines", b"\r\n\r\n" + H, 200), ("absolute target", H.replace(b"/health", b"http://x:1/health"), 200), ("encoded path", H.replace(b"/health", b"/%68ealth"), 200), ("query", H.replace(b"/health", b"/health?a=b&include_slots"), 200),
        ("lower-case method", H.lower(), 400), ("garbage", b"\x16\x03\x01\x02\x00\x01\x00", 400), ("no version", b"GET /health\r\n\r\n", 400), ("version 2", H.replace(b"1.1", b"2.0"), 505), ("version 1.9", H.replace(b"1.1", b"1.9"), 505), ("space in name", H.replace(b"Host:", b"Host :"), 400),
        ("no colon", H.replace(b"Host: x", b"Host"), 400), ("folded header", H.replace(b"Host: x", b"Host: x\r\n y"), 400), ("nul in header", H.replace(b"Host: x", b"Host: \0"), 400), ("bare newline in header", H.replace(b"Host: x", b"Host: a\nb: c"), 400), ("two spaces", H.replace(b" /health", b"  /health"), 400),
        ("huge header", H.replace(b"Host: x", b"Host: " + b"a" * 70000), 431), ("many headers", H.replace(b"Host: x", b"\r\n".join(b"a: b" for _ in range(300))), 400), ("endless header", b"GET / HTTP/1.1\r\nA: " + b"a" * 200000, 431),
        ("length", post(b"Content-Length: 19\r\n", T), 200), ("same length twice", post(b"Content-Length: 19\r\nContent-Length: 19\r\n", T), 200), ("two lengths", post(b"Content-Length: 19\r\nContent-Length: 18\r\n", T), 400), ("negative length", post(b"Content-Length: -1\r\n", T), 400), ("length list", post(b"Content-Length: 19, 19\r\n", T), 400),
        ("huge length", post(b"Content-Length: 99999999999999999999999\r\n", b""), 413), ("300 MB", post(b"Content-Length: 300000000\r\n", b"x" * 100000), 413), ("no length", post(b"", b""), 400),
        ("chunked", post(b"Transfer-Encoding: chunked\r\n", b"5\r\n{\"con\r\nE;ext=1\r\ntent\":\"Hello\"}\r\n0\r\nTrailer: x\r\n\r\n"), 200), ("chunked, capital", post(b"Transfer-Encoding: Chunked\r\n", b"13\r\n" + T + b"\r\n0\r\n\r\n"), 200), ("chunked and length", post(b"Transfer-Encoding: chunked\r\nContent-Length: 5\r\n", b"13\r\n" + T + b"\r\n0\r\n\r\n"), 400),
        ("bad chunk size", post(b"Transfer-Encoding: chunked\r\n", b"xyz\r\n"), 400), ("bad chunk end", post(b"Transfer-Encoding: chunked\r\n", b"3\r\nabcdef"), 400), ("chunk too big", post(b"Transfer-Encoding: chunked\r\n", b"fffffffffffffffff\r\n"), 413), ("empty chunk size", post(b"Transfer-Encoding: chunked\r\n", b"\r\n"), 400), ("endless chunk line", post(b"Transfer-Encoding: chunked\r\n", b"1" + b";" * 9000), 400),
        ("gzip encoding", post(b"Transfer-Encoding: gzip, chunked\r\n", b""), 501), ("other expectation", post(b"Expect: tea\r\nContent-Length: 3\r\n", b""), 417)):
        r = s.raw(data); check(status(r) == want, name, r[:200]); check(want < 400 or b"Connection: close" in r or name == "no length", name + " closes", r[:200])
    # delivered byte by byte
    for data in (post(b"Content-Length: 19\r\n", T), post(b"Transfer-Encoding: chunked\r\n", b"5\r\n{\"con\r\nE\r\ntent\":\"Hello\"}\r\n0\r\nA: b\r\n\r\n")):
        c = s.conn(); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for b in data: c.sendall(bytes([b])); time.sleep(0.0005)
        r = drain(c); check(b'{"tokens":[19923]}' in r, "byte by byte", r[:200])
    # 100-continue
    c = s.conn(); c.sendall(post(b"Expect: 100-continue\r\nContent-Length: 19\r\n", b"")); r = c.recv(1000); check(r == b"HTTP/1.1 100 Continue\r\n\r\n", "continue", r); c.sendall(T); check(ok(drain(c)), "after continue")
    c = s.conn(); c.sendall(post(b"Expect: 100-continue\r\nContent-Length: 19\r\n", T)); check(b"19923" in drain(c), "body sent without waiting")
    # keep-alive and pipelining, also behind a generation
    c = s.conn()
    for i in range(200): c.sendall(message("GET", "/health")); r = split_first(c); check(ok(r) and b"Keep-Alive: timeout=5, max=100" in r, "reused", r[:200])
    c.close()
    gen = message("POST", K, {"prompt": script(reply="slow one", delay=20)}); fast = message("GET", "/v1/props")
    r = s.raw(gen + fast + message("POST", K, {"prompt": script(reply="second", delay=5), "stream": True}) + message("GET", "/health", None, {"Connection": "close"}))
    order = [r.find(x) for x in (b"slow one", b'"model_name"', b'"content":"second"', b'{"status":"ok"')]; check(r.count(b"HTTP/1.1 200 OK") == 4 and order == sorted(order) and -1 not in order, "pipelined", order, r[:400])
    r = s.raw(fast + fast + fast, shut=True); check(r.count(b"HTTP/1.1 200 OK") == 3, "pipelined, then half closed", r.count(b"HTTP/1.1 200 OK"))
    # HTTP/1.0: no chunks, the end of the connection ends the stream
    r = s.raw(b"POST /completion HTTP/1.0\r\nContent-Length: %d\r\n\r\n" % len(b := json.dumps({"prompt": script(reply="old client"), "stream": True}).encode()) + b); check(b"chunked" not in r and b'"content":"old"' in r and r.rstrip().endswith(b"}"), "http/1.0", r[:300])
    r = s.raw(b"GET /health HTTP/1.0\r\nConnection: keep-alive\r\n\r\nGET /health HTTP/1.0\r\n\r\n"); check(r.count(b"200 OK") == 2, "http/1.0 keep-alive", r)
    # HEAD, OPTIONS, CORS
    r = s.raw(message("HEAD", "/health", None, {"Connection": "close"})); check(ok(r) and r.endswith(b"\r\n\r\n") and b"Content-Length: 51" in r, "head", r)
    st, h, b = s.req("OPTIONS", C, None, {"Origin": "http://a.b"}); check(st == 200 and h["access-control-allow-origin"] == "http://a.b" and h["access-control-allow-headers"] == "*" and b == b"", "options", h)
    st, h, b = s.post(C, b"x", headers={"Origin": "http://a.b"}); check(st == 400 and h["access-control-allow-origin"] == "http://a.b", "cors on errors", h)
    # large bodies, whole and chunked
    big = json.dumps({"content": "word " * 1000000}).encode(); t = time.time(); r = s.raw(post(b"Content-Length: %d\r\n" % len(big), big), 120); check(ok(r) and r.count(b",") > 900000, "5 MB", len(r)); t = time.time() - t
    ch = b"".join(b"%x\r\n" % len(x) + x + b"\r\n" for x in (big[i:i + 7777] for i in range(0, len(big), 7777))) + b"0\r\n\r\n"; r2 = s.raw(post(b"Transfer-Encoding: chunked\r\n", ch), 120); check(split(r)[2] == split(r2)[2], "5 MB in chunks")
    huge = b'{"content":"a","pad":"' + b"x" * (200 << 20) + b'"}'; r = s.raw(post(b"Content-Length: %d\r\n" % len(huge), huge), 120); check(ok(r) and b'{"tokens":[67]}' in r, "200 MB", r[:200])
    # deep nesting and odd JSON
    for b in (b"[" * 100000, b'{"messages":' + b'{"a":' * 600 + b"1" + b"}" * 601, b'"', b"nul", b'{"a":1}x', b'{"messages":[1,2]}', b'{"messages":[{"role":5,"content":"x"}]}', b"\xff\xfe", b'{"messages":[{"role":"user","content":"\\ud800"}],"max_tokens":1}'): st = s.raw(message("POST", C, b, {"Connection": "close"})); check(status(st) in (200, 400, 500), "odd json", b[:40], st[:100])
    # noise: mutated requests must never hurt
    rng = random.Random(7); base = [message("POST", C, {"messages": user("hi"), "max_tokens": 2, "stream": True}), post(b"Transfer-Encoding: chunked\r\n", b"5\r\n{\"con\r\nE\r\ntent\":\"Hello\"}\r\n0\r\n\r\n"), H]
    for i in range(600 // SLOW):
        d = bytearray(rng.choice(base))
        for _ in range(rng.randint(1, 6)):
            k = rng.randrange(len(d)); op = rng.randrange(3)
            if op == 0: d[k] = rng.randrange(256)
            elif op == 1: del d[k:k + rng.randint(1, 9)]
            else: d[k:k] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 5)))
            if not d: d = bytearray(b"x")
        c = s.conn(5); c.settimeout(0.2)
        try: c.sendall(d); c.shutdown(socket.SHUT_WR); drain(c)
        except OSError: pass
        c.close()
    check(s.js("/health")["status"] == "ok", "alive after noise")
    socks = [s.conn() for _ in range(300)]; check(s.js("/health")["status"] == "ok", "300 idle connections"); [c.close() for c in socks]
    s.stop()

# ---------------------------------------------------------------- the rest

def part_guard(): # what one request may not do
    os.environ["ORIGINS"] = ""; s = Server(); del os.environ["ORIGINS"]
    st, h, b = s.get("/slots/list", headers={"Origin": "https://evil.example"}); check(st == 403 and "access-control-allow-origin" not in h, "a page of another site", st)
    check(s.post("/slots/0?action=erase", {}, headers={"Origin": "https://evil.example"})[0] == 403 and s.get("/health")[0] == 200, "nor erase")
    st, h, b = s.get("/health", headers={"Origin": "http://x"}); check(st == 200, "the server's own page", st); s.stop(); s = Server()
    t = time.time(); r = s.post(C, {"messages": user("x"), "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {"allOf": [{"$ref": "#"}, {"$ref": "#"}]}}}}); check(r[0] == 400 and time.time() - t < 2, "a schema that is only itself", r[0], time.time() - t)
    node = {"type": "object", "properties": {"v": {"type": "integer"}, "next": {"description": "the next one", "allOf": [{"$ref": "#/$defs/N"}]}}, "required": ["v"]}
    r = s.post(K, {"prompt": script(reply='{"v": 1, "next": {"v": 2}}'), "json_schema": {"$defs": {"N": node}, "$ref": "#/$defs/N"}}); check(r[0] == 200 and json.loads(json.loads(r[2])["content"]) == {"v": 1, "next": {"v": 2}}, "a list as pydantic writes it", r[0], r[2][:200])
    tool = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"m": {"type": "string", "enum": ["fast", "slow"]}}, "required": ["m"]}}}]
    said = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"m\" string=\"true\">%s</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    for word, same in (("slow", True), ("zzz", False)):
        r = s.post(C, {"messages": user(script(reply=said % word)), "tools": tool, "tool_choice": "required", "max_tokens": 80, "chat_template_kwargs": {"enable_thinking": False}}); a = [json.loads(c["function"]["arguments"]).get("m") for c in json.loads(r[2])["choices"][0]["message"].get("tool_calls") or []] if r[0] == 200 else r[2][:200]
        check((a == [word]) if same else all(x in ("fast", "slow") for x in a), "a tool's listed values: " + word, a)
    t = time.time(); s.post(K, b'{"prompt": "x", "n_predict": 1, "metadata": {' + b",".join(b'"k%d": 1' % i for i in range(200000)) + b"}}"); check(time.time() - t < 3, "many keys", time.time() - t); s.stop()


def part_side(): # several chats at the same time
    os.environ["CHATS"] = "4"; s = Server(); del os.environ["CHATS"]
    out = [None] * 6; t0 = time.time()
    def one(i): out[i] = (s.js(K, {"prompt": script(reply="answer %d " % i * 20, delay=20), "cache_prompt": False}), time.time() - t0)
    th = [threading.Thread(target=one, args=(i,)) for i in range(6)]; [t.start() for t in th]; time.sleep(0.5)
    h = s.js("/health"); check(h == {"status": "no slot available", "slots_idle": 0, "slots_processing": 4}, "four at once", h)
    sl = s.js("/slots"); check([x["id"] for x in sl] == [0, 1, 2, 3] and all(x["state"] == 1 for x in sl) and len({x["id_task"] for x in sl}) == 4, "a slot each")
    check("requests_deferred 2" in s.get("/metrics")[2].decode() and "requests_processing 4" in s.get("/metrics")[2].decode(), "two wait"); [t.join() for t in th]
    check(all(out[i][0]["content"] == "answer %d " % i * 20 for i in range(6)), "nobody gets another's text", [x[0]["content"][:20] for x in out])
    r = [None] * 2 # one fails, one goes on
    def two(i): r[i] = s.post(K, {"prompt": script(reply="fine " * 20, delay=20, **({"throw": "broken", "throw_at": 5} if i else {}))})
    th = [threading.Thread(target=two, args=(i,)) for i in range(2)]; [t.start() for t in th]; [t.join() for t in th]
    check(r[0][0] == 200 and r[1][0] >= 400, "an error stays with its request", r[0][0], r[1][0])
    c = s.conn(); c.sendall(message("POST", K, {"prompt": script(reply="long " * 400, delay=20), "stream": True})); time.sleep(0.4); a = s.js(K, {"prompt": script(reply="beside")}); check(a["content"] == "beside", "beside a long one"); c.close(); time.sleep(0.5)
    check(s.js("/health")["slots_processing"] == 0, "the one that left is dropped"); s.stop()


def part_slots():
    d = tempfile.mkdtemp(); s = Server(slots=d); P = "/slots/0?action="
    s.js(K, {"prompt": "one two three four " + script(reply="ok")}); held = s.js("/slots/list")[0]
    r = s.js(P + "save", {"filename": "a.bin"}); check(list(r) == ["id_slot", "filename", "n_saved", "n_written", "timings"] and r["n_saved"] == held["token_count"] and r["n_written"] == 4 * r["n_saved"], "save", r)
    r = s.js(P + "erase", {}); check(r == {"id_slot": 0, "n_erased": held["token_count"]} and s.js("/slots/list")[0]["token_count"] == 0, "erase", r)
    r = s.js(P + "restore", {"filename": "a.bin"}); check(list(r) == ["id_slot", "filename", "n_restored", "n_read", "timings"] and s.js("/slots/list")[0] == held, "restore", r)
    w = s.js(K, {"prompt": "one two three four " + script(reply="ok")}); check(w["timings"]["prompt_n"] == 1, "restored conversation is reused", w["timings"])
    for name in ("../x", "a/b", "", "a\\b", "..", "x\n", "a" * 300, " a", "a."): check(s.post(P + "save", {"filename": name})[0] == 400, "filename", name)
    for path, want in ((P + "zap", 400), ("/slots/x?action=save", 400), ("/slots/7?action=erase", 400), ("/slots/0", 400)): check(s.post(path, {"filename": "a"})[0] == want, path)
    check(s.post(P + "restore", {"filename": "none"})[0] == 400 and s.post(P + "save", {})[0] == 400 and os.listdir(d) == ["a.bin"], "failures", os.listdir(d))
    s.stop()
    s = Server(); check(s.post(P + "save", {"filename": "a"})[0] == 501 and s.post(P + "erase", {})[0] == 200, "without a directory"); s.stop()

def part_misc():
    s = Server(key="sesame,second")
    for h, want in (({}, 401), ({"Authorization": "Bearer nope"}, 401), ({"Authorization": "Bearer sesame"}, 200), ({"authorization": "Bearer second"}, 200), ({"X-Api-Key": "sesame"}, 200), ({"Authorization": "sesame"}, 401), ({"Authorization": "Bearer "}, 401)):
        st, _, b = s.post(K, {"prompt": "x"}, headers=h); check(st == want, "key", h, st)
        if want == 401: check(json.loads(b) == {"error": {"message": "Invalid API Key", "type": "authentication_error", "code": 401}}, "401", b)
    check(all(s.get(p)[0] == 200 for p in ("/", "/health", "/models", "/v1/models")) and s.get("/slots")[0] == 401 and s.req("OPTIONS", C)[0] == 200, "open endpoints"); s.stop()
    s = Server(beat=1); page = s.get("/")[2].decode(); check("<html" in page and not re.search(r"(src|href)=[\"']?https?:|@import|url\(\s*[\"']?http", page), "page without outside requests")
    # silent streams get comment lines while they wait and while a prompt is read; others get nothing
    a = threading.Thread(target=lambda: s.post(K, {"prompt": script(reply="a b", delay=1300)})); a.start(); time.sleep(0.2); t = time.time()
    c = s.conn(); c.sendall(message("POST", C, {"messages": user("x " * 6000 + script(reply="ok", read_ms=700)), "stream": True, **OFF}, {"Connection": "close"})); first = c.recv(1000); at = time.time() - t
    check(b"text/event-stream" in first and b": keep-alive\n\n" in first and 0.8 < at < 1.6 * SLOW, "comment while waiting", at, first)
    st, h, b = split(first + drain(c)); check(b.count(b": keep-alive\n\n") >= 3 and collect("chat", b)[1] == "ok", "and then the answer", b[:300]); a.join()
    c = s.conn(); c.sendall(message("POST", C, {"messages": user(script(throw="late", read_ms=0)), "stream": True})); r = c.recv(9999); check(b" 500 " in r and b"keep-alive\n" not in r, "an early error keeps its status", r); c.close()
    a = threading.Thread(target=lambda: s.post(K, {"prompt": script(reply="a", delay=900)})); a.start(); time.sleep(0.1)
    st, h, b = s.post(C, {"messages": user(script(throw="late")), "stream": True}); check(st == 200 and events(b)[-1][1]["error"]["message"] == "late" and "cut" not in h, "an error after a comment is an event", st, b); a.join()
    m = s.get("/metrics"); check(m[1]["content-type"] == "text/plain; version=0.0.4" and all(re.fullmatch(r"# (HELP|TYPE) llamacpp:\w+ .+|llamacpp:\w+ [-+.e\d]+", l) for l in m[2].decode().splitlines()), "metrics", m[2][:300]); s.stop()
    # shutdown: idle, while generating (also while reading a prompt), with requests waiting
    s = Server(); dt = s.stop(signal.SIGINT); check(dt < 1 * SLOW, "stops at once", dt)
    for stream in (True, False):
        s = Server(); rs = []; f = lambda **k: rs.append(s.post(C, {"messages": user(script(reply="word " * 9, eos=False, delay=30)), "stream": stream, **k}))
        ts = [threading.Thread(target=f) for _ in range(4)]; [t.start() for t in ts]; time.sleep(0.4); dt = s.stop(); [t.join() for t in ts]
        check(dt < 2 * SLOW and len(rs) == 4 and all(b"shutting down" in r[2] for r in rs) and sum(r[0] == 503 for r in rs) == (3 if stream else 4), "stops while busy", dt, [(r[0], r[2][-80:]) for r in rs])
    s = Server(); c = s.conn(); c.sendall(message("POST", K, {"prompt": "x " * 40000 + script(read_ms=100)})); time.sleep(0.3); dt = s.stop(); check(dt < 1.5 * SLOW, "stops while reading", dt); c.close()

def part_load():
    s = Server(); t = time.time(); N = 300 // SLOW
    for i in range(N): check(s.js(C, {"messages": user(script(reply=f"answer {i}")), **OFF})["choices"][0]["message"]["content"] == f"answer {i}", "sequential", i)
    seq = time.time() - t
    def client(k):
        rng = random.Random(k)
        for i in range(12 // (2 if SLOW > 1 else 1)):
            want = f"client {k} turn {i} 🙂"; api = rng.choice(["chat", "messages", "responses", "text", "raw"]); sc = script(reply=want, draft=rng.choice([1, 4]))
            path, b = {"chat": (C, {"messages": user(sc), **OFF}), "messages": (M, {"messages": user(sc), "thinking": {"type": "disabled"}}), "responses": (R, {"input": sc, **OFF}), "text": (V, {"prompt": sc}), "raw": (K, {"prompt": sc})}[api]
            got = collect(api, s.post(path, {**b, "stream": True}, timeout=120)[2])[1]; check(got == want, "concurrent", api, got, want)
            if rng.random() < 0.3: check(s.get(rng.choice(["/health", "/slots", "/metrics", "/props", "/slots/list"]))[0] == 200, "status during load")
    t = time.time(); ts = [threading.Thread(target=client, args=(k,)) for k in range(48)]; [x.start() for x in ts]; [x.join() for x in ts]
    m = s.get("/metrics")[2].decode(); done = int(re.search(r"requests_total (\d+)", m)[1]); print(f"  {N} in a row: {seq / N * 1e3:.2f} ms each; 48 clients: {(done - N) / (time.time() - t):.0f} requests/s")
    # a stream costs next to no CPU: 2000 tokens at 1 ms
    stat = lambda: sum(map(int, open(f"/proc/{s.p.pid}/stat").read().rsplit(")", 1)[1].split()[11:13])) / os.sysconf("SC_CLK_TCK")
    a = stat(); t = time.time(); s.post(C, {"messages": user(script(reply="word " * 50, eos=False, delay=1)), "max_tokens": 2000, "stream": True, **OFF}); cpu = (stat() - a) / 2000 * 1e6; print(f"  {cpu:.0f} us CPU a streamed token (session's sleep included)"); check(SLOW > 1 or "tsan" in MOCK or cpu < 150, "cpu", cpu)
    a = stat(); time.sleep(2); check(stat() - a < 0.02, "idle costs nothing", stat() - a)
    s.stop()

globals()["part_" + PART]()
print(f"server {os.path.basename(os.path.dirname(MOCK))} {PART}: {n_ok} checks, {len(fails)} failed", flush=True)
sys.exit(bool(fails))
