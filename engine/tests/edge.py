"""Disconnects, queued requests, tool results, a full context. edge.py [full] URL ('full': the server runs with --ctx 4096)"""
import http.client, json, sys, threading, time, urllib.request, urllib.error
u = sys.argv[-1]; host = u.split("//")[1]; bad = 0
def req(p, b):
    try: return 200, json.load(urllib.request.urlopen(urllib.request.Request(u + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=170))
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read() or b"{}")
def check(what, ok, got=""):
    global bad; bad += not ok; print(("ok   " if ok else "FAIL ") + what, "" if ok else repr(got)[:400], flush=True)
def body(t, n=40, **k): return dict(dict(messages=[{"role": "user", "content": t}] if isinstance(t, str) else t, max_tokens=n, temperature=0, chat_template_kwargs={"enable_thinking": False}), **k)
def ask(t, n=40, **k):
    s = time.time(); c, r = req("/v1/chat/completions", body(t, n, **k)); return (r["choices"][0]["message"].get("content") or "", r, time.time() - s) if c == 200 else (str(r), r, time.time() - s)
def cut(b, wait, chunks): # opens a stream, leaves after `wait` seconds or `chunks` pieces of text
    c = http.client.HTTPConnection(host, timeout=60); c.request("POST", "/v1/chat/completions", json.dumps(dict(b, stream=True)), {"Content-Type": "application/json"})
    if wait: time.sleep(wait)
    else:
        r = c.getresponse(); n = 0
        while n < chunks: n += r.readline().startswith(b"data: ")
    c.sock.close() if c.sock else c.close()
long = "Log of a machine room.\n" + "".join("Entry %d: rack %d reported %d degrees and door %d was %s.\n" % (i, i * 7 % 31, 20 + i * 13 % 17, i % 9, "shut" if i % 3 else "open") for i in range(520))
if "full" in sys.argv:
    x, r, s = ask("Write the numbers from 1 to 3000, separated by commas. Do not stop early.", 100000); c = r["choices"][0]; n = r["usage"]["total_tokens"]
    check("a full context ends the answer with 'length'", c["finish_reason"] == "length" and 4000 <= n <= 4097, (c["finish_reason"], n)); check("and the text is right up to there", "998, 999, 1000" in x or "998,999,1000" in x, x[-200:])
    x, r, s = ask("Say ok.", 5); check("the next request works", "ok" in x.lower() and s < 6, (x, s))
    print("%d failed" % bad); sys.exit(bad)
b = body(long + "\nWhat did entry 200 say about the door? Answer with one word: shut or open."); cut(b, 18, 0); time.sleep(0.3)
x, r, s = ask("Say ok.", 4); check("after a client left inside its prompt the next one runs (%.1f s)" % s, "ok" in x.lower() and s < 9, (x, s))
x, r, s = ask(b["messages"]); t = r["timings"]; check("the prompt it left goes on where it was (%d of %d read)" % (t["prompt_n"], r["usage"]["prompt_tokens"]), t["prompt_n"] < r["usage"]["prompt_tokens"] - 1000, t); check("and is answered right", "shut" in x.lower(), x)
cut(body("Write a long story about a lighthouse.", 500), 0, 12); time.sleep(0.3)
x, r, s = ask("What is 12 times 12? Number only.", 6); check("after a client left inside an answer the next one runs (%.1f s)" % s, "144" in x and s < 8, (x, s))
out = {}
th = [threading.Thread(target=lambda i=i: out.__setitem__(i, ask("What is %d plus 100? Number only." % i, 6)[0])) for i in range(4)]
for t in th: t.start()
for t in th: t.join()
check("four requests at once each get their own answer", all(str(i + 100) in out[i] for i in range(4)), out)
S = {"type": "string"}; tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city", "parameters": {"type": "object", "properties": {"city": S}, "required": ["city"]}}}]
h = [{"role": "user", "content": "What is the weather in Oslo and in Rome? Use the tool for both, then compare in one sentence."}]
c, r = req("/v1/chat/completions", body(h, 160, tools=tools)); m = r["choices"][0]["message"]; calls = m.get("tool_calls") or []
check("two calls", [json.loads(k["function"]["arguments"])["city"] for k in calls] == ["Oslo", "Rome"] and r["choices"][0]["finish_reason"] == "tool_calls", r)
h += [m] + [{"role": "tool", "tool_call_id": k["id"], "content": v} for k, v in zip(calls, ['{"temp_c": -4, "sky": "snow"}', '{"temp_c": 17, "sky": "clear"}'])]
c, r = req("/v1/chat/completions", body(h, 80, tools=tools)); x = r["choices"][0]["message"]["content"] or ""; t = r["usage"]["prompt_tokens_details"]["cached_tokens"]
check("tool results are used", "17" in x and "4" in x and "Rome" in x, x); check("and only they are read (%d cached of %d)" % (t, r["usage"]["prompt_tokens"]), r["timings"]["prompt_n"] < 110, r["timings"])
h2 = [{"role": "user", "content": "I have 17 sheep. All but 9 run away. How many are left? Think it through."}]
c, r = req("/v1/chat/completions", dict(messages=h2, max_tokens=600, temperature=1.0, seed=3)); m = r["choices"][0]["message"]; check("thinking comes apart from the answer", len(m.get("reasoning_content") or "") > 20 and "9" in m["content"] and "</think>" not in m["content"], r)
c, r = req("/v1/chat/completions", dict(messages=h2 + [m, {"role": "user", "content": "And if 2 come back?"}], max_tokens=600, temperature=1.0, seed=3)); check("next turn after thinking", "11" in (r["choices"][0]["message"]["content"] or ""), r)
print("%d failed" % bad); sys.exit(bad)
