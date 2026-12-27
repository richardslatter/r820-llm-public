import json, sys, time, urllib.request
u = sys.argv[-1]
def post(p, b):
    t = time.time(); r = json.load(urllib.request.urlopen(urllib.request.Request(u + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=80)); return r, time.time() - t
r, t = post("/completion", {"prompt": "The capital of France is", "n_predict": 12, "temperature": 0}); print(repr(r["content"]), "%.1fs" % t)
def chat(msgs, **k):
    r, t = post("/v1/chat/completions", dict(messages=msgs, **k)); m = r["choices"][0]["message"]; q = r["timings"]
    print(json.dumps(m, ensure_ascii=False)[:700]); print("  %s | read %d (cached %s) %.1f/s | wrote %d at %.2f/s | drafts %s/%s | %.1fs" % (r["choices"][0]["finish_reason"], q["prompt_n"], r["usage"]["prompt_tokens_details"]["cached_tokens"], q["prompt_per_second"], q["predicted_n"], q["predicted_per_second"], q.get("draft_n_accepted"), q.get("draft_n"), t)); return m
nt = {"chat_template_kwargs": {"enable_thinking": False}}
h = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hello! What is 17*23? Answer in one short sentence."}]
m = chat(h, max_tokens=60, temperature=0, **nt)
h += [m, {"role": "user", "content": "Now write a Python function that returns the n-th Fibonacci number iteratively, code only."}]
m = chat(h, max_tokens=150, temperature=0, **nt)
chat(h + [m, {"role": "user", "content": "Repeat that function exactly, then say done."}], max_tokens=200, temperature=1.0, seed=5, **nt)
S = {"type": "string"}
chat([{"role": "user", "content": "What is the weather in Paris and in Rome? Use the tool for both, now."}], tools=[{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {"type": "object", "properties": {"city": S}, "required": ["city"]}}}], max_tokens=120, temperature=1.0, seed=3, **nt)
chat([{"role": "user", "content": "Think briefly: is 91 prime?"}], max_tokens=250, temperature=1.0, seed=3)
