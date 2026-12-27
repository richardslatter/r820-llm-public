"""draftbench.py LABEL SEEDS URL: ../tools/draftbench.py's requests, over a conversation saved by the first run (slot file db.bin).
env: BENCH_SRC=where the ik_llama.cpp sources are that make up its text"""
import json, os, sys, time, urllib.request, urllib.error
label, seeds, url = sys.argv[1], int(sys.argv[2]), sys.argv[3]
def post(p, b): return json.load(urllib.request.urlopen(urllib.request.Request(url + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
src = open(__file__.rsplit("/", 1)[0] + "/../../tools/draftbench.py").read().split("t0 = time.time()")[0]
src = src.replace("url, label = sys.argv[1]", "_u, _l = url, label #").replace("~/src/ik_llama.cpp/", os.environ.get("BENCH_SRC", "~/src/ik_llama.cpp/"))
ns = {"__name__": "db", "url": url, "label": label}; exec("import json, os, sys, time, urllib.request\n" + "\n".join(l for l in src.splitlines() if not l.startswith(("import", "url, label", '"""', "one cached"))).replace("def post", "def _post"), ns)
base, asks, tools = ns["base"], ns["asks"], ns["tools"]
def ask(q, seed, n): return post("/v1/chat/completions", {"messages": base + [{"role": "user", "content": q}], "tools": tools, "max_tokens": n, "temperature": 1.0, "seed": seed, "chat_template_kwargs": {"enable_thinking": True}})
try: post("/slots/0?action=restore", {"filename": "db.bin"})
except urllib.error.HTTPError: pass
t = ask(asks["review"], 1, 8)["timings"]
if t["prompt_n"] > 5000:
    print("read %d tokens at %.1f/s" % (t["prompt_n"], t["prompt_per_second"]))
    try: post("/slots/0?action=save", {"filename": "db.bin"})
    except urllib.error.HTTPError: pass # no --slot-save-path
tot = [0, 0.0, 0, 0]; out = []
for k, q in asks.items():
    s = [0, 0.0, 0, 0]
    for seed in range(11, 11 + seeds):
        t = ask(q, seed, 400)["timings"]
        for i, v in enumerate((t["predicted_n"], t["predicted_ms"], t.get("draft_n") or 0, t.get("draft_n_accepted") or 0)): s[i] += v; tot[i] += v
    out.append("%s %.2f" % (k, s[0] / s[1] * 1e3))
n, ms, d, a = tot; print("%-28s %5.2f tok/s  (%s)  %d tokens, %.2f a round, %.1f ms a round, accepted %d of %d" % (label, n / ms * 1e3, ", ".join(out), n, n / (n - a), ms / (n - a), a, d), flush=True)
