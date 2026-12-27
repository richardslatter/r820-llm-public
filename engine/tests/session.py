"""Conversation reuse over HTTP. session.py [again] URL: 'again' runs the part after a restart (prefixes on disk)."""
import json, sys, time, urllib.request
u = sys.argv[-1]; again = "again" in sys.argv; bad = 0
def chat(msgs, n=40, **k):
    b = dict(messages=msgs, max_tokens=n, temperature=0, chat_template_kwargs={"enable_thinking": False}, **k); t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(u + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=170))
    q = r["timings"]; m = r["choices"][0]["message"]
    print("  read %4d, cached %4d, wrote %3d at %5.2f/s, %.1f s: %r" % (q["prompt_n"], r["usage"]["prompt_tokens_details"]["cached_tokens"], q["predicted_n"], q["predicted_per_second"], time.time() - t, m["content"][:90])); return m, q["prompt_n"], r["usage"]["prompt_tokens_details"]["cached_tokens"]
def check(what, ok):
    global bad; bad += not ok; print(("ok   " if ok else "FAIL ") + what)
rules = "You are the assistant of a small shipping company. " + " ".join("Rule %d: parcels of class %s go to dock %d and are signed by %s." % (i, "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[i % 26] + str(i), 7 * i % 23, ["Ann", "Bob", "Cid", "Dee"][i % 4]) for i in range(1, 27))
S = {"role": "system", "content": rules}
U = lambda t: {"role": "user", "content": t}
if again:
    m, n, c = chat([S, U("Which dock does class E5... I mean class F5 parcels use? Number only.")]); check("system prompt came from disk", c > 500); check("answers from it (12)", "12" in m["content"]); sys.exit(bad)
a = [S, U("My order code is QX-4471. Which dock do class D3 parcels go to? One short sentence.")]
m, n, c = chat(a); check("first chat reads everything", c < 8); check("dock 21", "21" in m["content"]); a += [m, U("Who signs them? One word.")]
m, n, c = chat(a); check("second turn reads the new part only", n < 60 and c > 500); check("Dee", "Dee" in m["content"]); a += [m]
b = [S, U("Which dock do class C2 parcels go to? Number only.")]
m, n, c = chat(b); check("a new chat starts from the system prompt", c > 500 and n < 60); check("dock 14", "14" in m["content"]); b += [m]
m, n, c = chat(a + [U("What is my order code?")]); check("back in the first chat", n < 60 and c > 580); check("remembers the code", "QX-4471" in m["content"])
m, n, c = chat(a[:2] + [U("Forget that. What is 6 times 7? Number only.")]); check("a rewind keeps the common part", c > 500 and n < 90); check("42", "42" in m["content"])
m, n, c = chat(b + [U("And who signs those parcels? One word.")]); check("back in the second chat", n < 60 and c >= 540); check("Cid", "Cid" in m["content"])
m, n, c = chat([S, U("Which dock do class B1 parcels go to? Number only.")], cache_prompt=False) if len(sys.argv) > 2 and "nocache" in sys.argv else (None, 0, 0)
print("%d failed" % bad); sys.exit(bad)
