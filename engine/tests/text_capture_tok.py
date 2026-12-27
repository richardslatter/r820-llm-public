#!/usr/bin/env python3
"""Captures tokenisations and single-token texts of the reference server into tests/ref/.

usage: text_capture_tok.py http://host:8080 [reference source tree]
"""
import json, os, random, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = sys.argv[1]
TREE = sys.argv[2] if len(sys.argv) > 2 else "/usr/include"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref")
R = random.Random(1214)

def post(path, body):
    q = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=120) as r:
        return json.loads(r.read())

SPECIALS = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "<｜System｜>", "｜DSML｜", "<think>", "</think>",
            "<｜tool▁calls▁begin｜>", "<｜tool▁call▁begin｜>", "<｜tool▁sep｜>", "<｜latest_reminder｜>", "<｜action｜>", "<｜query｜>", "<｜authority｜>",
            "<｜domain｜>", "<｜title｜>", "<｜read_url｜>", "<｜deepseek_image｜>", "<｜fim▁hole｜>", "<｜fim▁begin｜>", "<｜fim▁end｜>", "<｜place▁holder▁no▁0｜>",
            "<｜place▁holder▁no▁12｜>", "<|EOT|>", "<｜▁pad▁｜>", "<tool_result>", "</tool_result>", "<tool_call>", "</tool_call>"]

def pieces():
    ws = [" ", "  ", "   ", "\t", "\t\t", "\n", "\n\n", "\r\n", "\r", " \n", "\n ", "\u00a0", "\u3000", "\u2003", "\u0085", "\u2028", "\u200b", "\ufeff", "\x0b", "\x0c", "\x1c", "\x1f", "\u1680", "\u202f"]
    words = "the of and I'm don't we'll they've you're he'd it's IT'S Don'T int main return void std::vector foo_bar camelCase HTTPServer x y z a1b2 naïve café Ünïcödé Ελληνικά русский текст עברית العربية हिन्दी ไทย 한국어 日本語 ひらがな カタカナ 中文 测试 汉字，标点。 𠀀𠮷 ﬁ ǅ ª º ² ½ Ⅷ ٣٤ ௧ 𝟘𝟙 𝒳".split()
    punct = list("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~") + ["...", "->", "=>", "==", "!=", "//", "/*", "*/", "--", "::", "€", "£", "“", "”", "‘", "’", "—", "–", "…", "、", "。", "「", "」", "《", "》", "！", "？", "·", "§", "©", "™", "→", "∑", "√", "≤", "°", "`", "´", "¨", "^", "₿"]
    digits = ["0", "7", "12", "123", "1234", "12345", "123456", "3.14159", "1,000,000", "0xFF", "2026-12-26", "1e10", "００１２３", "٠١٢٣٤"]
    emoji = ["😀", "👍🏽", "👨‍👩‍👧‍👦", "🇦🇺", "❤️", "🤖", "1️⃣", "🏴󠁧󠁢󠁥󠁮󠁧󠁿"]
    rare = ["\u0301", "e\u0301", "\u0300\u0301", "\U0001f9ff", "\u0378", "\ue000", "\uffff", "\ufffe", "\ufffd", "\U0010ffff", "\U000e0001", "\u0000", "\x01", "\x7f", "\x80", "\u00ad", "\u0600", "\u06dd", "\u180e", "\u2060", "\U0001d173", "\u0e33", "\u1100\u1161\u11a8", "\uac00\ud7a3", "\u9fa5\u9fa6", "\u9fff", "\u3400", "\u4e00", "\u30ff\u3100", "\u3040\u309f", "\u30a0", "\u3099", "\u309b", "\u3006\u3007", "\uff21\uff41"]
    return ws, words, punct, digits, emoji, rare

def strings():
    ws, words, punct, digits, emoji, rare = pieces()
    pools = [ws, words, punct, digits, emoji, rare]
    out = ["", " ", "\n", "Hello world", "Hello, world! 123 1234", "a" * 100, " " * 200, "\n" * 200, "=" * 300, "-" * 81, "0" * 100, "\t" * 33, "1234567890" * 20, "中" * 50, "ab" * 300, "e\u0301" * 40]
    out += [chr(c) for c in range(0, 0x250)]
    out += ["x" + chr(c) + "y" for c in list(range(0x250, 0x3200, 3)) + list(range(0xa000, 0xffff, 97)) + list(range(0x10000, 0x20000, 211)) if not 0xd800 <= c < 0xe000]
    out += [" " + chr(c) + " " for c in list(range(0x250, 0x3200, 7)) + list(range(0x3200, 0x9fff, 251))]
    for _ in range(2500):
        n = R.randint(1, 24)
        w = [R.random() ** 2 for _ in pools]
        out.append("".join(R.choice(R.choices(pools, w)[0]) + (" " if R.random() < 0.3 else "") for _ in range(n)))
    for _ in range(600): # any code points
        out.append("".join(chr(R.choice([R.randint(0, 0x7f), R.randint(0x80, 0x7ff), R.randint(0x800, 0xd7ff), R.randint(0xe000, 0xffff), R.randint(0x10000, 0x10ffff)])) for _ in range(R.randint(1, 30))))
    for _ in range(300): # punctuation and space runs
        out.append("".join(R.choice(punct[:32] + ws[:11] + ["a", "Z", "9"]) for _ in range(R.randint(2, 40))))
    for _ in range(600): # special tokens amid text
        t = ""
        for _ in range(R.randint(1, 8)):
            s = R.choice(SPECIALS)
            if R.random() < 0.15: s = s[:R.randint(1, len(s))]
            t += s + R.choice(["", "", " ", "\n", "\n\n", "text", " text ", R.choice(words), R.choice(digits), "  "])
        out.append(t)
    files = []
    for root, exts, cap in [(TREE, (".cpp", ".h", ".py", ".md", ".json", ".jinja", ".js", ".ts", ".sh", ".cu", ".txt", ".gbnf", ".yml", ".html", ".swift", ".kt"), 900),
                            ("/usr/share", None, 900), ("/usr/lib/python3", (".py",), 200)]:
        fs = []
        for d, dn, fn in os.walk(root):
            dn[:] = [x for x in dn if x != ".git"]
            for f in fn:
                p = os.path.join(d, f)
                if exts and not f.endswith(exts): continue
                if os.path.isfile(p) and not os.path.islink(p) and os.access(p, os.R_OK) and 0 < os.path.getsize(p) < 3e6: fs.append(p)
        R.shuffle(fs)
        files += fs[:cap]
    for p in files:
        with open(p, "rb") as f: b = f.read()
        n = min(len(b), int(2 ** R.uniform(4, 13.5)))
        a = R.randint(0, len(b) - n)
        out.append(b[a:a + n].decode("utf-8", "replace"))
    big = [p for p in files if p.startswith(TREE) and os.path.getsize(p) > 60000][:12]
    for p in big: out.append(open(p, encoding="utf-8", errors="replace").read()[:400000])
    return out

def one(s):
    try: return {"s": s, "t": post("/tokenize", {"content": s})["tokens"]}
    except Exception as e: return {"s": s, "err": repr(e)}

if __name__ == "__main__":
    S = strings()
    size = 0
    with ThreadPoolExecutor(4) as ex, open(OUT + "/tok.jsonl", "w") as f:
        for r in ex.map(one, S):
            line = json.dumps(r, ensure_ascii=False).encode("utf-8", "surrogatepass").decode("utf-8", "replace") + "\n"
            f.write(line); size += len(line)
    print(len(S), "strings", size, "chars")
    # in batches, a special token between the tokens
    sep = "<｜User｜>"
    sid = post("/tokenize", {"content": sep})["tokens"][0]
    with ThreadPoolExecutor(2) as ex, open(OUT + "/detok.jsonl", "w") as f:
        def batch(a):
            ids = list(range(a, min(a + 256, 129280)))
            t = post("/detokenize", {"tokens": [x for i in ids for x in (i, sid)]})["content"].split(sep)
            if a <= sid < a + 256: t = t[:sid - a] + [sep] + t[sid - a + 2:]
            assert len(t) == len(ids) + 1, (a, len(t))
            return list(zip(ids, t))
        for b in ex.map(batch, range(0, 129280, 256)):
            for i, r in b: f.write(json.dumps([i, r], ensure_ascii=False) + "\n")
    print("detok done")
