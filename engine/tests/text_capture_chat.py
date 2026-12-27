#!/usr/bin/env python3
"""Captures /apply-template results and a few raw generations of the reference server into tests/ref/.

usage: text_capture_chat.py http://host:8080 [gen]    (gen: only the raw generations)
"""
import copy, json, os, random, sys, urllib.error, urllib.request

URL = sys.argv[1]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref")
R = random.Random(41)
IMG = "<｜deepseek_image｜>"

def post(path, body):
    q = urllib.request.Request(URL + path, json.dumps(body, ensure_ascii=False).encode("utf-8", "surrogatepass"), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(q, timeout=600) as r: return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        b = e.read()
        try: return e.code, json.loads(b)
        except Exception: return e.code, b.decode("utf-8", "replace")

U = lambda c, **k: dict({"role": "user", "content": c}, **k)
S = lambda c, **k: dict({"role": "system", "content": c}, **k)
A = lambda c, **k: dict({"role": "assistant", "content": c}, **k)
T = lambda c, i=None, **k: dict({"role": "tool", "content": c}, **({"tool_call_id": i} if i is not None else {}), **k)
def call(name, args, i=None, **k):
    d = {"type": "function", "function": {"name": name, "arguments": args}}
    if i is not None: d["id"] = i
    d.update(k)
    return d
J = lambda o: json.dumps(o, ensure_ascii=False)

def fn(name, desc=None, params=None, **k):
    f = {"name": name}
    if desc is not None: f["description"] = desc
    if params is not None: f["parameters"] = params
    f.update(k)
    return {"type": "function", "function": f}

TOOLS = {
    "weather": fn("get_weather", "Get the weather for a city.", {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer", "minimum": 1, "maximum": 14}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}),
    "noparams": fn("now", "Current time"),
    "nodesc": fn("ping", None, {"type": "object", "properties": {}}),
    "bare": fn("bare"),
    "write": fn("write_file", "Write a file.\nOverwrites \"quietly\".", {"type": "object", "additionalProperties": False, "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": ["string", "null"]}, "append": {"type": "boolean", "default": False}}, "required": ["path", "content"]}),
    "nested": fn("edit", "Edits: <b>é</b> & 'x' — 日本 😀 \u007f\u2028", {"type": "object", "properties": {"edits": {"type": "array", "items": {"type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"}, "n": {"type": "number"}}, "required": ["old", "new"]}}, "opts": {"$ref": "#/$defs/o"}}, "$defs": {"o": {"type": "object", "properties": {"deep": {"anyOf": [{"type": "integer"}, {"type": "null"}]}}}}, "required": ["edits"]}),
    "ns": fn("fs::read", "Namespaced by name", {"type": "object", "properties": {"p": {"type": "string"}}}),
    "ns2": dict(fn("read", "Namespaced by field", {"type": "object", "properties": {"p": {"type": "string"}}}), namespace="fs"),
    "ns3": dict(fn("read", "Namespaced by object", {"type": "object", "properties": {}}), namespace={"name": "fs", "description": "Files"}),
    "extra": fn("strict_one", "d", {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}, strict=True),
    "nums": fn("nums", "Numbers", {"type": "object", "properties": {"a": {"type": "number", "default": 1.0}, "b": {"default": 1e100}, "c": {"default": -0.5}, "d": {"default": 12345678901234567890}, "e": {"default": 1e-7}, "f": {"default": 0.1}, "g": {"default": 100000000000000000000000}, "h": {"default": -0.0}, "i": {"default": 1.5e300}, "j": {"default": 123456789.123}, "k": {"default": 1e16}, "l": {"default": 1e15}, "m": {"default": 5e-324}}}),
    "emptyparams": fn("e", "", {}),
}
RF = [None, {"type": "text"}, {"type": "json_object"}, {"type": "json_object", "schema": {"type": "object", "properties": {"a": {"type": "integer"}}}},
      {"type": "json_schema", "json_schema": {"name": "x", "strict": True, "schema": {"type": "object", "properties": {"answer": {"type": "string"}, "n": {"type": "number"}}, "required": ["answer"], "additionalProperties": False}}},
      {"type": "json_schema", "json_schema": {}}, {"type": "yaml"}, {}, "text", {"type": 5}]

KW = [{}, {"enable_thinking": True}, {"enable_thinking": False}, {"thinking": True}, {"thinking": False}, {"thinking": "yes"}, {"thinking": None}, {"thinking": 1}, {"thinking": 0}, {"thinking": {}}, {"thinking": []}, {"thinking": {"type": "enabled"}}, {"enable_thinking": None}, {"enable_thinking": 0}, {"enable_thinking": 1}, {"enable_thinking": "true"},
      {"thinking_mode": "chat"}, {"thinking_mode": "thinking"}, {"thinking_mode": "other"}, {"thinking_mode": None}, {"thinking_mode": True}, {"thinking_mode": 3},
      {"thinking_mode": "chat", "enable_thinking": True}, {"thinking": True, "enable_thinking": False}, {"thinking": False, "enable_thinking": True},
      {"drop_thinking": False}, {"drop_thinking": True}, {"drop_thinking": None}, {"drop_thinking": 0}, {"drop_thinking": "x"}, {"drop_thinking": ""}, {"add_generation_prompt": False}, {"add_generation_prompt": True}, {"tools": None}, {"tools": []}, {"tools": [TOOLS["weather"]]}, {"tools": [TOOLS["ns2"], TOOLS["ns3"]]}, {"tools": [{"name": "flat", "description": "no function key", "parameters": {"type": "object"}}]},
      {"response_format": {"type": "json_object"}}, {"response_format": "just text"}, {"messages": [{"role": "user", "content": "from kwargs"}]}, {"bos_token": "X", "foo": "bar"}]
EFF = ["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra", "", "HIGH", 0, 1, 37, 100, 101, -5, 50.0, 33.3, True, False, None, "50", [1], {"a": 1}]

CONV = {
    "u": [U("Hi")],
    "su": [S("You are helpful."), U("Hi")],
    "sys_empty": [S(""), U("Hi")],
    "sys_null": [S(None), U("Hi")],
    "sysonly": [S("only system")],
    "dev": [{"role": "developer", "content": "Developer text"}, U("Hi")],
    "dev_mid": [U("a"), {"role": "developer", "content": "Mid developer"}, U("b")],
    "sys_mid": [S("one"), U("a"), S("two"), U("b"), A("c"), S("three")],
    "sys_last": [U("a"), A("b"), S("now be brief")],
    "two_sys": [S("one"), S("two"), U("a")],
    "multi": [S("s"), U("q1"), A("a1", reasoning_content="r1"), U("q2"), A("a2", reasoning_content="r2"), U("q3")],
    "multi_noreason": [U("q1"), A("a1"), U("q2")],
    "consec_user": [U("one"), U("two"), U(""), U("three")],
    "empty_user": [U("")],
    "null_user": [U(None)],
    "ws_user": [U("  spaced \n\n")],
    "parts": [U([{"type": "text", "text": "p1"}, {"type": "text", "text": "p2"}])],
    "parts_empty": [U([])],
    "parts_emptytext": [U([{"type": "text", "text": ""}])],
    "parts_sys": [S([{"type": "text", "text": "s1"}, {"type": "text", "text": "s2"}]), U("x")],
    "parts_asst": [U("x"), A([{"type": "text", "text": "a1"}, {"type": "text", "text": "a2"}], reasoning_content="rr"), U("y")],
    "parts_tool": [U("x"), A("", tool_calls=[call("get_weather", J({"city": "P"}), "c1")]), T([{"type": "text", "text": "t1"}, {"type": "text", "text": "t2"}], "c1")],
    "parts_notext": [U([{"type": "text"}])],
    "parts_notype": [U([{"text": "x"}])],
    "parts_str": [U(["a", "b"])],
    "image": [U([{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}])],
    "image2": [U([{"type": "image", "image": "x"}])],
    "audio": [U([{"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}])],
    "img_text": [U("text " + IMG)],
    "img_part": [U([{"type": "text", "text": "a" + IMG}])],
    "img_sys": [S(IMG), U("a")],
    "img_syspart": [S([{"type": "text", "text": "a" + IMG}]), U("a")],
    "img_reason": [U("a"), A("b", reasoning_content="x" + IMG), U("c")],
    "img_tool": [U("a"), A("", tool_calls=[call("t", "{}", "1")]), T(IMG, "1")],
    "img_toolpart": [U("a"), A("", tool_calls=[call("t", "{}", "1")]), T([{"type": "text", "text": IMG}], "1")],
    "content_num": [U(5)],
    "content_obj": [U({"a": 1})],
    "content_blocks": [{"role": "user", "content": "c", "content_blocks": [{"type": "text", "text": "blk"}]}],
    "nocontent_user": [{"role": "user"}],
    "nocontent_asst": [U("a"), {"role": "assistant"}, U("b")],
    "asst_null": [U("a"), A(None), U("b")],
    "norole": [{"content": "x"}],
    "badrole": [U("a"), {"role": "critic", "content": "x"}, U("b")],
    "badrole_last": [U("a"), {"role": "critic", "content": "x"}],
    "reminder": [U("a"), {"role": "latest_reminder", "content": "remember"}, U("b")],
    "reminder_last": [U("a"), {"role": "latest_reminder", "content": "remember"}],
    "dsr": [U("a"), {"role": "direct_search_results", "content": "x"}, U("b")],
    "role_num": [{"role": 5, "content": "x"}],
    "empty": [],
    "asst_first": [A("hello"), U("x")],
    "asst_only": [A("hello")],
    "asst_last": [U("a"), A("partial answer")],
    "asst_last_parts": [U("a"), A([{"type": "text", "text": "p1"}, {"type": "text", "text": "p2"}])],
    "asst_last_reason": [U("a"), A("partial", reasoning_content="thought")],
    "asst_two_last": [U("a"), A("one"), A("two")],
    "asst_two_mid": [U("a"), A("one"), A("two"), U("b")],
    "asst_last_tc": [U("a"), A("", tool_calls=[call("get_weather", J({"city": "P"}), "c1")])],
    "tc1": [U("w?"), A("Let me check.", reasoning_content="need tool", tool_calls=[call("get_weather", J({"city": "Paris", "days": 3}), "c1")]), T("sunny", "c1")],
    "tc_then": [S("s"), U("w?"), A("", reasoning_content="r", tool_calls=[call("get_weather", J({"city": "Paris"}), "c1")]), T("sunny", "c1"), A("It is sunny", reasoning_content="r2"), U("thanks")],
    "tc_par": [U("w?"), A(None, tool_calls=[call("get_weather", J({"city": "A"}), "a"), call("get_weather", J({"city": "B"}), "b"), call("now", "{}", "c")]), T("rc", "c"), T("rb", "b"), T("ra", "a")],
    "tc_par_user": [U("w?"), A("", tool_calls=[call("get_weather", J({"city": "A"}), "a"), call("get_weather", J({"city": "B"}), "b")]), T("rb", "b"), U("wait"), T("ra", "a"), U("go")],
    "tc_unknown_id": [U("w?"), A("", tool_calls=[call("f", J({"x": 1}), "a"), call("f", J({"x": 2}), "b")]), T("rz", "z"), T("rb", "b"), T("ra", "a"), T("no id")],
    "tc_dup_id": [U("w?"), A("", tool_calls=[call("f", J({"x": 1}), "a"), call("f", J({"x": 2}), "a")]), T("r1", "a"), T("r2", "a")],
    "tc_noid": [U("w?"), A("", tool_calls=[call("f", J({"x": 1})), call("g", J({"x": 2}))]), T("r1"), T("r2")],
    "tc_emptyid": [U("w?"), A("", tool_calls=[call("f", J({"x": 1}), ""), call("g", J({"x": 2}), "")]), T("r1", ""), T("r2", "")],
    "tc_types": [U("w?"), A("", tool_calls=[call("f", J({"s": "str\n\"q\" <b>", "i": 1, "f": 1.5, "t": True, "n": None, "a": [1, "two", {"k": "é日"}], "o": {"x": {"y": []}}, "e": "", "u": "日本", "big": 12345678901234567890, "neg": -1e-9, "emo": ["😀", "\u2028", "</x>", "\u007f"]}), "a")]), T("r1", "a")],
    "tc_objargs": [U("w?"), A("", tool_calls=[call("f", {"x": 1, "y": "z"}, "a")]), T("r1", "a")],
    "tc_badjson": [U("w?"), A("", tool_calls=[call("f", "{not json", "a")]), T("r1", "a")],
    "tc_emptyargs": [U("w?"), A("", tool_calls=[call("f", "", "a")]), T("r1", "a")],
    "tc_strargs": [U("w?"), A("", tool_calls=[call("f", J("just a string"), "a")]), T("r1", "a")],
    "tc_strargs2": [U("w?"), A("", tool_calls=[call("f", J("{\"a\": 1}"), "a")]), T("r1", "a")],
    "tc_strargs3": [U("w?"), A("", tool_calls=[call("f", J(" \"q"), "a")]), T("r1", "a")],
    "tc_arrargs": [U("w?"), A("", tool_calls=[call("f", J([1, 2, "x"]), "a")]), T("r1", "a")],
    "tc_numargs": [U("w?"), A("", tool_calls=[call("f", "5", "a")]), T("r1", "a")],
    "tc_nullargs": [U("w?"), A("", tool_calls=[call("f", "null", "a")]), T("r1", "a")],
    "tc_nullargs2": [U("w?"), A("", tool_calls=[call("f", None, "a")]), T("r1", "a")],
    "tc_noargs": [U("w?"), A("", tool_calls=[{"type": "function", "id": "a", "function": {"name": "f"}}]), T("r1", "a")],
    "tc_noname": [U("w?"), A("", tool_calls=[{"type": "function", "id": "a", "function": {"arguments": "{}"}}]), T("r1", "a")],
    "tc_notype": [U("w?"), A("", tool_calls=[{"id": "a", "function": {"name": "f", "arguments": "{}"}}]), T("r1", "a")],
    "tc_badtype": [U("w?"), A("", tool_calls=[{"id": "a", "type": "custom", "function": {"name": "f", "arguments": "{}"}}]), T("r1", "a")],
    "tc_nofn": [U("w?"), A("", tool_calls=[{"id": "a", "type": "function"}]), T("r1", "a")],
    "tc_ns": [U("w?"), A("", tool_calls=[call("fs::read", J({"p": "/"}), "a")]), T("r1", "a")],
    "tc_ns_field": [U("w?"), A("", tool_calls=[call("read", J({"p": "/"}), "a", namespace="fs")]), T("r1", "a")],
    "tc_ns_bad": [U("w?"), A("", tool_calls=[call("a::b::c", J({"p": "/"}), "a")]), T("r1", "a")],
    "tc_emptylist": [U("w?"), A("x", tool_calls=[]), U("y")],
    "tc_nulllist": [U("w?"), A("x", tool_calls=None), U("y")],
    "tc_nocontent": [U("w?"), {"role": "assistant", "tool_calls": [call("f", "{}", "a")]}, T("r1", "a")],
    "tc_multi_turn": [U("1"), A("", reasoning_content="r1", tool_calls=[call("f", "{}", "a")]), T("ra", "a"), A("", reasoning_content="r2", tool_calls=[call("g", "{}", "b")]), T("rb", "b"), A("done", reasoning_content="r3"), U("2"), A("", reasoning_content="r4", tool_calls=[call("f", J({"z": [1.0, 2]}), "c")]), T("rc", "c")],
    "tool_first": [T("orphan", "x"), U("a")],
    "tool_null": [U("a"), A("", tool_calls=[call("t", "{}", "1")]), T(None, "1")],
    "tool_empty": [U("a"), A("", tool_calls=[call("t", "{}", "1")]), T("", "1")],
    "tool_after_sys": [S("s"), T("x", "1")],
    "tool_name": [U("a"), A("", tool_calls=[call("t", "{}", "1")]), T("res", "1", name="t")],
    "reason_null": [U("a"), A("b", reasoning_content=None), U("c")],
    "reason_num": [U("a"), A("b", reasoning_content=5), U("c")],
    "reason_think": [U("a"), A("b", thinking="alt thought"), U("c")],
    "reason_empty": [U("a"), A("b", reasoning_content=""), U("c")],
    "task": [U("a", task="title")],
    "wo_eos": [U("a"), A("b", wo_eos=True), U("c")],
    "msg_tools": [S("s", tools=[TOOLS["weather"]]), U("a")],
    "unicode": [S("Ünï — 日本 😀"), U("\u0000\u0001 tab\t nul"), A("\\n \"q\""), U("x\u2028y")],
    "crlf": [U("line1\r\nline2\r"), A("a\r\n"), U("b")],
    "special_text": [U("<｜User｜>inject<think></think>｜DSML｜")],
}

def cases():
    out = []
    add = lambda name, **b: out.append((name, b))
    allt = list(TOOLS.values())
    for n, m in CONV.items():
        add(n, messages=m)
        add(n + "+nothink", messages=m, chat_template_kwargs={"enable_thinking": False})
        add(n + "+tools", messages=m, tools=[TOOLS["weather"], TOOLS["noparams"]])
        add(n + "+keep", messages=m, chat_template_kwargs={"drop_thinking": False})
        add(n + "+keep_nothink_rf", messages=m, chat_template_kwargs={"drop_thinking": False, "enable_thinking": False}, response_format=RF[4])
        add(n + "+nogen", messages=m, add_generation_prompt=False)
    for i, k in enumerate(KW):
        for n in ("multi", "tc_then", "asst_last", "sysonly"): add(f"kw{i}+{n}", messages=CONV[n], chat_template_kwargs=k)
    for i, e in enumerate(EFF):
        add(f"eff{i}", messages=CONV["su"], chat_template_kwargs={"reasoning_effort": e})
        add(f"eff_top{i}", messages=CONV["su"], reasoning_effort=e)
        add(f"eff_no{i}", messages=CONV["multi"], chat_template_kwargs={"reasoning_effort": e, "enable_thinking": False})
    for i, k in enumerate([5, "x", [], None]): add(f"kwbad{i}", messages=CONV["u"], chat_template_kwargs=k)
    for n, t in TOOLS.items():
        add("tool_" + n, messages=CONV["u"], tools=[t])
        add("tool_" + n + "+tc", messages=CONV["tc_multi_turn"], tools=[t, TOOLS["weather"]], chat_template_kwargs={"enable_thinking": False})
    add("tools_all", messages=CONV["su"], tools=allt)
    add("tools_all_rf", messages=CONV["su"], tools=allt, response_format=RF[4])
    for i, t in enumerate([[], None, {}, "x", [5], [{}], [{"type": "function"}], [{"type": "custom", "name": "x"}], [{"type": "function", "function": {}}], [{"type": "function", "function": {"name": "x", "description": None}}], [{"type": "function", "function": {"name": "x", "parameters": None}}],
                           [{"type": "function", "function": {"name": "a::b::c"}}], [{"type": "function", "function": {"name": 5}}], [{"type": "function", "function": {"name": ""}}], [{"type": "function", "function": {"name": "x", "parameters": "str"}}], [{"name": "x", "type": "function"}]]):
        add(f"tools_odd{i}", messages=CONV["su"], tools=t)
    for i, c in enumerate(["auto", "none", "required", None, "bogus", {"type": "function", "function": {"name": "get_weather"}}, 5]):
        add(f"choice{i}", messages=CONV["su"], tools=[TOOLS["weather"], TOOLS["write"]], tool_choice=c)
        add(f"choice_nt{i}", messages=CONV["su"], tool_choice=c)
    for i, r in enumerate(RF):
        add(f"rf{i}", messages=CONV["su"], response_format=r)
        add(f"rf_nosys{i}", messages=CONV["u"], response_format=r, chat_template_kwargs={"enable_thinking": False})
        add(f"rf_kw{i}", messages=CONV["u"], chat_template_kwargs={"response_format": r})
        add(f"rf_tools{i}", messages=CONV["u"], response_format=r, tools=[TOOLS["weather"]])
    add("json_schema", messages=CONV["u"], json_schema={"type": "object"})
    add("grammar", messages=CONV["u"], grammar='root ::= "a"')
    add("grammar_tools", messages=CONV["u"], grammar='root ::= "a"', tools=[TOOLS["weather"]])
    add("no_messages")
    add("messages_str", messages="hi")
    add("messages_msgstr", messages=["hi"])
    add("n2", messages=CONV["u"], n=2)
    for i, v in enumerate(["none", "deepseek", "auto", "bad"]): add(f"rfmt{i}", messages=CONV["multi"], reasoning_format=v)
    # random conversations
    txt = ["Hello", "", "multi\nline", "Ünïcode 日本", "  x ", "{\"a\": 1}", "<b>&amp;</b>", "code:\n```py\nprint('hi')\n```"]
    for i in range(420):
        m = []
        ids = []
        if R.random() < 0.5: m.append({"role": R.choice(["system", "system", "developer"]), "content": R.choice(txt)})
        for _ in range(R.randint(1, 9)):
            r = R.random()
            c = R.choice(txt) if R.random() < 0.85 else [{"type": "text", "text": R.choice(txt)} for _ in range(R.randint(1, 3))]
            if r < 0.4: m.append(U(c))
            elif r < 0.72:
                a = A(c)
                if R.random() < 0.6: a["reasoning_content"] = R.choice(txt)
                if R.random() < 0.5:
                    ids = [f"id{R.randint(0, 6)}" for _ in range(R.randint(1, 4))]
                    a["tool_calls"] = [call(R.choice(["get_weather", "write_file", "ns::f"]), J({R.choice("abcd"): R.choice([1, 2.5, "s", True, None, [1, {"q": "é"}], {}, "x\ny"]) for _ in range(R.randint(0, 3))}), x) for x in ids]
                m.append(a)
                if ids and R.random() < 0.9:
                    order = ids[:]; R.shuffle(order)
                    m += [T(R.choice(txt), x) for x in order]
            elif r < 0.85 and ids: m.append(T(c, R.choice(ids)))
            elif r < 0.93: m.append(S(c))
            else: m.append(U(R.choice(txt)))
        b = {"messages": m}
        if R.random() < 0.45: b["tools"] = R.sample(allt, R.randint(1, 4))
        if R.random() < 0.15: b["response_format"] = R.choice(RF[1:5])
        if R.random() < 0.1: b["add_generation_prompt"] = False
        k = {}
        if R.random() < 0.4: k["enable_thinking"] = R.random() < 0.5
        if R.random() < 0.25: k["drop_thinking"] = R.random() < 0.3
        if R.random() < 0.3: k["reasoning_effort"] = R.choice(["low", "high", "max", 10, 90])
        if k: b["chat_template_kwargs"] = k
        out.append((f"rand{i}", b))
    return out

def generations():
    w = {"messages": [U("What is the weather in Paris and in Rome? Use the tool for both, now.")], "tools": [TOOLS["weather"]], "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 64, "temperature": 0}
    yield "par", w
    yield "one", dict(w, messages=[U("Write 'hello' to /tmp/a.txt with the tool.")], tools=[TOOLS["write"]])
    yield "nested", dict(w, messages=[U("Use the edit tool: replace foo by bar, n=2.")], tools=[TOOLS["nested"]])
    yield "required", dict(w, messages=[U("Say hi")], tool_choice="required")
    yield "think", dict(w, messages=[U("Weather in Oslo? Think in three words, then call the tool.")], chat_template_kwargs={})
    yield "json", {"messages": [U("Give me a JSON object with a=1")], "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 32, "temperature": 0}

if __name__ == "__main__":
    if "gen" not in sys.argv[2:]:
      with open(OUT + "/chat.jsonl", "w") as f:
          n = e = 0
          for name, b in cases():
              code, r = post("/apply-template", b)
              f.write(json.dumps({"name": name, "body": b, "code": code, "res": r}, ensure_ascii=False) + "\n")
              n += 1; e += code != 200
          print(n, "cases,", e, "errors")
    else:
        with open(OUT + "/gen.jsonl", "w") as f:
            for name, b in generations():
                code, r = post("/v1/chat/completions", b)
                raw = None
                c2, p = post("/apply-template", b)
                if c2 == 200: raw = post("/completion", {"prompt": p["prompt"], "n_predict": b["max_tokens"], "temperature": 0, "special": True})[1]
                f.write(json.dumps({"name": name, "body": b, "code": code, "res": r, "raw": raw}, ensure_ascii=False) + "\n")
                print(name, code, json.dumps(r, ensure_ascii=False)[:900], "\nRAW", json.dumps((raw or {}).get("content"), ensure_ascii=False))
