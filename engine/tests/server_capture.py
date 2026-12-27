#!/usr/bin/env python3
"""server_capture.py URL OUTDIR [name-prefix ...]: runs the cases below and stores each raw response (status line, headers,
body as sent) with its request in OUTDIR/<name>.txt. Used on the old server for the reference and on the new one to compare.
The long_* cases only run when named: the old server answers them with an error but then reads the whole prompt anyway."""
import json, os, socket, sys, time
from urllib.parse import urlsplit

MSG = [{"role": "user", "content": "Reply with exactly: Hello there, friend!"}]
OFF = {"chat_template_kwargs": {"enable_thinking": False}}
ON = {"chat_template_kwargs": {"enable_thinking": True}}
NOW = [{"type": "function", "function": {"name": "now", "description": "Current time.", "parameters": {"type": "object", "properties": {}}}}]
ADD = [{"type": "function", "function": {"name": "add", "description": "Add two integers.", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}}]
ANOW = [{"name": "now", "description": "Current time.", "input_schema": {"type": "object", "properties": {}}}]
RNOW = [{"type": "function", "name": "now", "description": "Current time.", "parameters": {"type": "object", "properties": {}}}]
CALL = [{"role": "user", "content": "Call the tool now, without any text before it."}]
def chat(**k): return {"messages": MSG, "temperature": 0, "max_tokens": 8, **OFF, **k}
def comp(**k): return {"prompt": "The capital of France is", "temperature": 0, "n_predict": 8, **k}
def oai(**k): return {"prompt": "The capital of France is", "temperature": 0, "max_tokens": 8, **k}
def P(path, body, **h): return ("POST", path, body, h)
def G(path, **h): return ("GET", path, None, h)
C, K, V = "/v1/chat/completions", "/completion", "/v1/completions"

CASES = {
    # no generation
    "get_health": G("/health"), "get_health_slots": G("/health?include_slots=1"), "get_v1_health": G("/v1/health"),
    "get_models": G("/v1/models"), "get_models_origin": G("/models", Origin="http://example.org"), "get_props": G("/props"), "get_v1_props": G("/v1/props"),
    "get_slots": G("/slots"), "get_slots_list": G("/slots/list"), "get_metrics": G("/metrics"), "get_version": G("/version"),
    "get_lora": G("/lora-adapters"), "get_control_vectors": G("/control-vectors"), "get_sessions": G("/sessions"), "get_list": G("/list"),
    "get_unknown": G("/nope"), "get_api_tags": G("/api/tags"), "get_root_plain": G("/"), "get_chat": G(C), "get_favicon": G("/favicon.ico"),
    "head_health": ("HEAD", "/health", None, {}), "head_root": ("HEAD", "/", None, {}), "head_unknown": ("HEAD", "/nope", None, {}),
    "options_chat": ("OPTIONS", C, None, {"Origin": "http://example.org", "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}),
    "options_unknown": ("OPTIONS", "/nope", None, {}), "delete_chat": ("DELETE", C, None, {}), "put_chat": ("PUT", C, {"a": 1}, {}), "post_unknown": P("/nope", {}), "post_health": P("/health", {}),
    "post_sessions": P("/sessions", {}), "post_all": P("/all", {}), "post_slots0": P("/slots/0?action=none", {}), "post_embedding": P("/embedding", {"content": "x"}), "post_embeddings_v1": P("/v1/embeddings", {"input": "x"}),
    "post_systemone": P("/v1/systemone", {}),
    "tok_plain": P("/tokenize", {"content": "Hello world é 🙂"}), "tok_special": P("/tokenize", {"content": "<｜User｜>hi", "add_special": True}), "tok_pieces": P("/tokenize", {"content": "Hello é🙂", "with_pieces": True}),
    "tok_empty": P("/tokenize", {}), "tok_num": P("/tokenize", {"content": 5}), "tok_mixed": P("/tokenize", {"content": [1, "Hello", 2]}), "tok_bad": P("/tokenize", b"{nope"),
    "detok": P("/detokenize", {"tokens": [19923, 2058]}), "detok_empty": P("/detokenize", {}), "detok_wrong": P("/detokenize", {"tokens": "abc"}), "detok_special": P("/detokenize", {"tokens": [0, 1, 19923]}),
    "tmpl": P("/apply-template", {"messages": MSG}), "tmpl_off": P("/apply-template", {"messages": MSG, **OFF}), "tmpl_tools": P("/apply-template", {"messages": CALL, "tools": NOW}), "tmpl_missing": P("/apply-template", {}),
    "tmpl_prefill": P("/apply-template", {"messages": MSG + [{"role": "assistant", "content": "Hello th"}]}), "tmpl_prefill_off": P("/apply-template", {"messages": MSG + [{"role": "assistant", "content": "Hello th"}], **OFF}),
    "tmpl_prefill_two": P("/apply-template", {"messages": MSG + [{"role": "assistant", "content": "a"}, {"role": "assistant", "content": "b"}], **OFF}), "tmpl_prefill_parts": P("/apply-template", {"messages": MSG + [{"role": "assistant", "content": [{"type": "text", "text": "He"}, {"type": "text", "text": "llo"}]}], **OFF}),
    "tmpl_think_str": P("/apply-template", {"messages": MSG, "chat_template_kwargs": {"enable_thinking": "yes"}}), "tmpl_choice_obj": P("/apply-template", {"messages": CALL, "tools": NOW, "tool_choice": {"type": "function", "function": {"name": "now"}}}),
    "tmpl_choice_none": P("/apply-template", {"messages": CALL, "tools": NOW, "tool_choice": "none"}), "tmpl_effort": P("/apply-template", {"messages": MSG, "reasoning_effort": "low"}), "tmpl_effort_kw": P("/apply-template", {"messages": MSG, "chat_template_kwargs": {"reasoning_effort": "low"}}),
    "tmpl_grammar_tools": P("/apply-template", {"messages": CALL, "tools": NOW, "grammar": "root ::= [a-z]"}), "tmpl_grammar_schema": P("/apply-template", {"messages": MSG, "json_schema": {}, "grammar": "root ::= [a-z]"}),
    "tmpl_rfmt_bad": P("/apply-template", {"messages": MSG, "reasoning_format": "zzz"}), "tmpl_json_schema": P("/apply-template", {"messages": MSG, "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object", "properties": {"a": {"type": "integer"}}}}}}),
    "tmpl_tools_empty": P("/apply-template", {"messages": MSG, "tools": []}), "tmpl_nogen": P("/apply-template", {"messages": MSG, "add_generation_prompt": False}),
    "tmpl_anthropic": P("/v1/messages/count_tokens", {"max_tokens": 5, "messages": [{"role": "user", "content": "w?"}, {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm"}, {"type": "tool_use", "id": "t1", "name": "now", "input": {}}]}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "noon"}]}, {"type": "text", "text": "and?"}]}], "tools": ANOW}),
    "lora_post_empty": P("/lora-adapters", []), "lora_post_bad": P("/lora-adapters", [{"id": 0, "scale": 1}]), "tok_nested": P("/tokenize", {"content": ["a", "b"]}), "err_logprobs_tools": P(C, chat(tools=NOW, logprobs=True, stream=True)),
    "err_json": P(C, b"{nope"), "err_empty": P(C, b""), "err_nomsg": P(C, {}), "err_msgs_str": P(C, {"messages": "x"}), "err_msgs_empty": P(C, {"messages": []}), "err_msg_norole": P(C, {"messages": [{"content": "x"}]}),
    "err_msg_nocontent": P(C, {"messages": [{"role": "user"}], "max_tokens": 1}),
    "err_msg_content_num": P(C, {"messages": [{"role": "user", "content": 5}]}), "err_msg_part": P(C, {"messages": [{"role": "user", "content": [{"type": "zzz", "zzz": 1}]}]}),
    "err_image": P(C, {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]}),
    "err_temp_type": P(C, chat(temperature="hot", max_tokens=1)), "err_tools_obj": P(C, chat(tools={"a": 1})), "err_tool_choice": P(C, chat(tools=NOW, tool_choice="zzz")), "err_top_logprobs": P(C, chat(top_logprobs=3)),
    "err_n2": P(C, chat(n=2)), "err_respfmt": P(C, chat(response_format={"type": "zzz"})), "err_tool_noname": P(C, chat(tools=[{"type": "function", "function": {}}])), "err_tools_type": P(C, chat(tools=[{"type": "zzz"}])),
    "err_array_body": P(C, [1, 2]), "err_json_completion": P(K, b"{nope"), "err_noprompt": P(K, {}), "err_noprompt_v1": P(V, {}), "err_prompt_obj": P(K, {"prompt": {"a": 1}}), "err_prompt_num": P(K, {"prompt": 5}),
    "err_prompt_empty_arr": P(K, {"prompt": []}), "err_n2_v1": P(V, oai(n=2)), "err_echo_v1": P(V, oai(echo=True)), "err_bad_token": P(K, {"prompt": [999999999], "n_predict": 1}),
    "err_msg_anthropic": P("/v1/messages", {}), "err_msg_anthropic_nomax": P("/v1/messages", {"messages": [{"role": "user", "content": 5}]}), "err_resp_noinput": P("/v1/responses", {}), "err_resp_prev": P("/v1/responses", {"input": "x", "previous_response_id": "y"}),
    "count_tokens": P("/v1/messages/count_tokens", {"model": "m", "messages": [{"role": "user", "content": "Hello"}]}),
    "count_tokens_tools": P("/v1/messages/count_tokens", {"model": "m", "system": "Be brief.", "tools": ANOW, "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]}),
    "long_comp": P(K, lambda: {"prompt": [1000] * 1048600, "n_predict": 1}), "long_chat_stream": P(C, lambda: {"messages": [{"role": "user", "content": " a" * 1048700}], "max_tokens": 1, "stream": True}),
    # generations
    "gen_chat": P(C, chat()), "gen_chat_stream": P(C, chat(stream=True)), "gen_chat_stream_usage": P(C, chat(stream=True, stream_options={"include_usage": True}, max_tokens=3)),
    "gen_chat_length": P(C, chat(max_tokens=2, model="my-model")),
    "gen_think": P(C, {"messages": [{"role": "user", "content": "1+1?"}], "temperature": 0, "max_tokens": 32, **ON}), "gen_think_stream": P(C, {"messages": [{"role": "user", "content": "1+1?"}], "temperature": 0, "max_tokens": 32, "stream": True, **ON}),
    "gen_chat_logprobs": P(C, chat(logprobs=True, top_logprobs=2, max_tokens=3)), "gen_chat_logprobs_stream": P(C, chat(logprobs=True, top_logprobs=2, max_tokens=3, stream=True)),
    "gen_chat_stop": P(C, chat(stop=["there"])), "gen_chat_stop_stream": P(C, chat(stop="there", stream=True)),
    "gen_tool": P(C, chat(messages=CALL, tools=NOW, max_tokens=32)), "gen_tool_stream": P(C, chat(messages=CALL, tools=NOW, max_tokens=32, stream=True)),
    "gen_tool_required": P(C, chat(messages=[{"role": "user", "content": "add 2 and 3"}], tools=ADD, tool_choice="required", max_tokens=32, stream=True)),
    "gen_json": P(C, chat(messages=[{"role": "user", "content": "JSON object with key a set to 1"}], response_format={"type": "json_object"}, max_tokens=16)),
    "gen_chat_progress": P(C, chat(messages=[{"role": "user", "content": "Say ok. " * 40}], stream=True, return_progress=True, timings_per_token=True, max_tokens=2, cache_prompt=False)),
    "gen_comp": P(K, comp()), "gen_comp_stream": P(K, comp(stream=True, n_predict=4)), "gen_comp_probs": P(K, comp(n_probs=2, n_predict=2)), "gen_comp_probs_stream": P(K, comp(n_probs=2, n_predict=2, stream=True)),
    "gen_comp_post_probs": P(K, comp(n_probs=2, n_predict=2, post_sampling_probs=True, temperature=1.0, top_k=5, seed=3)), "gen_comp_stop": P(K, comp(stop=["aris"], n_predict=8)), "gen_comp_array": P(K, comp(prompt=["One, two,", "A, B,"], n_predict=2)),
    "gen_comp_zero": P(K, comp(n_predict=0)), "gen_comp_opts": P(K, comp(n_predict=2, seed=-1, temperature=0.7, top_k=40, top_p=0.9, min_p=0.05, samplers=["top_k", "min_p", "temperature"], logit_bias=[[11, -1.5], ["Paris", False]], repeat_penalty=1.1, return_tokens=True, id_slot=0)),
    "gen_comp_fields": P(K, comp(n_predict=2, response_fields=["content", "generation_settings/n_predict"])),
    "gen_v1comp": P(V, oai(max_tokens=3)), "gen_v1comp_stream": P(V, oai(max_tokens=3, stream=True, stream_options={"include_usage": True})), "gen_v1comp_logprobs": P(V, oai(max_tokens=2, logprobs=2)),
    "gen_resp": P("/v1/responses", {"input": "Reply with: Hi", "temperature": 0, "max_output_tokens": 8, **OFF}), "gen_resp_stream": P("/v1/responses", {"input": "Reply with: Hi", "temperature": 0, "max_output_tokens": 32, "stream": True, **ON}),
    "gen_resp_tool_stream": P("/v1/responses", {"input": CALL, "tools": RNOW, "temperature": 0, "max_output_tokens": 32, "stream": True, **OFF}),
    "gen_msg": P("/v1/messages", {"model": "m", "max_tokens": 8, "temperature": 0, "messages": MSG, **OFF}), "gen_msg_stream": P("/v1/messages", {"model": "m", "max_tokens": 32, "temperature": 0, "stream": True, "messages": [{"role": "user", "content": "Reply with: Hi"}], "thinking": {"type": "enabled", "budget_tokens": 1024}}),
    "gen_msg_tool": P("/v1/messages", {"model": "m", "max_tokens": 32, "temperature": 0, "messages": CALL, "tools": ANOW, **OFF}), "gen_msg_tool_stream": P("/v1/messages", {"model": "m", "max_tokens": 32, "temperature": 0, "stream": True, "messages": CALL, "tools": ANOW, **OFF}),
}

def raw(url, method, path, body, headers, timeout=600):
    u = urlsplit(url); s = socket.create_connection((u.hostname, u.port or 80), timeout=timeout)
    if callable(body): body = body()
    if isinstance(body, dict) and any(x in path for x in ("completion", "responses", "messages", "infill")) and "count" not in path:
        if not any(k in body for k in ("max_tokens", "n_predict", "max_output_tokens")): body = {**body, "max_tokens": 1} # the old server accepts more than one would think
    data = b"" if body is None else body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
    h = {"Host": u.netloc, "Connection": "close", **headers}
    if body is not None: h.update({"Content-Type": "application/json", "Content-Length": str(len(data))})
    s.sendall((f"{method} {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in h.items()) + "\r\n").encode() + data)
    out = b""
    while True:
        try: b = s.recv(1 << 16)
        except ConnectionError: break
        if not b: break
        out += b
    s.close()
    return out, data

if __name__ == "__main__":
    url, out = sys.argv[1].rstrip("/"), sys.argv[2]; pre = sys.argv[3:]
    os.makedirs(out, exist_ok=True)
    for name, (m, path, body, h) in CASES.items():
        if name.startswith('long_') and name not in pre: continue
        if pre and not any(name == p or (p.endswith("*") and name.startswith(p[:-1])) for p in pre): continue
        t = time.time()
        try: r, data = raw(url, m, path, body, h)
        except Exception as e: r, data = repr(e).encode(), b""
        head = f"# {m} {path} {json.dumps(h)}\n# {data[:2000].decode(errors='replace')}\n# {time.time() - t:.3f} s\n"
        open(f"{out}/{name}.txt", "wb").write(head.encode() + r)
        print(f"{name:28} {time.time() - t:7.2f} s  {r[:60]!r}", flush=True)
