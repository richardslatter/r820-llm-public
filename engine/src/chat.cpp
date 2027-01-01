#include "chat.h"
#include "text_schema.h"
#include <algorithm>
#include <array>
#include <random>

namespace rx {
namespace {

constexpr std::string_view IMG = IMAGE_MARK;

[[noreturn]] void fail(const std::string & m) { throw std::runtime_error(m); }

bool starts(std::string_view s, std::string_view p) { return s.substr(0, p.size()) == p; }

// ---------------------------------------------------------------- the template
// The served Jinja template (tools/ds1214-official.jinja) as code, in its order. Values follow the template engine:
// a missing field and null are both "none", concatenated as "".

// a field, nullptr if it is missing or null
const Json * get(const Json & o, std::string_view k) { const Json * p = o.find(k); return p && !p->is_null() ? p : nullptr; }

bool truthy(const Json * p) {
    if (!p) return false;
    switch (p->type()) {
        case Json::Null: return false;
        case Json::Bool: return p->as_bool();
        case Json::Int: case Json::Real: return p->as_num() != 0;
        case Json::Str: return !p->as_str().empty();
        default: return p->size() > 0;
    }
}

// Numbers keep all their digits: a tool call must read back as the model wrote it
void to_json(std::string & o, const Json & j) {
    switch (j.type()) {
        case Json::Arr: {
            o += '['; bool sep = false;
            for (const Json & x : j.arr()) { if (sep) o += ", "; sep = true; to_json(o, x); }
            o += ']'; break;
        }
        case Json::Obj: {
            o += '{'; bool sep = false;
            for (const auto & [k, v] : j.obj()) { if (sep) o += ", "; sep = true; Json::quote(o, k); o += ": "; to_json(o, v); }
            o += '}'; break;
        }
        default: o += j.dump();
    }
}
std::string to_json(const Json & j) { std::string o; to_json(o, j); return o; }

std::string repr(const Json & j);
std::string text(const Json * p) { // the value printed or concatenated
    if (!p || p->is_null()) return {};
    switch (p->type()) {
        case Json::Str: return p->as_str();
        case Json::Bool: return p->as_bool() ? "True" : "False";
        case Json::Real: {
            std::string s = std::to_string(p->as_num());
            s.erase(s.find_last_not_of('0') + 1);
            if (s.back() == '.') s += '0';
            return s;
        }
        case Json::Int: return p->dump();
        default: return repr(*p);
    }
}
std::string repr(const Json & j) {
    if (j.is_null()) return "None";
    if (j.is_str()) return j.as_str().find('\'') == std::string::npos ? "'" + j.as_str() + "'" : to_json(j);
    if (!j.is_arr() && !j.is_obj()) return text(&j);
    std::string o; bool sep = false;
    if (j.is_arr()) { o = "["; for (const Json & x : j.arr()) { if (sep) o += ", "; sep = true; o += repr(x); } return o + "]"; }
    o = "{"; for (const auto & [k, v] : j.obj()) { if (sep) o += ", "; sep = true; o += repr(Json(k)) + ": " + repr(v); }
    return o + "}";
}
std::string text_or_empty(const Json * p) { return truthy(p) ? text(p) : std::string(); }

std::string qualified_name(const Json * name, const Json * ns) {
    if (ns && ns->is_obj()) ns = get(*ns, "name");
    std::string n = text(name), space = text(ns);
    bool has = ns != nullptr;
    if (const size_t k = n.find("::"); k != std::string::npos) {
        if (has && space != n.substr(0, k)) fail("Conflicting tool namespaces: " + space + " != " + n.substr(0, k));
        has = true; space = n.substr(0, k); n.erase(0, k + 2);
    }
    if (n.find("::") != std::string::npos) fail("Tool name must not contain '::': " + n);
    if (has && space.find("::") != std::string::npos) fail("Tool namespace must not contain '::': " + space);
    return has ? space + "::" + n : n;
}

void render_tools(std::string & o, const Json & tools) {
    o += "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<\xfe｜DSML｜ calls>\" block like the following:\n\n"
         "<\xfe｜DSML｜ calls>\n<\xfe｜DSML｜ invoke name=\"$TOOL_NAME\">\n<\xfe｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</\xfe｜DSML｜ parameter>\n...\n"
         "</\xfe｜DSML｜ invoke>\n<\xfe｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</\xfe｜DSML｜ invoke>\n</\xfe｜DSML｜ calls>\n\n"
         "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
         "If thinking_mode is enabled (triggered by \xfe<think>), you MUST output your complete reasoning inside \xfe<think>...\xfe</think> BEFORE any tool calls or final response.\n\n"
         "Otherwise, output directly after \xfe</think> with tool calls or final response.\n\n### Available Tool Schemas\n\n";
    bool line = false;
    for (const Json & tool : tools.arr()) {
        const Json * f = tool.find("function");
        const Json & fn = f ? *f : tool;
        const Json * ns = get(tool, "namespace");
        if (!ns) ns = get(fn, "namespace");
        const Json * about = ns && ns->is_obj() && truthy(get(*ns, "description")) ? get(*ns, "description") : nullptr;
        const std::string name = qualified_name(get(fn, "name"), ns);
        if (line) o += '\n';
        line = true;
        o += '{'; bool sep = false;
        const auto field = [&](std::string_view k, const Json & v) { if (sep) o += ", "; sep = true; Json::quote(o, k); o += ": "; to_json(o, v); };
        for (const auto & [k, v] : fn.obj()) {
            if (k == "namespace") continue;
            if (k == "name") field(k, Json(name));
            else if (k == "description" && about) field(k, Json(text(about) + "\n" + text_or_empty(&v)));
            else field(k, v);
        }
        if (!fn.has("name")) field("name", Json(name));
        if (!fn.has("description") && about) field("description", Json(text(about) + "\n"));
        o += '}';
    }
    o += "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
}

struct Vars { // the variables the template sees, nullptr: not defined
    const Json * messages, * tools, * response_format, * thinking_mode, * thinking, * enable_thinking, * reasoning_effort, * drop_thinking, * add_generation_prompt;
};

const Json NONE_TEXT("None"), EMPTY_TEXT(""), EMPTY_OBJECT = Json::object();

struct Block { // one content block of a user message
    const Json * raw = nullptr;                          // as sent, or
    const Json * content = nullptr, * id = nullptr;      // a tool result, or
    const Json * plain = nullptr;                        // the text of a message
    bool varies = false;                                 // what stands before it is the same in other chats
    std::string type() const { return raw ? text(raw->is_obj() ? get(*raw, "type") : nullptr) : content ? "tool_result" : "text"; }
    const Json * result() const { return raw ? get(*raw, "content") : content; }
    std::string result_id() const { return text(raw ? get(*raw, "tool_use_id") : id); }
    std::string body() const { return text_or_empty(raw ? get(*raw, "text") : plain); }
};

struct Message {
    const Json * j;
    std::string role;
    std::vector<Block> blocks; // user only
    const Json * tools, * response_format;
    const Json * field(std::string_view k) const { return get(*j, k); }
};

bool is_image(const std::string & t) { return t == "image" || t == "image_url"; }

using Urls = std::vector<std::string>;
std::string image_mark(const Json & block, Urls & urls) { // stands for the picture until the text is complete: text of a message may hold IMG too
    const Json * u = get(block, "image_url"); if (u && u->is_obj()) u = get(*u, "url");
    urls.push_back(u && u->is_str() ? u->as_str() : ""); return "\xff" + std::to_string(urls.size() - 1) + "\xff";
}

int last_user_turn(const std::vector<Message> & msgs) {
    int last = -1;
    for (size_t i = 0; i < msgs.size(); ++i) {
        const Message & m = msgs[i];
        bool turn = m.role == "system" && i > 0;
        if (m.role == "user") turn = m.blocks.empty() || std::any_of(m.blocks.begin(), m.blocks.end(), [](const Block & b) { const std::string t = b.type(); return t == "text" || is_image(t); });
        if (turn) last = (int) i;
    }
    return last;
}

std::string joined_text(const Json & blocks, Urls & urls) {
    std::string o; bool sep = false;
    for (const Json & b : blocks.arr()) {
        const std::string t = text(b.is_obj() ? get(b, "type") : nullptr);
        std::string s;
        if (t == "text") { s = text_or_empty(get(b, "text")); }
        else if (is_image(t)) s = image_mark(b, urls);
        else continue;
        if (sep) o += "\n\n";
        sep = true; o += s;
    }
    return o;
}

void render_result(std::string & o, const Json * content, Urls & urls) {
    o += "<tool_result>";
    if (content && content->is_arr()) {
        bool sep = false;
        for (const Json & s : content->arr()) {
            if (sep) o += "\n\n";
            sep = true;
            const std::string t = text(s.is_obj() ? get(s, "type") : nullptr);
            if (t == "text") o += text_or_empty(get(s, "text"));
            else if (is_image(t)) o += image_mark(s, urls);
            else o += "[Unsupported " + t + "]";
        }
    }
    else o += text(content);
    o += "</tool_result>";
}

std::string grounded(std::string s) { // the eight markers the model writes around places in a picture
    for (const char * m : {"<｜/polygon｜>", "<｜polygon｜>", "<｜/point｜>", "<｜point｜>", "<｜/box｜>", "<｜box｜>", "<｜/ref｜>", "<｜ref｜>"})
        if (size_t k = s.find(m); k != s.npos) {
            std::string o; size_t from = 0; o.reserve(s.size() + s.size() / 8);
            for (; k != s.npos; k = s.find(m, from + strlen(m))) { o.append(s, from, k - from) += '\xfe'; from = k; }
            s = std::move(o.append(s, from));
        }
    return s;
}

void render_calls(std::string & o, const Json & calls) {
    o += "\n\n<\xfe｜DSML｜ calls>\n";
    for (const Json & tc : calls.arr()) {
        const Json * f = tc.find("function");
        const Json & fn = f ? *f : tc;
        const Json * args = fn.find("arguments");
        std::string params;
        const auto param = [&](const std::string & k, const Json & v) {
            params += "<\xfe｜DSML｜ parameter name=\"" + grounded(k) + "\" string=\"" + (v.is_str() ? "true" : "false") + "\">";
            params += grounded(v.is_str() ? v.as_str() : to_json(v));
            params += "</\xfe｜DSML｜ parameter>\n";
        };
        if (!args) fail("a tool call has no arguments");
        if (args->is_obj()) for (const auto & [k, v] : args->obj()) param(k, v);
        else param("arguments", *args);
        if (params.empty()) params = "\n";
        const Json * ns = truthy(get(tc, "namespace")) ? get(tc, "namespace") : get(fn, "namespace");
        o += "<\xfe｜DSML｜ invoke name=\"" + qualified_name(get(fn, "name"), ns) + "\">\n" + params + "</\xfe｜DSML｜ invoke>\n";
    }
    o += "</\xfe｜DSML｜ calls>";
}

std::string render(const Vars & v, Urls & urls) {
    urls.clear();
    bool thinking;
    if (v.thinking_mode && !v.thinking_mode->is_null()) {
        const std::string m = text(v.thinking_mode);
        if (!v.thinking_mode->is_str() || (m != "chat" && m != "thinking")) fail("Invalid thinking_mode `" + m + "`, should be \"chat\" or \"thinking\"");
        thinking = m == "thinking";
    }
    else if (v.thinking && !v.thinking->is_null() && !v.thinking->is_str()) thinking = truthy(v.thinking);
    else if (v.enable_thinking && !v.enable_thinking->is_null()) thinking = truthy(v.enable_thinking);
    else thinking = !(v.reasoning_effort && v.reasoning_effort->is_str() && v.reasoning_effort->as_str() == "none");

    const bool drop_thinking = !v.drop_thinking || v.drop_thinking->is_null() || truthy(v.drop_thinking);
    const bool generate = truthy(v.add_generation_prompt);

    int64_t budget = 0;
    const Json high("high"), * effort = v.reasoning_effort && !v.reasoning_effort->is_null() ? v.reasoning_effort : &high;
    if (effort->is_str()) {
        static const std::pair<const char *, int> map[] = {{"none", 75}, {"minimal", 50}, {"low", 50}, {"medium", 75}, {"high", 75}, {"xhigh", 75}, {"max", 100}};
        for (const auto & [k, b] : map) if (effort->as_str() == k) budget = b;
    }
    else if (effort->is_int()) budget = effort->as_int();
    if (budget < 1 || budget > 100) fail("Invalid reasoning effort: " + text(effort) + ", should be int within [1,100] or one of \"low\", \"high\", \"max\"");

    // 1. tool results and consecutive user turns become blocks of one user message
    std::vector<Message> msgs;
    if (v.messages && !v.messages->is_null()) for (const Json & msg : v.messages->arr()) {
        if (!msg.is_obj()) fail("a message is not an object");
        const std::string role = text(get(msg, "role"));
        const Json * content = get(msg, "content"), * given = get(msg, "content_blocks");
        if (role == "user" && given) content = given;
        else if (role == "tool" && truthy(given) && !(content && content->is_str())) content = given;
        const bool is_blocks = content && content->is_arr();
        Message * prev = msgs.empty() ? nullptr : &msgs.back();
        std::vector<Block> blocks;
        const auto add_raw = [&](const Json & a) { for (const Json & b : a.arr()) { blocks.emplace_back(); blocks.back().raw = &b; } };
        if (role == "tool") {
            Block b;
            b.content = is_blocks ? content : !content && msg.has("content") ? &NONE_TEXT : truthy(content) ? content : &EMPTY_TEXT;
            b.id = get(msg, "tool_call_id");
            if (prev && prev->role == "user") prev->blocks.push_back(b);
            else msgs.push_back({&EMPTY_OBJECT, "user", {b}, nullptr, nullptr});
        }
        else if (role == "user") {
            if (is_blocks && content->size() == 0 && given && get(msg, "content") && get(msg, "content")->is_str()) { blocks.emplace_back(); blocks.back().plain = get(msg, "content"); }
            else if (is_blocks) add_raw(*content);
            else { blocks.emplace_back(); blocks.back().plain = content ? content : &EMPTY_TEXT; }
            if (prev && prev->role == "user" && !prev->field("task")) prev->blocks.insert(prev->blocks.end(), blocks.begin(), blocks.end());
            else msgs.push_back({&msg, role, std::move(blocks), get(msg, "tools"), get(msg, "response_format")});
        }
        else msgs.push_back({&msg, role, {}, get(msg, "tools"), get(msg, "response_format")});
    }

    // tools and response format belong to a leading system message
    if (truthy(v.tools) || truthy(v.response_format)) {
        if (msgs.empty() || msgs[0].role != "system") msgs.insert(msgs.begin(), {&EMPTY_OBJECT, "system", {}, nullptr, nullptr});
        if (truthy(v.tools) && !truthy(msgs[0].tools)) msgs[0].tools = v.tools;
        if (truthy(v.response_format) && !truthy(msgs[0].response_format)) msgs[0].response_format = v.response_format;
    }

    // 2. tool results in the order of the calls they answer
    std::vector<std::string> ids;
    for (Message & m : msgs) {
        if (m.role == "assistant" && truthy(m.field("tool_calls"))) {
            ids.clear();
            for (const Json & tc : m.field("tool_calls")->arr()) {
                const Json * id = get(tc, "id"), * fn = get(tc, "function");
                ids.push_back(truthy(id) ? text(id) : fn && fn->is_obj() ? text(get(*fn, "id")) : "");
            }
        }
        else if (m.role == "user") {
            std::vector<std::pair<size_t, Block>> results;
            for (const Block & b : m.blocks) {
                if (b.type() != "tool_result") continue;
                size_t order = 0; const std::string id = b.result_id();
                for (size_t i = 0; i < ids.size(); ++i) if (!ids[i].empty() && ids[i] == id) order = i;
                results.emplace_back(order, b);
            }
            if (results.size() < 2) continue;
            std::stable_sort(results.begin(), results.end(), [](auto & a, auto & b) { return a.first < b.first; });
            size_t k = 0;
            for (Block & b : m.blocks) if (b.type() == "tool_result") b = results[k++].second;
        }
    }

    // A harness's own blocks after the first words of a chat go before them: they are the same in every chat, the words are not.
    // The last one (the time) is not
    for (Message & m : msgs) {
        if (m.role == "system") continue;
        if (m.role != "user") break;
        const auto own = [](const Block & b) {
            if (b.type() != "text") return false;
            const std::string s = b.body(), end = "</system-reminder>"; const size_t z = s.find_last_not_of(" \n");
            return s.starts_with("<system-reminder>") && z != s.npos && std::string_view(s).substr(0, z + 1).ends_with(end);
        };
        const auto a = std::find_if(m.blocks.begin(), m.blocks.end(), own), z = std::find_if_not(a, m.blocks.end(), own);
        if (z - a > 1) { z[-1].varies = true; std::rotate(m.blocks.begin(), a, z); }
        break;
    }

    // reasoning is dropped before the last user turn, unless there are tools; with it go messages of unknown roles
    int last_user = last_user_turn(msgs);
    const bool drop = drop_thinking && std::none_of(msgs.begin(), msgs.end(), [](const Message & m) { return truthy(m.tools); });
    if (thinking && drop) {
        std::vector<Message> kept;
        for (size_t i = 0; i < msgs.size(); ++i) {
            const std::string & r = msgs[i].role;
            if (r == "user" || r == "system" || r == "tool" || r == "latest_reminder" || r == "direct_search_results" || r == "assistant" || (int) i >= last_user) kept.push_back(msgs[i]);
        }
        if (kept.size() != msgs.size()) { msgs = std::move(kept); last_user = last_user_turn(msgs); }
    }

    // 3. the text
    std::string o = "\xfe<｜begin▁of▁sentence｜>";
    for (size_t i = 0; i < msgs.size(); ++i) {
        const Message & m = msgs[i];
        const bool last = i + 1 == msgs.size();
        const Json * content = m.field("content");
        if (m.role != "user" && !(content && content->is_str()) && truthy(m.field("content_blocks"))) content = m.field("content_blocks");
        Json joined;
        if (content && content->is_arr()) { joined = Json(joined_text(*content, urls)); content = &joined; }
        const Json * task = m.field("task");

        if (i == 0) {
            if (thinking || m.role == "system") o += "\xfe<｜System｜>";
            if (thinking) o += "Reasoning Effort: " + std::to_string(budget) + " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
        }
        if (m.role == "system") {
            if (i > 0) o += "\xfe<｜System｜>";
            o += text_or_empty(content);
            if (truthy(m.tools)) { o += "\n\n"; render_tools(o, *m.tools); }
            if (truthy(m.response_format)) { o += "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n"; to_json(o, *m.response_format); }
        }
        else if (m.role == "user") {
            o += "\xfe<｜User｜>";
            for (size_t k = 0; k < m.blocks.size(); ++k) {
                const Block & b = m.blocks[k];
                const std::string t = b.type();
                if (k) o += "\n\n";
                if (b.varies) o += '\xfe';
                if (t == "text") o += b.body();
                else if (is_image(t)) o += image_mark(*b.raw, urls);
                else if (t == "tool_result") render_result(o, b.result(), urls);
                else o += "[Unsupported " + t + "]";
            }
        }
        else if (m.role == "latest_reminder") o += "\xfe<｜latest_reminder｜>" + text(content);
        else if (m.role == "assistant") {
            const bool after_task = i > 0 && msgs[i - 1].field("task");
            if (thinking && !after_task && (!drop || (int) i > last_user)) {
                const Json * rc = m.field("reasoning_content");
                o += grounded(text_or_empty(rc ? rc : m.field("thinking"))) + "\xfe</think>";
            }
            o += grounded(text_or_empty(content));
            if (truthy(m.field("tool_calls"))) render_calls(o, *m.field("tool_calls"));
            if (!truthy(m.field("wo_eos"))) o += "\xfe<｜end▁of▁sentence｜>";
        }
        else fail("Unknown role: " + m.role);

        if (!last && msgs[i + 1].role != "assistant" && msgs[i + 1].role != "latest_reminder") continue;
        if (task) {
            const std::string t = text(task);
            static const char * const tasks[] = {"action", "query", "authority", "domain", "title", "read_url"};
            if (std::none_of(std::begin(tasks), std::end(tasks), [&](const char * x) { return t == x; })) fail("Invalid task: '" + t + "'");
            if (t == "action") o += thinking ? "\xfe<｜Assistant｜>\xfe<think>" : "\xfe<｜Assistant｜>\xfe</think>";
            o += "\xfe<｜" + t + "｜>";
        }
        else if ((m.role == "user" || (m.role == "system" && i > 0)) && (generate || !last))
            o += thinking && (!drop || (int) i >= last_user) ? "\xfe<｜Assistant｜>\xfe<think>" : "\xfe<｜Assistant｜>\xfe</think>";
    }
    return o;
}

// ---------------------------------------------------------------- what the old server did to a request before the template

const char * type_name(const Json & j) {
    static const char * const n[] = {"null", "boolean", "number", "number", "string", "array", "object"};
    return n[j.type()];
}
const std::string & want_string(const Json & j) { if (!j.is_str()) fail(std::string("type must be string, but is ") + type_name(j)); return j.as_str(); }
const Json & want(const Json & o, const char * k) { const Json * p = o.find(k); if (!p) fail(std::string("key '") + k + "' not found"); return *p; }

void check_content(const Json & messages) {
    if (messages.is_null()) fail("'messages' is required");
    if (!messages.is_arr()) fail("Expected 'messages' to be an array");
    for (const Json & m : messages.arr()) {
        const Json * r = get(m, "role");
        const bool assistant = r && r->is_str() && r->as_str() == "assistant";
        const Json * content = m.find("content");
        if (!assistant && !content) fail("All non-assistant messages must contain 'content'");
        if (assistant && !content) { if (!m.has("tool_calls")) fail("Assistant message must contain either 'content' or 'tool_calls'!"); continue; }
        if (content->is_str() || content->is_null()) continue;
        if (!content->is_arr()) fail("Expected 'content' to be a string or an array");
        for (const Json & p : content->arr()) {
            const Json * t = get(p, "type");
            const std::string type = t && t->is_str() ? t->as_str() : "";
            if (type == "input_audio") fail("audio input is not supported - hint: if this is unexpected, you may need to provide the mmproj");
            if (type != "text" && type != "image_url") fail("unsupported content[].type");
        }
    }
}

// {role, content as one string, reasoning_content, tool_call_id, tool_calls with parsed arguments}; other fields are dropped
Json normal_message(const Json & m) {
    if (!m.is_obj()) fail("Expected 'message' to be an object, got " + m.dump());
    Json out = Json::object();
    if (!m.has("role")) fail("Missing 'role' in message: " + m.dump());
    const std::string & role = want_string(m.at("role"));
    out["role"] = role == "developer" ? "system" : role;
    std::string content; const Json * parts = nullptr; // user arrays keep their parts so reminders can be hoisted and pictures stay apart
    if (const Json * c = get(m, "content")) {
        if (c->is_str()) content = c->as_str();
        else if (std::any_of(c->arr().begin(), c->arr().end(), [](const Json & p) { return text(get(p, "type")) == "image_url"; })) parts = c;
        else if (role == "user" && !c->arr().empty()) { for (const Json & p : c->arr()) want_string(want(p, "text")); parts = c; }
        else for (const Json & p : c->arr()) { if (&p != &c->arr()[0]) content += "\n\n"; content += want_string(want(p, "text")); }
    }
    out["content"] = parts ? *parts : Json(std::move(content));
    if (const Json * tcs = m.find("tool_calls"); tcs && !tcs->is_null()) {
        Json calls = Json::array();
        if (!tcs->is_arr()) fail("type must be array, but is " + std::string(type_name(*tcs)));
        for (const Json & tc : tcs->arr()) {
            if (!tc.has("type")) fail("Missing tool call type: " + tc.dump());
            if (!(tc.at("type") == Json("function"))) fail("Unsupported tool call type: " + tc.dump());
            if (!tc.has("function")) fail("Missing tool call function: " + tc.dump());
            const Json & fc = tc.at("function");
            if (!fc.has("name")) fail("Missing tool call name: " + tc.dump());
            Json fn = Json::object(), call = Json::object();
            fn["name"] = want_string(fc.at("name"));
            fn["arguments"] = want(fc, "arguments");
            call["function"] = std::move(fn);
            if (const Json * id = tc.find("id"); id && !id->is_null()) call["id"] = want_string(*id);
            calls.push(std::move(call));
        }
        if (calls.size()) out["tool_calls"] = std::move(calls);
    }
    for (const char * k : {"reasoning_content", "tool_call_id"})
        if (const Json * p = m.find(k); p && !p->is_null() && !want_string(*p).empty()) out[k] = *p;
    if (const Json * p = m.find("reasoning"); p && p->is_str() && !p->as_str().empty() && !out.has("reasoning_content")) out["reasoning_content"] = *p; // some clients' name for it
    if (const Json * p = m.find("name"); p && !p->is_null()) want_string(*p);
    return out;
}

Json normal_tools(const Json & tools) {
    Json out;
    if (tools.is_null()) return out;
    try {
        if (!tools.is_arr()) fail("Expected 'tools' to be an array, got " + tools.dump());
        for (const Json & t : tools.arr()) {
            if (!t.has("type")) fail("Missing tool type: " + t.dump());
            if (!(t.at("type") == Json("function"))) fail("Unsupported tool type: " + t.dump());
            if (!t.has("function")) fail("Missing tool function: " + t.dump());
            const Json & f = t.at("function");
            Json fn = Json::object(), tool = Json::object();
            fn["name"] = want_string(want(f, "name"));
            const Json * desc = f.find("description");
            fn["description"] = desc && !desc->is_null() ? want_string(*desc) : "";
            fn["parameters"] = f.has("parameters") ? f.at("parameters") : Json::object();
            tool["type"] = "function";
            tool["function"] = std::move(fn);
            out.push(std::move(tool));
        }
    }
    catch (const std::exception & e) { fail(std::string("Failed to parse tools: ") + e.what()); }
    return out;
}

} // namespace

ChatPrompt render_chat(const ChatRequest & r) {
    if (r.response_format.is_obj()) {
        const Json * t = get(r.response_format, "type");
        if (t && t->is_str() && t->as_str() != "" && t->as_str() != "text" && t->as_str() != "json_object" && t->as_str() != "json_schema")
            fail("response_format type must be one of \"text\" or \"json_object\", but got: " + t->as_str());
    }
    check_content(r.messages);
    Json messages = Json::array();
    try { for (const Json & m : r.messages.arr()) messages.push(normal_message(m)); }
    catch (const std::exception & e) { fail(std::string("Failed to parse messages: ") + e.what()); }
    const Json tools = normal_tools(r.tools);
    if (r.tool_choice.is_str() && r.tool_choice.as_str() != "auto" && r.tool_choice.as_str() != "none" && r.tool_choice.as_str() != "required")
        fail("Invalid tool_choice: " + r.tool_choice.as_str());

    Json enable(true);
    if (const Json * p = r.kwargs.find("enable_thinking")) {
        if (p->is_str()) fail("invalid type for \"enable_thinking\" (expected boolean, got string)");
        if (p->is_bool()) enable = *p;
    }
    // a final assistant message is continued
    const bool prefill = messages.size() && messages.arr().back().at("role").as_str() == "assistant";
    std::string begun;
    if (prefill) {
        const Json & last = r.messages.arr().back();
        if (const Json * c = get(last, "content")) {
            if (c->is_str()) begun = c->as_str(); else for (const Json & p : c->arr()) begun += p.at("text").as_str();
        }
        messages.arr().pop_back();
        if (messages.size() && messages.arr().back().at("role").as_str() == "assistant") fail("Cannot have 2 or more assistant messages at the end of the list.");
        if (enable.as_bool()) fail("Assistant response prefill is incompatible with enable_thinking.");
    }
    for (Json & m : messages.arr()) {
        if (!m.has("tool_calls")) continue;
        for (Json & tc : m["tool_calls"].arr()) {
            Json & a = tc["function"]["arguments"];
            if (!a.is_str()) continue;
            Json x = a;
            try { for (int i = 0; i < 2 && x.is_str(); ++i) x = Json::parse(x.as_str()); } catch (const JsonError &) {}
            if (x.is_obj()) a = std::move(x); // else: shown as the text it is
        }
    }

    const Json on(true);
    const Json * const generate = r.add_generation_prompt || prefill ? &on : nullptr;
    const Json * kind = r.response_format.find("type");
    const bool json = kind && (*kind == Json("json_object") || *kind == Json("json_schema"));
    Vars v{&messages, tools.is_null() ? nullptr : &tools, json ? &r.response_format : nullptr, nullptr, nullptr, &enable, nullptr, nullptr, generate};
    Urls urls;
    if (r.kwargs.is_obj() && r.kwargs.size()) {
        render(v, urls); // the old server rendered without the kwargs first; an error there was an error
        const auto set = [&](const char * k, const Json * & p) { if (const Json * x = r.kwargs.find(k)) p = x; };
        set("messages", v.messages); set("tools", v.tools); set("response_format", v.response_format); set("thinking_mode", v.thinking_mode);
        set("thinking", v.thinking); set("enable_thinking", v.enable_thinking); set("reasoning_effort", v.reasoning_effort); set("drop_thinking", v.drop_thinking);
        if (!generate) set("add_generation_prompt", v.add_generation_prompt);
    }
    ChatPrompt p;
    const std::string t = render(v, urls);
    static const char * const marked[] = {"｜DSML｜", "<think>", "</think>", "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜System｜>", "<｜User｜>", "<｜Assistant｜>", "<｜latest_reminder｜>", "<｜action｜>", "<｜query｜>", "<｜authority｜>", "<｜domain｜>", "<｜title｜>", "<｜read_url｜>",
        "<｜/polygon｜>", "<｜polygon｜>", "<｜/point｜>", "<｜point｜>", "<｜/box｜>", "<｜box｜>", "<｜/ref｜>", "<｜ref｜>"};
    for (size_t from = 0, k; from <= t.size(); from = k + 1) { // the marks become the format's token
        k = std::min(t.find_first_of("\xfe\xff", from), t.size()); p.text.append(t, from, k - from);
        if (k < t.size() && t[k] == '\xfe') { for (const char * m : marked) if (t.compare(k + 1, strlen(m), m) == 0) p.special.emplace_back(p.text.size(), strlen(m)); if (t.compare(k + 1, 17, "<system-reminder>") == 0) p.fixed = p.text.size(); continue; }
        const size_t e = k < t.size() ? t.find('\xff', k + 1) : t.npos, i = e != t.npos && e - k > 1 && e - k < 8 && t.find_first_not_of("0123456789", k + 1) == e ? std::stoul(t.substr(k + 1, e - k - 1)) : urls.size();
        if (i < urls.size()) { p.images.push_back({p.text.size(), urls[i]}); p.text += IMG; k = e; } else if (k < t.size()) p.text += t[k];
    }
    p.thinking_open = p.text.ends_with("<think>") && begun.find("</think>") == std::string::npos;
    p.text += begun;
    return p;
}

// ---------------------------------------------------------------- generated text

namespace {

constexpr std::string_view THINK = "<think>", THINK_END = "</think>", TAG = "<｜DSML｜", TAG_END = "</｜DSML｜",
                           CALLS = "<｜DSML｜ calls>", VALUE_END = "</｜DSML｜ parameter>";

bool space(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

// how many bytes at the end of s could be the start of m
size_t begun(std::string_view s, std::string_view m) {
    for (size_t n = std::min(s.size(), m.size() - 1); n > 0; --n) if (s.substr(s.size() - n) == m.substr(0, n)) return n;
    return 0;
}

// bytes of a character cut at the end of s
size_t cut_char(std::string_view s) {
    for (size_t n = 1; n <= 3 && n <= s.size(); ++n) {
        const unsigned char c = (unsigned char) s[s.size() - n];
        if (c < 0x80) return 0;
        if (c >= 0xc0) return (c >= 0xf0 ? 4u : c >= 0xe0 ? 3u : 2u) > n ? n : 0;
    }
    return 0;
}

// Follows a JSON array or object byte by byte, so that it can be passed on while it grows
class JsonScan {
    enum S : uint8_t { Value, ValueOrEnd, Key, KeyOrEnd, Colon, Next, String, Escape, Hex, Word } s_ = Value;
    std::string open_; // { and [
    bool key_ = false; // the string is a key
    int hex_ = 0; std::string word_;
    static bool number(const std::string & w) { try { return Json::parse(w).is_num(); } catch (const JsonError &) { return false; } }
    static bool word_ok(const std::string & v, bool whole) {
        for (const char * w : {"true", "false", "null"}) if (whole ? v == w : starts(w, v)) return true;
        return number(v) || (!whole && number(v + "0"));
    }
    bool close(char c) {
        if (open_.empty() || open_.back() != (c == '}' ? '{' : '[')) return false;
        open_.pop_back(); s_ = Next; return true;
    }
public:
    bool done() const { return open_.empty() && s_ == Next; }
    bool in_string() const { return s_ == String; }
    bool feed(char c) { // false: not JSON, and nothing has changed
        switch (s_) {
            case String:
                if (c == '"') s_ = key_ ? Colon : Next;
                else if (c == '\\') s_ = Escape;
                return (unsigned char) c >= 0x20;
            case Escape:
                if (!c || !strchr("\"\\/bfnrtu", c)) return false;
                s_ = c == 'u' ? Hex : String; hex_ = 0;
                return true;
            case Hex:
                if (!isxdigit((unsigned char) c)) return false;
                if (++hex_ == 4) s_ = String;
                return true;
            case Word:
                if (c != ',' && c != ']' && c != '}' && !space(c)) {
                    if (word_.size() > 400 || !word_ok(word_ + c, false)) return false;
                    word_ += c;
                    return true;
                }
                if (!word_ok(word_, true)) return false;
                s_ = Next; break;
            default: break;
        }
        if (c == ' ' || c == '\n' || c == '\t' || c == '\r') return true;
        switch (s_) {
            case ValueOrEnd: if (c == ']') return close(c); [[fallthrough]];
            case Value:
                if (c == '{') { open_ += c; s_ = KeyOrEnd; }
                else if (c == '[') { open_ += c; s_ = ValueOrEnd; }
                else if (c == '"') { s_ = String; key_ = false; }
                else { if (!word_ok(std::string(1, c), false)) return false; word_ = c; s_ = Word; }
                return true;
            case KeyOrEnd: if (c == '}') return close(c); [[fallthrough]];
            case Key: if (c != '"') return false; s_ = String; key_ = true; return true;
            case Colon: if (c != ':') return false; s_ = Value; return true;
            case Next:
                if (open_.empty()) return false;
                if (c == ',') { s_ = open_.back() == '{' ? Key : Value; return true; }
                return (c == '}' || c == ']') && close(c);
            default: return false;
        }
    }
    std::string rest() const { // what makes a valid value of a broken one
        std::string o;
        switch (s_) {
            case Escape: o = "\\"; [[fallthrough]];
            case String: o += key_ ? "\":null" : "\""; break;
            case Hex: o = std::string((size_t) (4 - hex_), '0') + (key_ ? "\":null" : "\""); break;
            case Key: o = "\"\":null"; break;
            case Colon: o = ":null"; break;
            case Value: o = "null"; break;
            case Word:
                for (const char * w : {"true", "false", "null"}) if (starts(w, word_)) o = w + word_.size();
                if (o.empty() && !word_ok(word_, true)) o = "0";
                break;
            default: break;
        }
        for (size_t i = open_.size(); i-- > 0;) o += open_[i] == '{' ? '}' : ']';
        return o;
    }
};

class Parser final : public ChatParser {
public:
    Parser(bool thinking_open, const Json & tools, bool parse_tools) : tools_(tools), parse_tools_(parse_tools), s_(thinking_open ? Think : Lead) {}

    ChatDelta push(std::string_view b) override { buf_.append(b); return run(false); }
    ChatDelta finish() override { ChatDelta d = run(true); buf_.clear(); return d; }
    const std::string & reasoning() const override { return reasoning_; }
    const std::string & content() const override { return content_; }
    const std::vector<ToolCall> & calls() const override { return calls_; }

private:
    enum State { Lead, Think, Text, Calls, Value, After };
    enum Kind { AsText, AsJson, TextOrJson, Growing, Broken }; // of a value. Growing: an array or object passed on as it comes. Broken: its rest is dropped

    const Json tools_;
    const bool parse_tools_;
    State s_;
    std::string buf_;                 // not yet consumed
    size_t at_ = 0;                   // consumed part of buf_ within run()
    std::string reasoning_, content_;
    std::vector<ToolCall> calls_;
    bool in_call_ = false, string_only_ = false, stray_ = false; // stray_: in text between the tags
    size_t n_args_ = 0;
    Kind kind_ = AsText;
    std::string value_;               // of a value that is converted as a whole
    JsonScan scan_;
    ChatDelta * d_ = nullptr;

    std::string_view rest() const { return std::string_view(buf_).substr(at_); }
    void say(std::string_view t) { content_ += t; d_->content += t; }
    void think(std::string_view t) { reasoning_ += t; d_->reasoning += t; }
    void args(std::string_view t) {
        if (t.empty()) return;
        calls_.back().arguments += t;
        const int i = (int) calls_.size() - 1;
        if (d_->calls.empty() || d_->calls.back().index != i) d_->calls.push_back({i, {}, {}, {}});
        d_->calls.back().arguments += t;
    }

    ChatDelta run(bool last) {
        ChatDelta d; d_ = &d; at_ = 0;
        while (step(last)) {}
        buf_.erase(0, at_); d_ = nullptr;
        return d;
    }

    // one move; false: more bytes are needed, or none are left
    bool step(bool last) {
        const std::string_view s = rest();
        if (s.empty() && !(last && s_ == Value)) return false;
        switch (s_) {
            case Lead: case After: {
                size_t n = 0; while (n < s.size() && space(s[n])) ++n;
                if (n == s.size()) { if (last) at_ += n; return false; }
                if (s_ == After) { at_ += n; s_ = Text; return true; }
                if (starts(s.substr(n), THINK)) { at_ += n + THINK.size(); s_ = Think; return true; }
                if (!last && starts(THINK, s.substr(n))) return false;
                at_ += n; s_ = Text;
                return true;
            }
            case Think: {
                const size_t e = s.find(THINK_END);
                size_t c = parse_tools_ && e == s.npos ? s.find(CALLS) : s.npos; // calls in the reasoning count if it never ends
                while (c != s.npos && opens(s.substr(c)) == No) c = s.find(CALLS, c + 1);
                size_t n = e != s.npos ? e : c != s.npos ? c : last ? s.size() : s.size() - std::max({begun(s, THINK_END), parse_tools_ ? begun(s, CALLS) : 0, cut_char(s)});
                if (parse_tools_ && e == s.npos && (c != s.npos || !last)) for (int i = 0; i < 2 && n > 0 && s[n - 1] == '\n'; ++i) --n; // the line breaks before a block belong to it
                const std::string_view t = s.substr(0, n);
                const bool blank = reasoning_.empty() && std::all_of(t.begin(), t.end(), space);
                if (blank && e == s.npos && !last) return false; // reasoning of white space only is none
                if (!blank) think(t);
                at_ += n;
                if (e == s.npos) { if (last && c != s.npos) s_ = Text; return s_ == Text; }
                at_ += THINK_END.size(); s_ = Text;
                return true;
            }
            case Text: return step_text(s, last);
            case Calls: return step_calls(s, last);
            case Value: return step_value(s, last);
        }
        return false;
    }

    enum Match { No, More, Yes };
    // a whole tag at the start of s: n bytes
    static Match tag(std::string_view s, size_t & n) {
        if (!starts(s, TAG) && !starts(s, TAG_END)) return starts(TAG, s) || starts(TAG_END, s) ? More : No;
        bool quoted = false;
        for (size_t i = TAG.size(); i < s.size(); ++i) {
            if (s[i] == '"') quoted = !quoted;
            else if (s[i] == '>' && !quoted) { n = i + 1; return Yes; }
            if (i > 1000 || (s[i] == '\n' && !quoted)) return No;
        }
        return More;
    }
    static std::string attribute(std::string_view t, std::string_view name) {
        const size_t k = t.find(" " + std::string(name) + "=\"");
        if (k == t.npos) return {};
        const size_t a = k + name.size() + 3, b = t.find('"', a);
        return std::string(t.substr(a, b == t.npos ? b : b - a));
    }
    static std::string_view tag_name(std::string_view t) { // "/invoke" for a closing tag
        const bool end = t[1] == '/';
        size_t a = end ? TAG_END.size() : TAG.size();
        while (a < t.size() && t[a] == ' ') ++a;
        size_t b = a; while (b < t.size() && t[b] != ' ' && t[b] != '>') ++b;
        const std::string_view n = t.substr(a, b - a);
        if (!end) return n;
        return n == "invoke" ? "/invoke" : n == "calls" ? "/calls" : "/";
    }
    // "<calls>", white space, "<invoke name=...>"
    static Match opens(std::string_view s) {
        if (!starts(s, CALLS)) return starts(CALLS, s) ? More : No;
        size_t i = CALLS.size(), n;
        while (i < s.size() && space(s[i])) ++i;
        if (i == s.size()) return More;
        const Match m = tag(s.substr(i), n);
        if (m != Yes) return m;
        const std::string_view t = s.substr(i, n);
        return tag_name(t) == "invoke" && t.find(" name=\"") != t.npos ? Yes : No;
    }

    bool step_text(std::string_view s, bool last) {
        if (!parse_tools_) {
            const size_t n = last ? s.size() : s.size() - cut_char(s);
            say(s.substr(0, n)); at_ += n;
            return false;
        }
        for (size_t p = s.find(TAG); p != s.npos; p = s.find(TAG, p + 1)) {
            const Match m = opens(s.substr(p));
            if (m == No) continue;
            size_t n = p; // the two line breaks before the block belong to it: the template writes them
            while (n > 0 && p - n < 2 && s[n - 1] == '\n') --n;
            if (m == More) {
                if (last) { say(s.substr(0, s.size() - p > CALLS.size() ? p : s.size())); at_ = buf_.size(); } // the start of a call is not text
                else { say(s.substr(0, n)); at_ += n; }
                return false;
            }
            say(s.substr(0, n));
            at_ += p + CALLS.size(); s_ = Calls;
            return true;
        }
        if (last) { say(s); at_ = buf_.size(); return false; }
        size_t n = s.size() - std::max(begun(s, TAG), cut_char(s));
        for (int i = 0; i < 2 && n > 0 && s[n - 1] == '\n'; ++i) --n;
        say(s.substr(0, n)); at_ += n;
        return false;
    }

    void end_call() { if (in_call_) { args(n_args_ ? "}" : "{}"); in_call_ = false; } }

    bool step_calls(std::string_view s, bool last) {
        if (space(s[0]) && !stray_) { ++at_; return true; }
        size_t n;
        const Match m = tag(s, n);
        if (m == More && !last) return false;
        if (m == More) { at_ = buf_.size(); return false; }
        if (m == No) { // text where none belongs: kept between calls, dropped inside one
            size_t e = s.find('<', 1);
            if (e == s.npos) e = last ? s.size() : s.size() - cut_char(s);
            if (e == 0) return false;
            if (!in_call_) say(s.substr(0, e));
            at_ += e; stray_ = true;
            return true;
        }
        stray_ = false;
        const std::string_view t = s.substr(0, n), name = tag_name(t);
        if (name == "invoke") {
            end_call();
            calls_.push_back({new_id(), attribute(t, "name"), {}});
            d_->calls.push_back({(int) calls_.size() - 1, calls_.back().id, calls_.back().name, {}});
            in_call_ = true; n_args_ = 0;
        }
        else if (name == "parameter" && in_call_) {
            const std::string key = attribute(t, "name"), str = attribute(t, "string");
            const Json * root = nullptr, * schema = param_schema(key, root);
            const bool text_ok = !schema || schema_takes_string(*schema, *root);
            const Json * type = schema ? schema->find("type") : nullptr;
            string_only_ = type && type->is_str() && type->as_str() == "string";
            kind_ = str == "false" ? AsJson : text_ok ? AsText : TextOrJson;
            std::string o = n_args_++ ? "," : "{"; Json::quote(o, key); o += ':';
            if (kind_ == AsText) o += '"';
            args(o);
            value_.clear(); s_ = Value;
        }
        else if (name == "/invoke") end_call();
        else if (name == "/calls") { end_call(); s_ = After; }
        at_ += n;
        return true;
    }

    // an end tag ends the value only where the format goes on: at a line break, another tag, or the end
    bool step_value(std::string_view s, bool last) {
        size_t e = 0;
        bool wait = false;
        for (;; ++e) {
            e = s.find(VALUE_END, e);
            if (e == s.npos) break;
            const size_t k = e + VALUE_END.size();
            if (k == s.size() ? last : space(s[k]) || s[k] == '<') break;
            if (k == s.size()) { wait = true; break; }
        }
        const bool end = e != s.npos && !wait;
        const size_t n = e != s.npos ? e : last ? s.size() : s.size() - std::max(begun(s, VALUE_END), cut_char(s));
        value(s.substr(0, n));
        at_ += n;
        if (!end) { if (last) { at_ = buf_.size(); cut_value(); s_ = Calls; } return false; } // cut off: the arguments stay open, as the text did
        at_ += VALUE_END.size();
        end_value(); s_ = Calls;
        return true;
    }

    static std::string escaped(std::string_view t) { std::string q; Json::quote(q, t); return q.substr(1, q.size() - 2); }

    void value(std::string_view t) {
        if (kind_ == AsText) { args(escaped(t)); return; }
        if (kind_ == Broken) return;
        if (kind_ != Growing) {
            value_ += t;
            const size_t a = value_.find_first_not_of(" \t\r\n");
            if (a == value_.npos || (value_[a] != '{' && value_[a] != '[') || string_only_) return;
            kind_ = Growing; scan_ = JsonScan();
            t = std::string_view(value_).substr(a);
        }
        std::string o;
        bool ok = true;
        for (size_t i = 0; i < t.size() && ok;) {
            uint32_t cp; const int k = Json::utf8(t, i, cp);
            const char c = t[i];
            if (scan_.in_string() && (unsigned char) c < 0x20) { o += escaped(t.substr(i, 1)); ++i; } // a raw line break is meant as \n
            else if (scan_.in_string() && !k) { o += "\xef\xbf\xbd"; ++i; }
            else if ((ok = scan_.feed(c))) { o.append(t, i, (size_t) std::max(k, 1)); i += (size_t) std::max(k, 1); }
        }
        while (scan_.done() && !o.empty() && space(o.back())) o.pop_back();
        args(o);
        if (!ok) { args(scan_.rest()); kind_ = Broken; }
    }

    static bool is_json(std::string_view t) { try { Json::parse(t); return true; } catch (const JsonError &) { return false; } }

    void end_value() {
        if (kind_ == AsText) { args("\""); return; }
        if (kind_ == Growing) { args(scan_.rest()); return; }
        if (kind_ == Broken) return;
        const size_t a = value_.find_first_not_of(" \t\r\n"), b = value_.find_last_not_of(" \t\r\n");
        std::string_view t = a == value_.npos ? std::string_view() : std::string_view(value_).substr(a, b - a + 1);
        if (string_only_ ? t.size() > 1 && t[0] == '"' && is_json(t) : is_json(t)) args(t);
        else if (!string_only_ && t == "True") args("true");
        else if (!string_only_ && t == "False") args("false");
        else if (!string_only_ && t == "None") args("null");
        else { std::string q; Json::quote(q, value_); args(q); }
    }
    void cut_value() { if (kind_ == AsJson || kind_ == TextOrJson) args(value_); }

    const Json * param_schema(const std::string & key, const Json * & root) const {
        if (!tools_.is_arr()) return nullptr;
        for (const Json & t : tools_.arr()) {
            const Json * f = t.find("function");
            const Json & fn = f ? *f : t;
            const Json * n = fn.find("name"), * p = fn.find("parameters");
            if (!n || !n->is_str() || n->as_str() != calls_.back().name || !p) continue;
            const Json * props = p->find("properties");
            root = p;
            return props ? props->find(key) : nullptr;
        }
        return nullptr;
    }

    static std::string new_id() {
        static thread_local std::mt19937_64 rng{std::random_device{}()};
        static const char c[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
        std::string s(32, ' ');
        for (char & x : s) x = c[rng() % 62];
        return s;
    }
};

} // namespace

std::unique_ptr<ChatParser> ChatParser::make(bool thinking_open, const Json & tools, bool parse_tools) {
    return std::make_unique<Parser>(thinking_open, tools, parse_tools);
}

} // namespace rx
