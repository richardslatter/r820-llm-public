#include "server.h"
#include "chat.h"
#include "http.h"
#include "json.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <future>
#include <map>
#include <mutex>
#include <poll.h>
#include <random>
#include <spawn.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

// the page is part of the binary
#ifndef WEBUI_HTML
#define WEBUI_HTML "src/webui.html"
#endif
__asm__(".pushsection .rodata\n.global rx_webui, rx_webui_end\nrx_webui:\n.incbin \"" WEBUI_HTML "\"\nrx_webui_end:\n.popsection\n");
extern "C" const char rx_webui[], rx_webui_end[];

namespace rx {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

Json obj(std::vector<Json::Member> v) { return Json::object(std::move(v)); }
Json list(std::vector<Json> v = {}) { return Json::array(std::move(v)); }

// ---- errors ----

struct ApiError : std::runtime_error {
    int code; const char * type; Json extra;
    ApiError(int code, const char * type, const std::string & m, Json extra = {}) : std::runtime_error(m), code(code), type(type), extra(std::move(extra)) {}
};
ApiError invalid(const std::string & m) { return {400, "invalid_request_error", m}; }
ApiError unsupported(const std::string & m) { return {501, "not_supported_error", m}; }

Json error_json(const std::exception & e) {
    const auto * a = dynamic_cast<const ApiError *>(&e);
    Json j = obj({{"code", a ? a->code : 500}, {"message", e.what()}, {"type", a ? a->type : "server_error"}});
    if (a && a->extra.is_obj()) for (auto & m : a->extra.obj()) j[m.first] = m.second;
    return j;
}

const char * type_name(const Json & j) {
    switch (j.type()) { case Json::Null: return "null"; case Json::Bool: return "boolean"; case Json::Str: return "string"; case Json::Arr: return "array"; case Json::Obj: return "object"; default: return "number"; }
}
std::runtime_error type_error(const char * want, const Json & got) { return std::runtime_error(std::string("[json.exception.type_error.302] type must be ") + want + ", but is " + type_name(got)); }

// ---- request fields: null and wrong types count as absent, as before ----

bool field(const Json & b, const char * k, bool d) { const Json * p = b.find(k); return p && p->is_bool() ? p->as_bool() : d; }
double field(const Json & b, const char * k, double d) { const Json * p = b.find(k); return !p ? d : p->is_num() ? p->as_num() : p->is_bool() ? p->as_bool() : d; }
float field(const Json & b, const char * k, float d) { return (float) field(b, k, (double) d); }
int64_t field(const Json & b, const char * k, int64_t d) { const Json * p = b.find(k); return p && p->is_int() ? p->as_int() : (int64_t) std::clamp(field(b, k, (double) d), -9e18, 9e18); }
int field(const Json & b, const char * k, int d) { return (int) std::clamp<int64_t>(field(b, k, (int64_t) d), INT32_MIN, INT32_MAX); }
std::string field(const Json & b, const char * k, const char * d) { const Json * p = b.find(k); return p && p->is_str() ? p->as_str() : d; }
Json member(const Json & b, const char * k) { const Json * p = b.find(k); return p ? *p : Json(); }
bool is_type(const Json & b, const char * t) { return field(b, "type", "") == t; }

uint32_t random32() { static thread_local std::random_device rd; return rd(); }
std::string random_id(const char * prefix) {
    static const char c[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    std::string s = prefix;
    for (int i = 0; i < 32; ++i) s += c[random32() % 62];
    return s;
}

// length of s without a character that is cut off at its end
size_t whole_chars(std::string_view s) {
    for (size_t i = 1; i <= 4 && i <= s.size(); ++i) {
        const unsigned char c = (unsigned char) s[s.size() - i];
        if (c < 0x80) break;
        if (c >= 0xc0) return i < (c >= 0xf0 ? 4u : c >= 0xe0 ? 3u : 2u) ? s.size() - i : s.size();
    }
    return s.size();
}

// ---- other APIs -> chat completions ----

Json text_part(const Json & text) { return obj({{"type", "text"}, {"text", text}}); }
Json image_part(const Json & url) { return obj({{"type", "image_url"}, {"image_url", obj({{"url", url}})}}); }
Json image_part_of(const Json & block) { // of the Messages API
    const Json src = member(block, "source");
    return image_part(is_type(src, "url") ? field(src, "url", "") : "data:" + field(src, "media_type", "image/jpeg") + ";base64," + field(src, "data", ""));
}

constexpr int MOST_PROBS = 100; // alternatives listed with a token

// ---- pictures ----

std::string from_base64(std::string_view s) {
    static const auto map = [] { std::array<int8_t, 256> m; m.fill(-1); const char * c = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"; for (int i = 0; i < 64; ++i) m[(unsigned char) c[i]] = (int8_t) i; m['-'] = 62; m['_'] = 63; return m; }();
    std::string o; o.reserve(s.size() / 4 * 3); uint32_t v = 0; int n = 0;
    for (const char c : s) {
        if (c == '=') break;
        if (c == '\n' || c == '\r' || c == ' ') continue;
        const int x = map[(unsigned char) c]; if (x < 0) throw invalid("the image is not valid base64");
        v = v << 6 | (uint32_t) x; if ((n += 6) >= 8) { n -= 8; o += (char) (v >> n); }
    }
    return o;
}
std::string fetch(const std::string & url, const std::function<bool()> & wanted) { // curl does TLS
    constexpr size_t MOST = 64 << 20; int fd[2]; if (pipe2(fd, O_CLOEXEC) != 0) throw std::runtime_error("no pipe");
    const std::string most = std::to_string(MOST); const char * argv[] = {"curl", "-gsSfL", "--proto", "=http,https", "--max-redirs", "5", "--max-time", "30", "--max-filesize", most.c_str(), "--", url.c_str(), nullptr};
    posix_spawn_file_actions_t a; posix_spawn_file_actions_init(&a); posix_spawn_file_actions_adddup2(&a, fd[1], 1); posix_spawn_file_actions_addopen(&a, 0, "/dev/null", O_RDONLY, 0);
    pid_t pid; const int e = posix_spawnp(&pid, "curl", &a, nullptr, (char **) argv, environ); posix_spawn_file_actions_destroy(&a); close(fd[1]);
    std::string o; char b[65536]; if (e == 0) for (ssize_t n = 1; o.size() <= MOST && n != 0; ) {
        pollfd w{fd[0], POLLIN, 0}; if (poll(&w, 1, 200) > 0) { if ((n = read(fd[0], b, sizeof b)) > 0) o.append(b, (size_t) n); else if (n < 0 && errno != EINTR) break; }
        if (!wanted()) { kill(pid, SIGTERM); break; }
    }
    close(fd[0]); int st = -1; if (e == 0) while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    if (e || st != 0 || o.size() > MOST) throw invalid("the image could not be fetched: " + url.substr(0, 200));
    return o;
}
std::string picture_file(const std::string & url, const std::function<bool()> & wanted) {
    if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) { // once: a chat names its pictures again with every turn
        struct Seen { std::string url, file; time_t t; }; static std::mutex mu; static std::deque<Seen> seen; // for ten minutes: what is behind it may change
        { std::lock_guard g(mu); std::erase_if(seen, [](const Seen & s) { return time(nullptr) - s.t > 600; }); for (auto & s : seen) if (s.url == url) return s.file; }
        std::string f = fetch(url, wanted); std::lock_guard g(mu); seen.push_back({url, f, time(nullptr)}); if (seen.size() > 64) seen.pop_front();
        return f;
    }
    const size_t c = url.find(','); if (url.rfind("data:", 0) != 0 || c == url.npos || url.compare(c - std::min<size_t>(c, 7), 7, ";base64") != 0) throw invalid("image_url must be a base64 data URL or an http(s) one");
    return from_base64(std::string_view(url).substr(c + 1));
}

Json from_responses(const Json & in) {
    const Json * input = in.find("input");
    if (!input) throw std::runtime_error("'input' is required");
    if (!field(in, "previous_response_id", "").empty()) throw std::runtime_error("This server does not support 'previous_response_id'.");
    Json msgs = list();
    if (in.has_value("instructions")) msgs.push(obj({{"role", "system"}, {"content", field(in, "instructions", "")}}));
    if (input->is_str()) msgs.push(obj({{"role", "user"}, {"content", *input}}));
    else if (!input->is_arr()) throw std::runtime_error("'input' must be a string or array of objects");
    else for (const Json & it : input->arr()) {
        const std::string role = field(it, "role", ""), type = field(it, "type", "");
        const Json content = member(it, "content");
        const auto parts = [&](bool output) {
            if (content.is_str()) return content;
            Json out = list();
            for (const Json & p : content.arr()) {
                const std::string t = field(p, "type", "");
                if (t == "output_text" || (t == "input_text" && !output)) { if (!p.has("text")) throw std::runtime_error("'" + t + "' requires 'text'"); out.push(text_part(p.at("text"))); }
                else if (output) throw std::runtime_error("'type' must be 'output_text'");
                else if (t == "input_image") out.push(image_part(member(p, "image_url")));
                else throw std::runtime_error("'type' must be one of 'input_text' or 'input_image'");
            }
            return out;
        };
        if ((role == "user" || role == "system" || role == "developer") && (content.is_arr() || content.is_str())) msgs.push(obj({{"role", role}, {"content", parts(false)}}));
        else if (role == "assistant" && (content.is_arr() || content.is_str())) msgs.push(obj({{"role", role}, {"content", parts(true)}}));
        else if (type == "function_call") {
            Json call = obj({{"id", field(it, "call_id", "")}, {"type", "function"}, {"function", obj({{"name", it.at("name")}, {"arguments", it.at("arguments")}})}});
            // parallel calls, and the text and reasoning before them, are one turn
            Json * last = msgs.size() ? &msgs.arr().back() : nullptr;
            if (last && field(*last, "role", "") == "assistant") (*last)["tool_calls"].push(std::move(call));
            else msgs.push(obj({{"role", "assistant"}, {"content", ""}, {"tool_calls", list({call})}}));
        } else if (type == "function_call_output") {
            Json out = member(it, "output");
            if (out.is_arr()) for (Json & p : out.arr()) { if (is_type(p, "input_image")) { p = image_part(member(p, "image_url")); continue; } if (!is_type(p, "input_text")) throw std::runtime_error("Output of tool call should be 'Input text'"); p["type"] = "text"; }
            msgs.push(obj({{"role", "tool"}, {"tool_call_id", field(it, "call_id", "")}, {"content", out}}));
        } else if (type == "reasoning") {
            std::string text;
            if (content.is_arr()) for (const Json & p : content.arr()) text += field(p, "text", "");
            if (!text.empty()) msgs.push(obj({{"role", "assistant"}, {"content", ""}, {"reasoning_content", text}}));
        } else throw std::runtime_error("Cannot determine type of 'item'");
    }
    // reasoning is followed by its answer as a separate message: join them, and drop reasoning without one
    Json joined = list();
    for (Json & m : msgs.arr()) {
        Json * last = joined.size() ? &joined.arr().back() : nullptr;
        const bool open = last && last->has("reasoning_content") && !last->has("tool_calls") && (*last)["content"] == Json("");
        if (open && field(m, "role", "") == "assistant" && !m.has("reasoning_content")) { (*last)["content"] = m["content"]; if (m.has("tool_calls")) (*last)["tool_calls"] = m["tool_calls"]; continue; }
        if (open) joined.arr().pop_back();
        joined.push(std::move(m));
    }
    if (joined.size()) if (Json & l = joined.arr().back(); l.has("reasoning_content") && !l.has("tool_calls") && l["content"] == Json("")) joined.arr().pop_back();

    Json out = in;
    for (const char * k : {"input", "instructions", "tools", "reasoning", "max_output_tokens", "text", "store", "include", "metadata"}) out.erase(k);
    out["messages"] = std::move(joined);
    if (const Json tools = member(in, "tools"); !tools.is_null()) {
        if (!tools.is_arr()) throw std::runtime_error("'tools' must be an array of objects");
        for (const Json & t : tools.arr()) if (is_type(t, "function")) { // built-in tools have no counterpart here
            Json f = t; f.erase("type");
            out["tools"].push(obj({{"type", "function"}, {"function", f}}));
        }
    }
    if (const Json c = member(in, "tool_choice"); is_type(c, "function")) out["tool_choice"] = obj({{"type", "function"}, {"function", obj({{"name", member(c, "name")}})}});
    if (in.has("max_output_tokens")) out["max_tokens"] = in.at("max_output_tokens");
    if (const Json e = member(member(in, "reasoning"), "effort"); !e.is_null()) out["reasoning_effort"] = e;
    if (const Json f = member(member(in, "text"), "format"); is_type(f, "json_schema")) out["response_format"] = obj({{"type", "json_schema"}, {"json_schema", f}});
    else if (is_type(f, "json_object")) out["response_format"] = f;
    return out;
}

Json from_messages(const Json & in) {
    Json msgs = list();
    if (const Json sys = member(in, "system"); !sys.is_null()) {
        std::string s = sys.is_str() ? sys.as_str() : "";
        if (sys.is_arr()) for (const Json & b : sys.arr()) if (is_type(b, "text")) if (const std::string t = field(b, "text", ""); t.rfind("x-anthropic-", 0) != 0) s += (s.empty() ? "" : "\n\n") + t; // billing header, changes per request
        msgs.push(obj({{"role", "system"}, {"content", s}}));
    }
    const Json * messages = in.find("messages");
    if (!messages) throw std::runtime_error("'messages' is required");
    if (!messages->is_arr()) throw std::runtime_error("Expected 'messages' to be an array");
    for (const Json & m : messages->arr()) {
        const Json content = member(m, "content");
        if (!content.is_arr()) { if (!content.is_null() || field(m, "role", "") != "assistant") msgs.push(m); continue; }
        Json parts = list(), calls = list(), results = list(); std::string reasoning;
        for (const Json & b : content.arr()) {
            const std::string t = field(b, "type", "");
            if (t == "text") parts.push(text_part(member(b, "text")));
            else if (t == "thinking") reasoning += field(b, "thinking", "");
            else if (t == "image") parts.push(image_part_of(b));
            else if (t == "tool_use") {
                const Json args = member(b, "input");
                calls.push(obj({{"id", field(b, "id", "")}, {"type", "function"}, {"function", obj({{"name", field(b, "name", "")}, {"arguments", args.is_obj() ? args.dump() : "{}"}})}}));
            } else if (t == "tool_result") {
                const Json c = member(b, "content"); std::string text = c.is_str() ? c.as_str() : ""; Json some = list(); bool pics = false;
                if (c.is_arr()) for (const Json & p : c.arr()) {
                    if (is_type(p, "text")) { if (!text.empty()) text += "\n\n"; text += field(p, "text", ""); some.push(text_part(field(p, "text", ""))); }
                    else if (is_type(p, "image")) { some.push(image_part_of(p)); pics = true; }
                    else { const std::string x = "[Unsupported " + field(p, "type", "") + "]"; text += (text.empty() ? "" : "\n\n") + x; some.push(text_part(x)); }
                }
                results.push(obj({{"role", "tool"}, {"tool_call_id", field(b, "tool_use_id", "")}, {"content", pics ? some : Json(text)}}));
            } else if (field(m, "role", "") == "user") parts.push(text_part("[Unsupported " + t + "]"));
        }
        Json msg = obj({{"role", member(m, "role")}, {"content", parts.size() ? parts : Json("")}});
        const bool any = parts.size() || calls.size() || !reasoning.empty();
        if (calls.size()) msg["tool_calls"] = std::move(calls);
        if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
        // results answer the previous turn, the text beside them is new: results first
        const bool first = results.size() && field(m, "role", "") == "user";
        if (any && !first) msgs.push(msg);
        for (Json & r : results.arr()) msgs.push(std::move(r));
        if (any && first) msgs.push(msg);
    }
    Json out = obj({{"messages", std::move(msgs)}});
    if (const Json tools = member(in, "tools"); tools.is_arr()) {
        out["tools"] = list();
        for (const Json & t : tools.arr()) out["tools"].push(obj({{"type", "function"}, {"function", obj({{"name", field(t, "name", "")}, {"description", field(t, "description", "")}, {"parameters", t.has("input_schema") ? t.at("input_schema") : Json::object()}})}}));
    }
    if (const Json c = member(in, "tool_choice"); c.is_obj()) {
        const std::string t = field(c, "type", "");
        if (t == "auto" || t == "none") out["tool_choice"] = t;
        else if (t == "any") out["tool_choice"] = "required";
        else if (t == "tool") out["tool_choice"] = obj({{"type", "function"}, {"function", obj({{"name", member(c, "name")}})}});
        if (field(c, "disable_parallel_tool_use", false)) out["parallel_tool_calls"] = false;
    }
    if (in.has("stop_sequences")) out["stop"] = in.at("stop_sequences");
    out["max_tokens"] = in.has("max_tokens") ? in.at("max_tokens") : Json(4096);
    for (const char * k : {"model", "temperature", "top_p", "top_k", "min_p", "seed", "stream", "chat_template_kwargs", "cache_prompt"}) if (in.has(k)) out[k] = in.at(k);
    if (const Json t = member(in, "thinking"); t.is_obj()) {
        const std::string mode = field(t, "type", "");
        if (mode == "enabled") out["thinking_budget_tokens"] = field(t, "budget_tokens", 10000);
        Json & kw = out["chat_template_kwargs"];
        if (!kw.is_obj()) kw = Json::object();
        if (!mode.empty() && !kw.has("enable_thinking")) kw["enable_thinking"] = mode != "disabled";
    }
    if (const Json e = member(member(in, "output_config"), "effort"); !e.is_null()) out["reasoning_effort"] = e;
    if (const Json f = member(member(in, "output_config"), "format"); is_type(f, "json_schema")) out["response_format"] = obj({{"type", "json_schema"}, {"json_schema", obj({{"schema", member(f, "schema")}})}});
    return out;
}

// ---- constraints made here ----

// Ends the reasoning after `budget` tokens by allowing nothing but the end marker; hands everything else to the request's own.
struct ThinkBudget final : Constraint {
    const Tokenizer & tok; std::unique_ptr<Constraint> in; int32_t open, close; int budget, left; bool thinking; std::string tail;
    ThinkBudget(const Tokenizer & t, std::unique_ptr<Constraint> c, int budget, bool thinking) : tok(t), in(std::move(c)), open(t.find("<think>")), close(t.find("</think>")), budget(budget), left(budget), thinking(thinking) {}
    bool due() const { return thinking && left <= 0 && whole_chars(tail) == tail.size(); } // never inside a character
    bool active() const override { return due() || (in && in->active()); }
    bool allows(int32_t t) override { return due() ? t == close : !in || !in->active() || in->allows(t); }
    void mask(float * l, int n) override {
        if (!due()) { if (in && in->active()) in->mask(l, n); return; }
        for (int i = 0; i < n; ++i) if (i != close) l[i] = -INFINITY;
    }
    void accept(int32_t t) override {
        if (in) in->accept(t);
        if (t == close) thinking = false;
        else if (t == open && !(in && in->active())) { thinking = true; left = budget; }
        else if (thinking) { --left; tail += tok.piece(t, true); if (tail.size() > 4) tail.erase(0, tail.size() - 4); }
    }
    std::unique_ptr<Constraint> clone() const override {
        auto c = std::make_unique<ThinkBudget>(tok, in ? in->clone() : nullptr, budget, thinking);
        c->left = left; c->tail = tail;
        return c;
    }
};

// ---- stop strings ----

// Text on its way out: whole characters only, nothing that may be the start of a stop string.
struct Outlet {
    std::vector<std::string> stops;
    std::string text, word;                 // all text so far; the stop string that was met
    size_t sent = 0;
    bool whole = true;                      // the last push ended at the end of a character

    std::string push(std::string_view piece, bool last) {
        text += piece;
        whole = last || whole_chars(std::string_view(text).substr(sent)) == text.size() - sent;
        if (!whole || !word.empty()) return "";
        size_t cut = std::string::npos;
        for (auto & w : stops) if (const size_t p = text.find(w, sent); p < cut) { cut = p; word = w; }
        if (!word.empty()) text.resize(cut);
        else if (cut = text.size(); !last) for (auto & w : stops)
            for (size_t n = std::min(w.size() - 1, text.size() - sent); n > 0; --n)
                if (text.compare(text.size() - n, n, w, 0, n) == 0) { cut = std::min(cut, text.size() - n); break; }
        std::string out = text.substr(sent, cut - sent);
        sent += out.size();
        return out;
    }
};

// ---- one generation request ----

struct Gen {
    enum Api { Raw, Text, Chat, Responses, Messages } api = Raw;
    Sampling s;
    int limit = -1, budget = -1, fixed = 0;
    bool stream = false, usage = false, token_timings = false, progress = false, cache = true, infill = false;
    bool think_in_content = false;           // reasoning_format "none"
    std::vector<std::string> stop;
    std::string model, id, grammar, prefill;
    Json prompt, schema, settings;           // settings: what /slots and the native API show
    ChatRequest chat;
    bool is_chat() const { return api >= Chat; }
    bool parse_tools() const { return chat.tools.is_arr() && chat.tools.size() && !(chat.tool_choice.is_str() && chat.tool_choice.as_str() == "none"); }
};

enum class End { None, Word, Eos, Limit };

const std::pair<const char *, char> kSamplers[] = {{"dry", 'd'}, {"top_k", 'k'}, {"tfs_z", 'f'}, {"typical_p", 'y'}, {"top_p", 'p'}, {"min_p", 'm'}, {"xtc", 'x'}, {"top_n_sigma", 'n'}, {"temperature", 't'}, {"adaptive_p", 'w'}};

Json settings_json(const ServerConfig & cfg, int n_ctx, const Gen * g, int64_t seed) {
    const Sampling & s = g ? g->s : cfg.sampling;
    Json stops = list(), bias = list(), breakers = list(), names = list();
    if (g) for (auto & w : g->stop) stops.push(w);
    for (auto & [t, b] : s.logit_bias) bias.push(list({t, b}));
    for (auto & b : s.dry_breakers) breakers.push(b);
    if (s.order.empty()) { for (auto & n : kSamplers) names.push(n.first); names.push(""); }
    else for (auto & n : s.order) if (!n.empty()) names.push(n);
    return obj({{"n_ctx", n_ctx}, {"n_predict", -1}, {"model", cfg.alias}, {"seed", seed}, {"temperature", s.temp}, {"dynatemp_range", s.dynatemp_range}, {"dynatemp_exponent", s.dynatemp_exp},
        {"top_k", s.top_k}, {"top_p", s.top_p}, {"min_p", s.min_p}, {"tfs_z", s.tfs_z}, {"typical_p", s.typical_p}, {"repeat_last_n", s.repeat_last_n < 0 ? n_ctx : s.repeat_last_n}, {"repeat_penalty", s.repeat_penalty},
        {"presence_penalty", s.presence_penalty}, {"frequency_penalty", s.frequency_penalty}, {"penalty_prompt_tokens", list()}, {"use_penalty_prompt_tokens", false}, {"dry_multiplier", s.dry_multiplier},
        {"dry_base", s.dry_base}, {"dry_allowed_length", s.dry_allowed_length}, {"dry_penalty_last_n", s.dry_last_n < 0 ? n_ctx : s.dry_last_n}, {"dry_sequence_breakers", breakers}, {"mirostat", s.mirostat},
        {"mirostat_tau", s.mirostat_tau}, {"mirostat_eta", s.mirostat_eta}, {"adaptive_target", s.adaptive_target}, {"adaptive_decay", s.adaptive_decay}, {"adaptive_updt_w_cur", false}, {"penalize_nl", false},
        {"stop", stops}, {"max_tokens", g ? g->limit : -1}, {"n_keep", 0}, {"n_discard", 0}, {"ignore_eos", s.ignore_eos}, {"stream", g ? g->stream : true}, {"logit_bias", bias}, {"n_probs", s.n_probs}, {"min_keep", s.min_keep},
        {"grammar", g ? g->grammar : ""}, {"grammar_triggers", list()}, {"preserved_tokens", list()}, {"chat_format", g && g->is_chat() ? "peg-native" : "Content-only"},
        {"reasoning_format", !g || g->think_in_content ? "none" : "deepseek"}, {"reasoning_in_content", false}, {"samplers", names}});
}

// What /slots, /health and /metrics show. The session belongs to one thread; this copy is for the other one.
struct Slot {
    bool busy = false, eos = false, word = false, limited = false;
    long task = -1; int n_prompt = 0, n_read = 0, n_cached = 0, n_out = 0, limit = -1;
    std::string stop_word; Json prompt, settings;
    std::vector<int32_t> held;               // tokens of the conversation
};
struct Status {
    std::mutex mu;
    Slot slot[N_CHATS];
    int64_t prompt_total = 0, out_total = 0, requests = 0, drafted = 0, accepted = 0; double prompt_ms = 0, out_ms = 0;
    double last_read = 0, last_write = 0;    // tokens/s of the last request
    int busy() const { int n = 0; for (auto & s : slot) n += s.busy; return n; }
};

class Api {
public:
    Api(const ServerConfig & c, Session & s, const Tokenizer & t) : cfg_(c), ses_(s), tok_(t), n_ctx_(c.n_ctx > 0 ? c.n_ctx : s.n_ctx()) {
        for (const char * m : {"<think>", "</think>", "｜DSML｜", "<｜polygon｜>", "<｜/polygon｜>", "<｜point｜>", "<｜/point｜>", "<｜box｜>", "<｜/box｜>", "<｜ref｜>", "<｜/ref｜>"}) if (const int32_t id = t.find(m); id >= 0) markers_.push_back(id);
        for (size_t a = 0; a < c.api_key.size();) { const size_t e = std::min(c.api_key.find(',', a), c.api_key.size()); if (e > a) keys_.push_back(c.api_key.substr(a, e - a)); a = e + 1; }
        for (Slot & x : st_.slot) x.settings = settings_json(cfg_, n_ctx_, nullptr, 4294967295);
        st_.slot[0].held = s.tokens();
        ses_.waiting = [this] { std::lock_guard g(mu_); return !queue_.empty() && !queue_.front().alone && ses_.running() < cfg_.chats; };
    }

    int run();
    void stop() { http_->stop(); }

private:
    using Call = std::shared_ptr<HttpCall>;
    struct Ctx { const HttpRequest & req; Call call; HttpHeaders cors; }; // one request on the I/O thread

    const ServerConfig & cfg_; Session & ses_; const Tokenizer & tok_; const int n_ctx_;
    Pictures pics_;
    std::vector<int32_t> markers_;           // control tokens the chat format needs to see as text
    std::vector<std::string> keys_;
    std::unique_ptr<HttpServer> http_;
    std::mutex mu_; std::condition_variable cv_;
    struct Job { Call call; std::function<void()> run; HttpHeaders cors; Gen::Api api; bool alone = false; }; // alone: only while no chat runs
    std::deque<Job> queue_; bool stopping_ = false, worker_done_ = false;
    std::atomic<bool> cancel_{false};
    Status st_; long n_tasks_ = 0;
    const int64_t t_start_ = time(nullptr);
    std::vector<std::future<void>> aside_;   // of the I/O thread; last, so that they end first

    friend class Run;

    // ---- answers ----
    static HttpResponse json_response(const Json & j, int status, const HttpHeaders & cors, const char * type = "application/json; charset=utf-8") {
        HttpResponse r; r.status = status; r.type = type; r.body = j.dump(); r.headers = cors; return r;
    }
    static HttpResponse stream_head(const HttpHeaders & cors) { HttpResponse r; r.type = "text/event-stream"; r.headers = cors; return r; }
    static void reply(const Ctx & c, const Json & j, const char * type = "application/json; charset=utf-8") { c.call->respond(json_response(j, 200, c.cors, type)); }
    static constexpr const char * kPlainJson = "application/json"; // what the old server says on some endpoints

    static void fail(HttpCall & call, const std::exception & e, Gen::Api api, const HttpHeaders & cors) {
        const Json err = error_json(e);
        const Json j = api == Gen::Messages ? obj({{"type", "error"}, {"error", err}}) : obj({{"error", err}});
        if (call.respond(json_response(j, (int) err.at("code").as_int(), cors))) return;
        std::string ev = api == Gen::Messages ? "event: error\n" : api == Gen::Responses ? "event: error\n" : "";
        call.write(ev + "data: " + (api == Gen::Responses ? obj({{"type", "error"}, {"code", err.at("type")}, {"message", err.at("message")}, {"param", nullptr}}) : j).dump() + "\n\n");
        call.end();
    }

    void push(const Ctx & c, Gen::Api api, std::function<void()> f, bool alone = false) {
        {
            std::lock_guard g(mu_);
            if (stopping_) throw ApiError(503, "unavailable_error", "The server is shutting down");
            queue_.push_back({c.call, std::move(f), c.cors, api, alone});
        }
        cv_.notify_one();
    }

    void aside(const Ctx & c, Gen::Api api, std::function<Json()> f) { // on a thread of its own: pictures may have to be fetched
        std::erase_if(aside_, [](auto & t) { return t.wait_for(std::chrono::seconds(0)) == std::future_status::ready; });
        aside_.push_back(std::async(std::launch::async, [f = std::move(f), call = c.call, cors = c.cors, api] { try { call->respond(json_response(f(), 200, cors)); } catch (const std::exception & e) { fail(*call, e, api, cors); } }));
    }

    // ---- requests ----
    void handle(HttpRequest req, Call call);
    void route(const Ctx & c);
    void generation(const Ctx & c, Gen g);
    void run_generation(Gen & g, HttpCall & call, const HttpHeaders & cors);
    void slot_action(const Ctx & c);

    Json body(const Ctx & c) const {
        if (c.req.body.empty()) throw std::runtime_error("[json.exception.parse_error.101] parse error: attempting to parse an empty input; check that your input string or stream contains the expected JSON");
        if (c.req.body.find('\xfe') != std::string::npos || c.req.body.find('\xff') != std::string::npos) throw invalid("the body is not UTF-8");
        try { return Json::parse(c.req.body); } catch (const JsonError & e) { throw std::runtime_error(std::string("[json.exception.parse_error.101] parse error: ") + e.what()); }
    }
    Gen common(const Json & b, Gen::Api api) const;
    Gen chat_request(Json b, Gen::Api api) const;
    ChatPrompt render(const Gen & g) const {
        if (g.prefill.find(IMAGE_MARK) != std::string::npos) throw std::runtime_error("a started answer cannot hold an image");
        ChatPrompt p = render_chat(g.chat); p.text += g.prefill; return p;
    }
    std::vector<int32_t> tokens(const ChatPrompt & p, std::vector<PictureAt> & at, const HttpCall & call, int * fixed = nullptr) { // with the places of the pictures filled in
        std::vector<int32_t> t; size_t from = 0;
        const auto plain = [&](size_t to) { const auto e = tok_.encode(std::string_view(p.text).substr(from, to - from), false); t.insert(t.end(), e.begin(), e.end()); from = to; };
        auto sp = p.special.begin();
        const auto put = [&](size_t to) { for (; sp != p.special.end() && sp->first < to; ++sp) { plain(sp->first); const int32_t id = tok_.find(std::string_view(p.text).substr(from, sp->second)); if (id >= 0) t.push_back(id); else plain(from + sp->second); from += sp->second; } plain(to); };
        if (fixed && p.fixed && (p.images.empty() || p.images[0].at > p.fixed)) { put(p.fixed); *fixed = (int) t.size(); }
        for (const ChatPrompt::Image & im : p.images) {
            put(im.at); from = im.at + IMAGE_MARK.size();
            std::shared_ptr<Picture> pic;
            const auto get = [&] { const std::string file = picture_file(im.url, [&] { return !cancel_ && !call.gone(); }); try { pic = pics_.get(file); } catch (const std::runtime_error & e) { throw invalid(e.what()); } };
            if (fixed) ses_.aside(get); else get(); // fixed: this is a job of the session, and other chats run
            at.push_back({(int) t.size(), pic}); for (int k = 0; k < pic->tokens(); ++k) t.push_back(pic->token(k));
        }
        put(p.text.size());
        return t;
    }

    std::vector<int32_t> tokenize(const Json & p) const { // a string, or strings and tokens mixed
        if (p.is_str()) return tok_.encode(p.as_str(), true);
        std::vector<int32_t> out;
        if (!p.is_arr()) throw type_error("string", p);
        for (const Json & x : p.arr()) {
            if (x.is_str()) { const auto t = tok_.encode(x.as_str(), true); out.insert(out.end(), t.begin(), t.end()); }
            else if (x.is_num()) { const double v = x.as_num(); if (!std::isfinite(v) || v < INT32_MIN || v > INT32_MAX) throw invalid("Prompt contains invalid tokens"); out.push_back((int32_t) v); }
            else throw type_error("number", x);
        }
        return out;
    }
    std::vector<std::vector<int32_t>> prompts(const Json & p) const {
        const auto one = [&](const Json & x) {
            const bool strings = x.is_arr() && std::all_of(x.arr().begin(), x.arr().end(), [](const Json & e) { return e.is_str() || e.is_int(); });
            if (!x.is_str() && !strings) throw invalid("\"prompt\" elements must be a string, a list of tokens, a JSON object containing a prompt string, or a list of mixed strings & tokens.");
            auto t = tokenize(x);
            for (const int32_t i : t) if (i < 0 || i >= tok_.size()) throw invalid("Prompt contains invalid tokens");
            return t;
        };
        std::vector<std::vector<int32_t>> out;
        if (p.is_arr() && std::none_of(p.arr().begin(), p.arr().end(), [](const Json & e) { return e.is_int(); })) for (const Json & x : p.arr()) out.push_back(one(x));
        else out.push_back(one(p));
        if (out.empty()) throw invalid("\"prompt\" must not be empty");
        return out;
    }

    Json slots(); Json health(const HttpRequest & r, int & status); std::string metrics();
    Json props() const, models() const;
    void worker();
};

// ---- one prompt through the session, and its output in the request's format ----

class Run {
public:
    Run(Api & a, const Gen & g, HttpCall & call, std::vector<int32_t> prompt, std::vector<PictureAt> pics, int index, const Json & shown) : a_(a), g_(g), call_(call), prompt_(std::move(prompt)), pics_(std::move(pics)), index_(index), shown_(shown) { out_.stops = g.stop; }

    // the response object; null for a stream (written here, without the last "[DONE]") and for a client that has left
    Json exec(std::unique_ptr<Constraint> con, bool thinking_open);

private:
    Api & a_; const Gen & g_; HttpCall & call_;
    std::vector<int32_t> prompt_; std::vector<PictureAt> pics_; int index_; const Json & shown_;
    GenStats st_; Outlet out_; std::unique_ptr<ChatParser> parser_;
    int n_ = 0; End end_ = End::None; bool truncated_ = false;
    bool begun_ = false, think_open_ = false;
    std::string events_;                     // of this callback: sent together
    Json probs_ = list(), all_probs_ = list(); // of the tokens not shown yet (without a stream: of all); of all, native format
    // Messages: content blocks. Responses: output items.
    enum Kind { None, Thinking, Content, Tool } kind_ = None;
    int block_ = -1, seq_ = 0, tool_ = -1;
    const std::string rs_id_ = random_id("rs_"), msg_id_ = random_id("msg_"), resp_id_ = random_id("resp_");

    void tokens(const TokenOut * t, int n);
    void token(const TokenOut & t);
    void deliver(const std::string & text, ChatDelta d, bool always);
    ChatDelta parse(std::string_view text) { return shape(parser_->push(text)); }
    ChatDelta shape(ChatDelta d) { // reasoning_format "none": the reasoning stays in the content, its end marker too
        if (!g_.think_in_content) return d;
        std::string c = d.reasoning;
        if (think_open_ && (!d.content.empty() || !d.calls.empty())) { c += "</think>"; think_open_ = false; }
        d.content = c + d.content; d.reasoning.clear();
        return d;
    }
    std::string content() const { return g_.think_in_content && !parser_->reasoning().empty() ? parser_->reasoning() + (think_open_ ? "" : "</think>") + parser_->content() : parser_->content(); }
    std::string reasoning() const { return g_.think_in_content ? "" : parser_->reasoning(); }

    Json timings() const {
        const double n = st_.prompt_n, p = st_.prompt_ms, m = std::max(st_.predicted_ms, 0.001);
        Json t = obj({{"prompt_n", st_.prompt_n}, {"prompt_ms", p}, {"prompt_per_token_ms", n > 0 ? p / n : 0.0}, {"prompt_per_second", p > 0 ? 1e3 / p * n : 0.0}, {"predicted_n", n_}, {"predicted_ms", m}, {"predicted_per_token_ms", n_ > 0 ? m / n_ : 0.0},
            {"predicted_per_second", 1e3 / m * n_}, {"n_ctx", a_.n_ctx_}, {"n_past", st_.held}});
        if (st_.draft_n > 0) {
            Json by = list();
            for (int i = 0; i < 16 && st_.drafted_at[i] > 0; ++i) by.push(obj({{"depth", i + 1}, {"draft_n", st_.drafted_at[i]}, {"draft_n_accepted", st_.accepted_at[i]}}));
            t["draft_n"] = st_.draft_n; t["draft_n_accepted"] = st_.draft_accepted; t["draft_by_depth"] = by;
        }
        return t;
    }
    Json usage() const { return obj({{"completion_tokens", n_}, {"prompt_tokens", prompt_.size()}, {"total_tokens", n_ + (int) prompt_.size()}, {"prompt_tokens_details", obj({{"cached_tokens", st_.cached_n}})}}); }
    Json usage_responses() const { return obj({{"input_tokens", prompt_.size()}, {"output_tokens", n_}, {"total_tokens", n_ + (int) prompt_.size()}, {"input_tokens_details", obj({{"cached_tokens", st_.cached_n}})}}); }
    const char * finish_reason() const { return end_ == End::Limit ? "length" : parser_ && parser_->calls().size() ? "tool_calls" : "stop"; }
    const char * stop_reason() const { return end_ == End::Limit ? "max_tokens" : parser_->calls().size() ? "tool_use" : end_ == End::Word ? "stop_sequence" : "end_turn"; }

    void emit(const Json & j) { events_ += "data: "; events_ += j.dump(); events_ += "\n\n"; }
    void emit(const char * event, std::vector<Json::Member> v) { // Messages and Responses name their events
        v.insert(v.begin(), {"type", event});
        if (g_.api == Gen::Responses) v.emplace_back("sequence_number", seq_++);
        events_ += "event: "; events_ += event; events_ += "\n";
        emit(Json::object(std::move(v)));
    }
    bool send() { if (events_.empty()) return !call_.gone(); const bool ok = call_.write(events_); events_.clear(); return ok; }

    Json chunk(Json delta, Json finish = nullptr) const {
        return obj({{"choices", list({obj({{"finish_reason", std::move(finish)}, {"index", 0}, {"delta", std::move(delta)}})})}, {"created", time(nullptr)}, {"id", g_.id}, {"model", g_.model}, {"object", "chat.completion.chunk"}});
    }
    Json text_object(const std::string & text, Json finish) const {
        return obj({{"choices", list({obj({{"text", text}, {"index", index_}, {"logprobs", probs_.size() ? obj({{"content", probs_}}) : Json()}, {"finish_reason", std::move(finish)}})})}, {"created", time(nullptr)}, {"model", g_.model}, {"object", "text_completion"}});
    }
    Json native_final() const;
    Json probs_of(const TokenOut & t) const;
    Json item(Kind k, size_t call = 0) const;
    Json output_items() const;
    void begin();
    void open(Kind k, const ChatDelta::Call * c = nullptr);
    void close();
    Json finish();
};

Json Run::probs_of(const TokenOut & t) const {
    const bool post = g_.s.post_sampling_probs;
    if (g_.api == Gen::Raw) { // the old format: text and probability
        const auto text = [&](int32_t id) { std::string s = a_.tok_.piece(id, true); if (s.size() == 1 && (s[0] & 0x80)) { char b[16]; snprintf(b, sizeof b, "byte: \\x%02x", (unsigned char) s[0]); s = b; } return s; };
        Json top = list();
        for (auto & [id, p] : t.top) top.push(obj({{"tok_str", text(id)}, {"prob", post ? p : std::exp(p)}}));
        return obj({{"content", text(t.tok)}, {"probs", top}});
    }
    const auto entry = [&](int32_t id, float p) {
        const std::string s = a_.tok_.piece(id, false); Json bytes = list();
        for (const char c : s) bytes.push((int) (unsigned char) c);
        return obj({{"id", id}, {"token", s.substr(0, whole_chars(s))}, {"bytes", bytes}, {post ? "prob" : "logprob", p}});
    };
    Json top = list(), e = entry(t.tok, t.logprob);
    for (auto & [id, p] : t.top) top.push(entry(id, p));
    e[post ? "top_probs" : "top_logprobs"] = top;
    return e;
}

void Run::begin() { // what a stream starts with
    if (begun_) return;
    begun_ = true;
    if (g_.api == Gen::Chat) emit(chunk(obj({{"role", "assistant"}, {"content", nullptr}})));
    else if (g_.api == Gen::Messages) emit("message_start", {{"message", obj({{"id", g_.id}, {"type", "message"}, {"role", "assistant"}, {"content", list()}, {"model", g_.model}, {"stop_reason", nullptr}, {"stop_sequence", nullptr},
        {"usage", obj({{"cache_read_input_tokens", st_.cached_n}, {"input_tokens", (int) prompt_.size() - st_.cached_n}, {"output_tokens", 0}})}})}});
    else if (g_.api == Gen::Responses) for (const char * e : {"response.created", "response.in_progress"})
        emit(e, {{"response", obj({{"id", resp_id_}, {"object", "response"}, {"created_at", time(nullptr)}, {"status", "in_progress"}, {"model", g_.model}, {"output", list()}})}});
}

void Run::open(Kind k, const ChatDelta::Call * c) {
    close();
    kind_ = k; ++block_;
    if (g_.api == Gen::Messages) {
        emit("content_block_start", {{"index", block_}, {"content_block", k == Thinking ? obj({{"type", "thinking"}, {"thinking", ""}, {"signature", ""}}) : k == Content ? obj({{"type", "text"}, {"text", ""}}) : obj({{"type", "tool_use"}, {"id", c->id}, {"name", c->name}, {"input", Json::object()}})}});
        return;
    }
    if (c) tool_ = c->index;
    emit("response.output_item.added", {{"item", k == Thinking ? obj({{"id", rs_id_}, {"summary", list()}, {"type", "reasoning"}, {"content", list()}, {"encrypted_content", ""}, {"status", "in_progress"}})
        : k == Content ? obj({{"content", list()}, {"id", msg_id_}, {"role", "assistant"}, {"status", "in_progress"}, {"type", "message"}})
        : obj({{"id", "fc_" + c->id}, {"arguments", ""}, {"call_id", "fc_" + c->id}, {"name", c->name}, {"type", "function_call"}, {"status", "in_progress"}})}, {"output_index", block_}});
    if (k == Content) emit("response.content_part.added", {{"item_id", msg_id_}, {"part", obj({{"type", "output_text"}, {"text", ""}, {"annotations", list()}})}, {"output_index", block_}, {"content_index", 0}});
}

void Run::close() {
    const Kind k = kind_; kind_ = None;
    if (k == None) return;
    if (g_.api == Gen::Messages) {
        if (k == Thinking) emit("content_block_delta", {{"index", block_}, {"delta", obj({{"type", "signature_delta"}, {"signature", ""}})}});
        emit("content_block_stop", {{"index", block_}});
        return;
    }
    const Json it = item(k, (size_t) std::max(tool_, 0));
    if (k == Content) {
        emit("response.output_text.done", {{"item_id", msg_id_}, {"text", content()}, {"output_index", block_}, {"content_index", 0}});
        emit("response.content_part.done", {{"item_id", msg_id_}, {"part", it.at("content").arr()[0]}, {"output_index", block_}, {"content_index", 0}});
    } else if (k == Tool) emit("response.function_call_arguments.done", {{"item_id", it.at("id")}, {"arguments", it.at("arguments")}, {"output_index", block_}});
    emit("response.output_item.done", {{"item", it}, {"output_index", block_}});
}

Json Run::item(Kind k, size_t call) const {
    if (k == Thinking) return obj({{"id", rs_id_}, {"summary", list()}, {"type", "reasoning"}, {"content", list({obj({{"text", reasoning()}, {"type", "reasoning_text"}})})}, {"encrypted_content", ""}, {"status", "completed"}});
    if (k == Content) return obj({{"content", list({obj({{"type", "output_text"}, {"annotations", list()}, {"logprobs", list()}, {"text", content()}})})}, {"id", msg_id_}, {"role", "assistant"}, {"status", "completed"}, {"type", "message"}});
    const ToolCall & c = parser_->calls().at(call);
    return obj({{"type", "function_call"}, {"status", "completed"}, {"arguments", c.arguments}, {"call_id", "fc_" + c.id}, {"name", c.name}, {"id", "fc_" + c.id}});
}

Json Run::output_items() const {
    Json out = list();
    if (!reasoning().empty()) out.push(item(Thinking));
    if (!content().empty()) out.push(item(Content));
    for (size_t i = 0; i < parser_->calls().size(); ++i) out.push(item(Tool, i));
    return out;
}

// the events for some new text; always: also when it is empty (the native formats send one event per token)
void Run::deliver(const std::string & text, ChatDelta d, bool always) {
    if (!g_.stream) return;
    begin();
    const auto dress = [&](Json & j) { if (g_.token_timings) j["timings"] = timings(); };
    if (g_.api == Gen::Raw) {
        if (text.empty() && !always) return;
        Json j = obj({{"content", text}, {"stop", false}, {"id_slot", 0}, {"multimodal", false}});
        if (probs_.size()) j["completion_probabilities"] = probs_;
        dress(j); emit(j); probs_ = list();
    } else if (g_.api == Gen::Text) {
        if (text.empty() && !always) return;
        Json j = text_object(text, nullptr);
        j["id"] = g_.id;
        dress(j); emit(j); probs_ = list();
    } else if (g_.api == Gen::Chat) {
        std::vector<Json> parts;
        if (!d.reasoning.empty()) parts.push_back(obj({{"reasoning_content", d.reasoning}}));
        if (!d.content.empty()) parts.push_back(obj({{"content", d.content}}));
        for (auto & c : d.calls) {
            Json t = obj({{"index", c.index}}), f = Json::object();
            if (!c.id.empty()) { t["id"] = c.id; t["type"] = "function"; }
            if (!c.name.empty()) f["name"] = c.name;
            if (!c.arguments.empty() || !c.name.empty()) f["arguments"] = c.arguments;
            t["function"] = f;
            parts.push_back(obj({{"tool_calls", list({t})}}));
        }
        for (size_t i = 0; i < parts.size(); ++i) {
            Json j = chunk(std::move(parts[i]));
            if (i + 1 == parts.size()) {
                if (probs_.size()) { j["choices"].arr()[0]["logprobs"] = obj({{"content", probs_}}); probs_ = list(); }
                dress(j);
            }
            emit(j);
        }
    } else {
        const bool msg = g_.api == Gen::Messages;
        if (!d.reasoning.empty()) {
            if (kind_ != Thinking) open(Thinking);
            if (msg) emit("content_block_delta", {{"index", block_}, {"delta", obj({{"type", "thinking_delta"}, {"thinking", d.reasoning}})}});
            else emit("response.reasoning_text.delta", {{"delta", d.reasoning}, {"item_id", rs_id_}, {"output_index", block_}, {"content_index", 0}});
        }
        if (!d.content.empty()) {
            if (kind_ != Content) open(Content);
            if (msg) emit("content_block_delta", {{"index", block_}, {"delta", obj({{"type", "text_delta"}, {"text", d.content}})}});
            else emit("response.output_text.delta", {{"item_id", msg_id_}, {"delta", d.content}, {"output_index", block_}, {"content_index", 0}});
        }
        for (auto & c : d.calls) {
            if (!c.id.empty() || !c.name.empty()) open(Tool, &c);
            if (c.arguments.empty()) continue;
            if (msg) emit("content_block_delta", {{"index", block_}, {"delta", obj({{"type", "input_json_delta"}, {"partial_json", c.arguments}})}});
            else emit("response.function_call_arguments.delta", {{"delta", c.arguments}, {"item_id", "fc_" + parser_->calls().at((size_t) tool_).id}, {"output_index", block_}});
        }
    }
}

void Run::token(const TokenOut & t) {
    ++n_;
    const bool eog = a_.tok_.is_eog(t.tok);
    const bool shown = g_.is_chat() && std::find(a_.markers_.begin(), a_.markers_.end(), t.tok) != a_.markers_.end();
    if (g_.s.n_probs > 0) { probs_.push(probs_of(t)); if (g_.api == Gen::Raw) all_probs_.push(probs_.arr().back()); }
    const std::string text = out_.push(eog ? "" : a_.tok_.piece(t.tok, shown), eog);
    if (!out_.word.empty()) end_ = End::Word;
    else if (eog) end_ = End::Eos;
    else if (n_ == g_.limit) end_ = End::Limit;
    if (!out_.whole) return;
    deliver(text, parser_ && !text.empty() ? parse(text) : ChatDelta(), true);
}

Json Run::native_final() const {
    Json j = obj({{"content", g_.stream ? "" : out_.text}, {"generated_text", out_.text}, {"id_slot", 0}, {"stop", true}, {"model", a_.cfg_.alias}, {"tokens_predicted", n_}, {"tokens_evaluated", prompt_.size()}, {"generation_settings", g_.settings},
        {"prompt", shown_}, {"truncated", truncated_}, {"stopped_eos", end_ == End::Eos}, {"stopped_word", end_ == End::Word}, {"stopped_limit", end_ == End::Limit}, {"stopping_word", out_.word}, {"tokens_cached", st_.held}, {"timings", timings()}});
    if (g_.s.n_probs > 0) j["completion_probabilities"] = all_probs_;
    return j;
}

Json Run::finish() {
    if (end_ != End::Word) { // text held back for a stop string or a character that never came
        const std::string rest = out_.push("", true);
        if (!rest.empty()) deliver(rest, parser_ ? parse(rest) : ChatDelta(), false);
    }
    if (parser_) deliver("", shape(parser_->finish()), false);
    const time_t t = time(nullptr);
    switch (g_.api) {
        case Gen::Raw: {
            const Json j = native_final();
            if (!g_.stream) return j;
            emit(j);
            break;
        }
        case Gen::Text: {
            if (g_.stream) { begin(); probs_ = list(); }
            Json j = text_object(g_.stream ? "" : out_.text, finish_reason());
            j["usage"] = usage(); j["id"] = g_.id; j["timings"] = timings();
            if (!g_.stream) return j;
            emit(j);
            break;
        }
        case Gen::Chat: {
            if (g_.stream) {
                begin();
                Json last = chunk(Json::object(), finish_reason());
                if (g_.usage) { emit(last); last = obj({{"choices", list()}, {"created", t}, {"id", g_.id}, {"model", g_.model}, {"object", "chat.completion.chunk"}, {"usage", usage()}}); }
                last["timings"] = timings();
                emit(last);
                break;
            }
            Json m = obj({{"role", "assistant"}, {"content", content()}});
            if (const std::string r = reasoning(); !r.empty()) m["reasoning_content"] = r;
            for (auto & c : parser_->calls()) m["tool_calls"].push(obj({{"type", "function"}, {"function", obj({{"name", c.name}, {"arguments", c.arguments}})}, {"id", c.id}}));
            Json ch = obj({{"finish_reason", finish_reason()}, {"index", 0}, {"message", m}});
            if (probs_.size()) ch["logprobs"] = obj({{"content", probs_}});
            return obj({{"choices", list({ch})}, {"created", t}, {"model", g_.model}, {"object", "chat.completion"}, {"usage", usage()}, {"id", g_.id}, {"timings", timings()}});
        }
        case Gen::Responses: {
            const bool cut = end_ == End::Limit; const char * const how = cut ? "incomplete" : "completed";
            const Json why = cut ? obj({{"reason", "max_output_tokens"}}) : Json();
            if (!g_.stream) return obj({{"completed_at", t}, {"created_at", t}, {"id", resp_id_}, {"model", g_.model}, {"object", "response"}, {"output", output_items()}, {"status", how}, {"incomplete_details", why}, {"usage", usage_responses()}});
            begin(); close();
            emit(cut ? "response.incomplete" : "response.completed", {{"response", obj({{"id", resp_id_}, {"object", "response"}, {"created_at", t}, {"status", how}, {"incomplete_details", why}, {"model", g_.model}, {"output", output_items()}, {"usage", usage_responses()}})}});
            break;
        }
        case Gen::Messages: {
            const Json word = out_.word.empty() ? Json() : Json(out_.word);
            if (g_.stream) {
                begin(); close();
                emit("message_delta", {{"delta", obj({{"stop_reason", stop_reason()}, {"stop_sequence", word}})}, {"usage", obj({{"output_tokens", n_}})}});
                emit("message_stop", {});
                break;
            }
            Json c = list();
            if (const std::string r = reasoning(); !r.empty()) c.push(obj({{"type", "thinking"}, {"thinking", r}, {"signature", ""}}));
            if (const std::string s = content(); !s.empty()) c.push(text_part(s));
            for (auto & x : parser_->calls()) { Json in = Json::object(); try { in = Json::parse(x.arguments); } catch (const JsonError &) {} c.push(obj({{"type", "tool_use"}, {"id", x.id}, {"name", x.name}, {"input", in}})); }
            return obj({{"id", g_.id}, {"type", "message"}, {"role", "assistant"}, {"content", c}, {"model", g_.model}, {"stop_reason", stop_reason()}, {"stop_sequence", word},
                {"usage", obj({{"cache_read_input_tokens", st_.cached_n}, {"input_tokens", (int) prompt_.size() - st_.cached_n}, {"output_tokens", n_}})}});
        }
    }
    send();
    return nullptr;
}

Json Run::exec(std::unique_ptr<Constraint> con, bool thinking_open) {
    if (g_.is_chat()) { parser_ = ChatParser::make(thinking_open, g_.chat.tools, g_.parse_tools()); think_open_ = thinking_open; }
    Status & all = a_.st_; Slot * free = all.slot;
    {
        std::lock_guard g(all.mu);
        while (free->busy && free < all.slot + N_CHATS - 1) ++free;
        Slot & s = *free; s.busy = true; s.eos = s.word = s.limited = false; s.stop_word.clear(); s.task = a_.n_tasks_++; s.n_prompt = (int) prompt_.size(); s.n_read = s.n_cached = s.n_out = 0; s.limit = g_.limit;
        s.prompt = shown_; s.settings = g_.settings; s.held = prompt_;
    }
    Slot & s = *free;
    struct Idle { Status & a; Slot & s; ~Idle() { std::lock_guard g(a.mu); s.busy = false; } } idle{all, s};

    GenRequest r;
    r.prompt = prompt_; r.pictures = std::move(pics_); r.max_tokens = g_.limit; r.sampling = g_.s; r.constraint = std::move(con); r.cache_prompt = g_.cache; r.fixed = g_.fixed;
    const auto t0 = Clock::now();
    const auto alive = [&] { return !a_.cancel_ && !call_.gone(); };
    r.alive = alive;
    Stop why = Stop::Eos;
    if (!prompt_.empty()) why = a_.ses_.generate(r, st_,
        [&](int done, int total, int cached) {
            { std::lock_guard g(all.mu); s.n_read = done; s.n_cached = cached; }
            if (g_.progress && g_.stream && alive()) {
                const Json p = obj({{"total", prompt_.size()}, {"cache", cached}, {"processed", cached + done}, {"time_ms", (int64_t) ms_since(t0)}}); (void) total;
                if (g_.api == Gen::Chat) { begin(); Json j = chunk(Json::object()); j["prompt_progress"] = p; emit(j); }
                else if (g_.api == Gen::Raw) emit(obj({{"content", ""}, {"stop", false}, {"id_slot", 0}, {"multimodal", false}, {"prompt_progress", p}}));
                return send();
            }
            return alive();
        },
        [&](const TokenOut * t, int n) {
            const int had = n_;
            for (int i = 0; i < n && end_ == End::None; ++i) token(t[i]);
            { std::lock_guard g(all.mu); s.n_out = n_; s.n_read = st_.prompt_n; s.n_cached = st_.cached_n; for (int i = 0; i < n_ - had; ++i) s.held.push_back(t[i].tok); }
            return alive() && send() && end_ == End::None;
        });
    if (a_.cancel_) throw ApiError(503, "unavailable_error", "The server is shutting down");
    if (call_.gone()) return nullptr;
    if (end_ == End::None) { end_ = why == Stop::Eos ? End::Eos : End::Limit; truncated_ = why == Stop::Context; }
    if (why == Stop::Eos && end_ == End::Eos) n_ = std::max(n_, st_.predicted_n); // a session that keeps the end token to itself
    const Json j = finish();
    {
        std::lock_guard g(all.mu);
        s.eos = end_ == End::Eos; s.word = end_ == End::Word; s.limited = end_ == End::Limit; s.stop_word = out_.word; s.n_out = n_;
        all.prompt_total += st_.prompt_n; all.prompt_ms += st_.prompt_ms; all.out_total += n_; all.out_ms += st_.predicted_ms; all.drafted += st_.draft_n; all.accepted += st_.draft_accepted; ++all.requests;
        all.last_read = st_.prompt_ms > 0 ? 1e3 * st_.prompt_n / st_.prompt_ms : 0; all.last_write = st_.predicted_ms > 0 ? 1e3 * n_ / st_.predicted_ms : 0;
        printf("task %ld: read %d tokens (%d cached) at %.1f/s, wrote %d at %.2f/s, drafts %d of %d, %s\n", s.task, st_.prompt_n, st_.cached_n, all.last_read, n_, all.last_write, st_.draft_accepted, st_.draft_n,
            end_ == End::Eos ? "end" : end_ == End::Word ? "stop string" : "limit");
        fflush(stdout);
    }
    return j;
}

// ---- requests -> Gen ----

Gen Api::common(const Json & b, Gen::Api api) const {
    Gen g; g.api = api; Sampling & s = g.s; s = cfg_.sampling;
    g.stream = field(b, "stream", false);
    g.usage = field(member(b, "stream_options"), "include_usage", false);
    g.token_timings = field(b, "timings_per_token", false);
    g.progress = field(b, "return_progress", false);
    g.cache = field(b, "cache_prompt", true);
    g.model = field(b, "model", ""); if (g.model.empty()) g.model = cfg_.alias;
    g.id = random_id("chatcmpl-");
    g.limit = field(b, "n_predict", field(b, "max_tokens", field(b, "max_completion_tokens", -1)));
    if (g.limit < 0) g.limit = -1; else if (g.limit == 0) g.limit = 1; // the old server writes one token, too

    s.temp = field(b, "temperature", s.temp); s.dynatemp_range = field(b, "dynatemp_range", s.dynatemp_range); s.dynatemp_exp = field(b, "dynatemp_exponent", s.dynatemp_exp);
    s.top_k = field(b, "top_k", s.top_k); s.top_p = field(b, "top_p", s.top_p); s.min_p = field(b, "min_p", s.min_p); s.tfs_z = field(b, "tfs_z", s.tfs_z); s.typical_p = field(b, "typical_p", s.typical_p);
    s.top_n_sigma = field(b, "top_n_sigma", s.top_n_sigma); s.xtc_prob = field(b, "xtc_probability", s.xtc_prob); s.xtc_threshold = field(b, "xtc_threshold", s.xtc_threshold);
    s.repeat_last_n = field(b, "repeat_last_n", s.repeat_last_n); s.repeat_penalty = field(b, "repeat_penalty", s.repeat_penalty); s.presence_penalty = field(b, "presence_penalty", s.presence_penalty); s.frequency_penalty = field(b, "frequency_penalty", s.frequency_penalty);
    s.dry_multiplier = field(b, "dry_multiplier", s.dry_multiplier); s.dry_allowed_length = field(b, "dry_allowed_length", s.dry_allowed_length); s.dry_last_n = field(b, "dry_penalty_last_n", s.dry_last_n);
    if (const float x = field(b, "dry_base", s.dry_base); x >= 1.0f) s.dry_base = x;
    s.mirostat = field(b, "mirostat", s.mirostat); s.mirostat_tau = field(b, "mirostat_tau", s.mirostat_tau); s.mirostat_eta = field(b, "mirostat_eta", s.mirostat_eta);
    s.adaptive_target = field(b, "adaptive_target", s.adaptive_target); s.adaptive_decay = field(b, "adaptive_decay", s.adaptive_decay);
    s.n_probs = std::clamp(field(b, "n_probs", 0), 0, MOST_PROBS); s.min_keep = field(b, "min_keep", s.min_keep); s.post_sampling_probs = field(b, "post_sampling_probs", false); s.ignore_eos = field(b, "ignore_eos", false);
    for (const float x : {s.temp, s.dynatemp_range, s.dynatemp_exp, s.top_p, s.min_p, s.tfs_z, s.typical_p, s.top_n_sigma, s.xtc_prob, s.xtc_threshold, s.repeat_penalty, s.presence_penalty, s.frequency_penalty, s.dry_multiplier, s.dry_base, s.mirostat_tau, s.mirostat_eta, s.adaptive_target, s.adaptive_decay})
        if (!std::isfinite(x)) throw invalid("Error: non-finite sampling parameter");
    if (s.repeat_penalty <= 0.0f) throw invalid("Error: repeat_penalty must be > 0");
    if (s.repeat_last_n < -1) throw invalid("Error: repeat_last_n must be >= -1");
    if (s.dry_last_n < -1) throw invalid("Error: dry_penalty_last_n must be >= -1");
    if (s.dry_allowed_length < 1) s.dry_allowed_length = 1;
    s.seed = field(b, "seed", s.seed);
    if (s.seed < 0 || s.seed == 4294967295) s.seed = random32() & 0x7fffffff;

    if (const Json * d = b.find("dry_sequence_breakers")) {
        s.dry_breakers.clear();
        if (d->is_arr()) for (const Json & x : d->arr()) if (x.is_str() && s.dry_breakers.size() < 64) s.dry_breakers.push_back(x.as_str());
        if (s.dry_breakers.empty()) throw invalid("Error: dry_sequence_breakers must be a non-empty array of strings");
    }
    if (const Json * l = b.find("logit_bias"); l && (l->is_arr() || l->is_obj())) { // [[id or text, bias or false], ...] or {"id or text": bias, ...}
        std::map<int32_t, float> bias;
        const auto set = [&](const Json & key, const Json & v) {
            if (!v.is_num() && !(v.is_bool() && !v.as_bool())) return;
            const float x = v.is_num() ? (float) v.as_num() : -INFINITY;
            if (v.is_num() && !std::isfinite(x)) throw invalid("Error: non-finite logit_bias");
            if (key.is_int()) { if (key.as_int() >= 0 && key.as_int() < tok_.size()) bias[(int32_t) key.as_int()] = x; }
            else if (key.is_str()) for (const int32_t t : tok_.encode(key.as_str(), false)) bias[t] = x;
        };
        if (l->is_arr()) { for (const Json & e : l->arr()) if (e.is_arr() && e.size() == 2) set(e[0], e[1]); }
        else for (auto & [k, v] : l->obj()) { char * end; const long id = !k.empty() && !std::isspace((unsigned char) k[0]) ? strtol(k.c_str(), &end, 10) : (end = const_cast<char *>(k.c_str()), 0); set(!k.empty() && !*end ? Json(id) : Json(k), v); }
        s.logit_bias.assign(bias.begin(), bias.end());
    }
    if (const Json * o = b.find("samplers"); o && (o->is_arr() || o->is_str())) {
        s.order = {""}; // not the default, even if nothing follows
        if (o->is_arr()) { for (const Json & x : o->arr()) for (auto & k : kSamplers) if (x.is_str() && x.as_str() == k.first) s.order.push_back(k.first); }
        else for (const char c : o->as_str()) for (auto & k : kSamplers) if (c == k.second) s.order.push_back(k.first);
        if (s.temp > 0 && std::find(s.order.begin(), s.order.end(), "temperature") == s.order.end()) { s.temp = 1.0f; s.dynatemp_range = 0.0f; }
    }
    if (const Json * w = b.find("stop"); w && w->is_str()) g.stop = {w->as_str()};
    else if (w && w->is_arr()) for (const Json & x : w->arr()) if (x.is_str()) g.stop.push_back(x.as_str());
    std::erase(g.stop, "");
    g.grammar = field(b, "grammar", ""); g.schema = member(b, "json_schema");
    return g;
}

Gen Api::chat_request(Json b, Gen::Api api) const {
    Gen g = common(b, api);
    ChatRequest & c = g.chat;
    c.tools = member(b, "tools"); c.tool_choice = member(b, "tool_choice"); c.kwargs = member(b, "chat_template_kwargs");
    c.parallel_tool_calls = field(b, "parallel_tool_calls", true); c.add_generation_prompt = field(b, "add_generation_prompt", true);
    if (!c.kwargs.is_obj()) c.kwargs = Json::object();
    if (!g.schema.is_null() && !g.grammar.empty()) throw std::runtime_error("Cannot use both json_schema and grammar");
    if (!g.schema.is_null()) c.response_format = obj({{"type", "json_schema"}, {"json_schema", obj({{"schema", g.schema}})}});
    if (const Json f = member(b, "response_format"); f.is_obj()) {
        const std::string t = field(f, "type", "");
        if (t == "json_object" || t == "json_schema") c.response_format = f;
        else if (!t.empty() && t != "text") throw std::runtime_error("response_format type must be one of \"text\" or \"json_object\", but got: " + t);
    }
    if (!b.has("messages")) throw std::runtime_error("'messages' is required");
    c.messages = std::move(b["messages"]);
    if (!c.messages.is_arr()) throw std::runtime_error("Expected 'messages' to be an array");
    for (const Json & m : c.messages.arr()) {
        const Json * content = m.find("content");
        if (field(m, "role", "") != "assistant") { if (!content) throw std::runtime_error("All non-assistant messages must contain 'content'"); }
        else if (!content && !m.has("tool_calls")) throw std::runtime_error("Assistant message must contain either 'content' or 'tool_calls'!");
        if (!content || content->is_str() || content->is_null()) continue;
        if (!content->is_arr()) throw std::runtime_error("Expected 'content' to be a string or an array");
        for (const Json & p : content->arr()) {
            const std::string t = field(p, "type", "");
            if ((t == "image_url" && !cfg_.vision) || t == "input_audio") throw std::runtime_error(std::string(t == "image_url" ? "image" : "audio") + " input is not supported - hint: if this is unexpected, you may need to provide the mmproj");
            if (t != "text" && t != "image_url") throw std::runtime_error("unsupported content[].type");
        }
    }
    const std::string choice = c.tool_choice.is_str() ? c.tool_choice.as_str() : "auto";
    if (choice != "auto" && choice != "none" && choice != "required") throw std::runtime_error("Invalid tool_choice: " + choice);
    if (g.parse_tools() && b.has("grammar")) throw std::runtime_error("Cannot use custom grammar constraints with tools.");
    if (const std::string f = field(b, "reasoning_format", "deepseek"); f == "none") g.think_in_content = true;
    else if (f != "deepseek" && f != "deepseek-legacy" && f != "auto") throw std::runtime_error("Unknown reasoning format: " + f);
    if (c.kwargs.has("enable_thinking") && c.kwargs.at("enable_thinking").is_str()) throw std::runtime_error("invalid type for \"enable_thinking\" (expected boolean, got string)");
    // the standard fields for what the template takes as arguments
    if (const std::string t = field(member(b, "thinking"), "type", ""); !t.empty() && !c.kwargs.has("enable_thinking")) c.kwargs["enable_thinking"] = t != "disabled";
    if (!c.kwargs.has("reasoning_effort")) {
        const Json e = b.has_value("reasoning_effort") ? b.at("reasoning_effort") : member(member(b, "reasoning"), "effort");
        if (e.is_int()) c.kwargs["reasoning_effort"] = e;
        else for (const char * k : {"none", "minimal", "low", "medium", "high", "xhigh", "max"}) if (e == Json(k)) c.kwargs["reasoning_effort"] = e;
    }
    if (field(c.kwargs, "reasoning_effort", "") == "none" && !c.kwargs.has("enable_thinking")) c.kwargs["enable_thinking"] = false;

    if (c.messages.size() && field(c.messages.arr().back(), "role", "") == "assistant") { // a started answer to go on with
        const Json last = c.messages.arr().back();
        c.messages.arr().pop_back();
        if (c.messages.size() && field(c.messages.arr().back(), "role", "") == "assistant") throw std::runtime_error("Cannot have 2 or more assistant messages at the end of the list.");
        const bool off = !field(c.kwargs, "enable_thinking", true) || !field(c.kwargs, "thinking", true) || field(c.kwargs, "thinking_mode", "") == "chat";
        if (!off) throw std::runtime_error("Assistant response prefill is incompatible with enable_thinking.");
        c.add_generation_prompt = true;
        const Json t = member(last, "content");
        if (t.is_str()) g.prefill = t.as_str();
        else if (t.is_arr()) for (const Json & p : t.arr()) g.prefill += field(p, "text", "");
    }
    if (field(b, "n", 1) != 1) throw std::runtime_error("Only one completion choice is allowed");
    g.budget = field(b, "thinking_budget_tokens", -1);
    if (field(b, "logprobs", false)) {
        if (g.stream && c.tools.is_arr() && c.tools.size()) throw std::runtime_error("logprobs is not supported with tools + stream");
        g.s.n_probs = std::clamp(field(b, "top_logprobs", 20), 0, MOST_PROBS);
        if (g.s.n_probs == 0) g.s.n_probs = 1; // the token's own probability is wanted all the same
    } else if (b.has_value("top_logprobs")) throw std::runtime_error("top_logprobs requires logprobs to be set to true");
    return g;
}

// ---- the inference side ----

void Api::generation(const Ctx & c, Gen g) {
    if (g.stream && cfg_.keepalive_s > 0) c.call->heartbeat(stream_head(c.cors), g.api == Gen::Messages ? "event: ping\ndata: {\"type\": \"ping\"}\n\n" : ": keep-alive\n\n", cfg_.keepalive_s);
    push(c, g.api, [this, g = std::make_shared<Gen>(std::move(g)), call = c.call, cors = c.cors] { run_generation(*g, *call, cors); });
}

void Api::run_generation(Gen & g, HttpCall & call, const HttpHeaders & cors) {
    std::vector<std::vector<int32_t>> in; std::vector<Json> shown; std::vector<PictureAt> pics;
    bool thinking = false;
    if (g.is_chat()) {
        ChatPrompt p; try { p = render(g); } catch (const ApiError &) { throw; } catch (const std::exception & e) { throw invalid(e.what()); }
        thinking = p.thinking_open;
        in.push_back(tokens(p, pics, call, &g.fixed)); shown.push_back(std::move(p.text));
    } else if (g.infill) {
        std::vector<int32_t> t;
        const auto put = [&](const char * mark, const std::string & s) { t.push_back(tok_.find(mark)); const auto e = tok_.encode(s, false); t.insert(t.end(), e.begin(), e.end()); };
        put("<｜fim▁begin｜>", field(g.prompt, "input_prefix", "") + field(g.prompt, "prompt", "")); put("<｜fim▁hole｜>", field(g.prompt, "input_suffix", "")); put("<｜fim▁end｜>", "");
        shown.push_back(tok_.decode(t, true)); in.push_back(std::move(t));
    } else {
        in = prompts(g.prompt);
        for (size_t i = 0; i < in.size(); ++i) shown.push_back(in.size() == 1 ? g.prompt : g.prompt[i]);
    }
    for (auto & t : in) if ((int64_t) t.size() >= n_ctx_)
        throw ApiError(400, "exceed_context_size_error", "request (" + std::to_string(t.size()) + " tokens) exceeds the available context size (" + std::to_string(n_ctx_) + " tokens), try increasing it", obj({{"n_prompt_tokens", t.size()}, {"n_ctx", n_ctx_}}));

    g.settings = settings_json(cfg_, n_ctx_, &g, g.s.seed);
    if (g.stream) call.begin(stream_head(cors));
    Json out = list();
    for (size_t i = 0; i < in.size(); ++i) {
        std::unique_ptr<Constraint> con;
        try {
            if (!g.grammar.empty()) con = gbnf_constraint(tok_, g.grammar);
            else if (g.is_chat()) con = chat_constraint(tok_, g.chat, thinking);
            else if (!g.schema.is_null()) con = schema_constraint(tok_, g.schema);
        } catch (const std::exception & e) { throw invalid(std::string("Failed to parse grammar: ") + e.what()); }
        if (g.budget >= 0 && g.is_chat()) con = std::make_unique<ThinkBudget>(tok_, std::move(con), g.budget, thinking);
        out.push(Run(*this, g, call, std::move(in[i]), std::move(pics), (int) i, shown[i]).exec(std::move(con), thinking));
        if (call.gone()) return;
    }
    if (!g.stream) { call.respond(json_response(out.size() == 1 ? out.arr()[0] : out, 200, cors)); return; }
    if (g.api == Gen::Text || g.api == Gen::Chat) call.write("data: [DONE]\n\n");
    call.end();
}

void Api::worker() {
    const auto run = [this](Job & j) {
        if (j.call->gone()) return;
        std::exception_ptr err; try { j.run(); } catch (...) { err = std::current_exception(); }
        try { if (err) std::rethrow_exception(err); }
        catch (const std::exception & e) {
            if (!j.call->gone()) { fprintf(stderr, "request failed: %s\n", e.what()); fail(*j.call, e, j.api, j.cors); }
        }
    };
    for (;;) {
        {
            std::unique_lock l(mu_);
            cv_.wait(l, [&] { return stopping_ || !queue_.empty() || ses_.running(); });
            if (stopping_ && !ses_.running()) return;
            while (!queue_.empty() && ses_.running() < cfg_.chats) {
                if (queue_.front().alone && ses_.running()) break;
                auto j = std::make_shared<Job>(std::move(queue_.front())); queue_.pop_front();
                if (j->alone) { l.unlock(); run(*j); l.lock(); }
                else ses_.start([run, j] { run(*j); });
            }
        }
        ses_.pump();
    }
}

void Api::slot_action(const Ctx & c) {
    std::string action; c.req.param("action", &action);
    const std::string id = c.req.path.substr(7);
    if (id.empty() || id.find_first_not_of("0123456789") != std::string::npos) throw invalid("Invalid slot ID");
    if (action != "save" && action != "restore" && action != "erase") throw invalid("Invalid action");
    if (action != "erase" && cfg_.slot_save_path.empty()) throw unsupported("This server does not support slots action. Start it with `--slot-save-path`");
    std::string name;
    if (action != "erase") {
        const Json b = body(c);
        if (!b.has("filename")) throw std::runtime_error("[json.exception.out_of_range.403] key 'filename' not found");
        name = field(b, "filename", "");
        bool ok = !name.empty() && name.size() <= 255 && name.find("..") == std::string::npos && name[0] != ' ' && name.back() != ' ' && name.back() != '.';
        for (const char x : name) ok &= (unsigned char) x >= 32 && !strchr("/\\:*?\"<>|\x7f", x);
        if (!ok) throw invalid("Invalid filename");
    }
    if (strtol(id.c_str(), nullptr, 10) != 0) throw invalid("Invalid slot ID");
    push(c, Gen::Raw, [this, action, name, call = c.call, cors = c.cors] {
        const std::string path = (std::filesystem::path(cfg_.slot_save_path) / name).string();
        const auto t = Clock::now();
        Json j = obj({{"id_slot", 0}});
        const auto bytes = [&] { std::error_code e; const auto n = std::filesystem::file_size(path, e); return e ? (int64_t) 0 : (int64_t) n; };
        if (action == "erase") { j["n_erased"] = ses_.n_past(); ses_.clear(); }
        else try {
            j["filename"] = name;
            if (action == "save") { j["n_saved"] = ses_.save(path); j["n_written"] = bytes(); }
            else { j["n_restored"] = ses_.restore(path); j["n_read"] = bytes(); }
            j["timings"] = obj({{action == "save" ? "save_ms" : "restore_ms", ms_since(t)}});
        } catch (const std::exception & e) { throw invalid("Unable to " + action + " slot: " + e.what()); }
        { auto h = ses_.tokens(); std::lock_guard g(st_.mu); st_.slot[0].held = std::move(h); }
        call->respond(json_response(j, 200, cors, kPlainJson));
    }, true);
}

// ---- small endpoints ----

Json Api::slots() {
    std::lock_guard g(st_.mu);
    Json all = list();
    for (const Slot & s : st_.slot) {
        if (&s - st_.slot >= cfg_.chats) break;
        Json j = s.settings;
        j["id"] = (int) (&s - st_.slot); j["id_task"] = s.task; j["state"] = (int) s.busy; j["prompt"] = s.prompt; j["n_prompt_tokens"] = s.n_prompt; j["n_prompt_tokens_processed"] = s.n_read;
        j["next_token"] = obj({{"has_next_token", s.busy || s.task < 0}, {"n_remain", s.limit < 0 ? -1 : s.limit - s.n_out}, {"n_decoded", s.n_out}, {"stopped_eos", s.eos}, {"stopped_word", s.word}, {"stopped_limit", s.limited}, {"stopping_word", s.stop_word}});
        all.push(j);
    }
    return all;
}

Json Api::health(const HttpRequest & r, int & status) {
    int n; { std::lock_guard g(st_.mu); n = st_.busy(); }
    const bool busy = n == cfg_.chats;
    Json j = obj({{"status", busy ? "no slot available" : "ok"}, {"slots_idle", cfg_.chats - n}, {"slots_processing", n}});
    if (r.param("include_slots")) j["slots"] = slots();
    if (busy && r.param("fail_on_no_slot")) status = 503;
    return j;
}

std::string Api::metrics() {
    size_t waiting; { std::lock_guard g(mu_); waiting = queue_.size(); }
    std::lock_guard g(st_.mu);
    std::string o; char b[64];
    const auto put = [&](const char * name, const char * type, const char * help, double v) {
        snprintf(b, sizeof b, "%.10g", v);
        o += std::string("# HELP llamacpp:") + name + " " + help + "\n# TYPE llamacpp:" + name + " " + type + "\nllamacpp:" + name + " " + b + "\n";
    };
    put("prompt_tokens_total", "counter", "Number of prompt tokens processed.", (double) st_.prompt_total);
    put("prompt_seconds_total", "counter", "Prompt process time", st_.prompt_ms / 1e3);
    put("tokens_predicted_total", "counter", "Number of generation tokens processed.", (double) st_.out_total);
    put("tokens_predicted_seconds_total", "counter", "Predict process time", st_.out_ms / 1e3);
    put("draft_tokens_total", "counter", "Number of drafted tokens.", (double) st_.drafted);
    put("draft_tokens_accepted_total", "counter", "Number of drafted tokens accepted.", (double) st_.accepted);
    put("requests_total", "counter", "Number of finished generations.", (double) st_.requests);
    put("prompt_tokens_seconds", "gauge", "Prompt throughput of the last request in tokens/s.", st_.last_read);
    put("predicted_tokens_seconds", "gauge", "Generation throughput of the last request in tokens/s.", st_.last_write);
    put("kv_cache_usage_ratio", "gauge", "KV-cache usage. 1 means 100 percent usage.", (double) st_.slot[0].held.size() / n_ctx_);
    put("kv_cache_tokens", "gauge", "KV-cache tokens.", (double) st_.slot[0].held.size());
    put("requests_processing", "gauge", "Number of request processing.", st_.busy());
    put("requests_deferred", "gauge", "Number of request deferred.", (double) waiting);
    return o;
}

Json Api::props() const {
    const Json can = obj({{"vision", cfg_.vision}, {"audio", false}});
    return obj({{"system_prompt", ""}, {"model_alias", cfg_.alias}, {"model_path", cfg_.model_path}, {"default_generation_settings", settings_json(cfg_, n_ctx_, nullptr, cfg_.sampling.seed)}, {"total_slots", cfg_.chats}, {"model_name", cfg_.alias},
        {"chat_template", cfg_.chat_template}, {"chat_template_caps", Json::object()}, {"bos_token", tok_.piece(tok_.bos(), true)}, {"eos_token", tok_.piece(tok_.eos(), true)}, {"modalities", can}, {"n_ctx", n_ctx_}, {"cors_proxy_enabled", false}, {"build_info", cfg_.build}});
}

Json Api::models() const {
    const Json null, none = list();
    const Json info = obj({{"slug", cfg_.alias}, {"display_name", cfg_.alias}, {"description", null}, {"default_reasoning_level", null}, {"supported_reasoning_levels", none}, {"shell_type", "default"}, {"visibility", "list"}, {"supported_in_api", true},
        {"priority", 0}, {"additional_speed_tiers", none}, {"service_tiers", none}, {"default_service_tier", null}, {"availability_nux", null}, {"upgrade", null}, {"base_instructions", ""}, {"model_messages", null}, {"supports_reasoning_summaries", false},
        {"default_reasoning_summary", "auto"}, {"support_verbosity", false}, {"default_verbosity", null}, {"apply_patch_tool_type", null}, {"web_search_tool_type", "text"}, {"truncation_policy", obj({{"mode", "tokens"}, {"limit", n_ctx_}})},
        {"supports_parallel_tool_calls", false}, {"supports_image_detail_original", false}, {"context_window", n_ctx_}, {"max_context_window", n_ctx_}, {"auto_compact_token_limit", (int64_t) n_ctx_ * 9 / 10}, {"effective_context_window_percent", 95},
        {"experimental_supported_tools", none}, {"input_modalities", cfg_.vision ? list({"text", "image"}) : list({"text"})}, {"supports_search_tool", false}, {"use_responses_lite", false}, {"auto_review_model_override", null}, {"tool_mode", null}, {"multi_agent_version", null}});
    const Json meta = obj({{"vocab_type", 2}, {"n_vocab", tok_.size()}, {"n_ctx_train", 1048576}, {"n_embd", cfg_.n_embd}, {"n_params", cfg_.n_params}, {"size", cfg_.model_size}});
    return obj({{"object", "list"}, {"data", list({obj({{"id", cfg_.alias}, {"object", "model"}, {"created", time(nullptr)}, {"owned_by", "llamacpp"}, {"meta", meta}, {"max_model_len", n_ctx_}})})}, {"models", list({info})}});
}

void Api::route(const Ctx & c) {
    const std::string & p = c.req.path;
    if (c.req.method == "GET" || c.req.method == "HEAD") {
        if (p == "/") { HttpResponse r; r.type = "text/html; charset=utf-8"; r.headers = c.cors; r.body.assign(rx_webui, (size_t) (rx_webui_end - rx_webui)); c.call->respond(r); return; }
        if (p == "/health") { int status = 200; const Json j = health(c.req, status); c.call->respond(json_response(j, status, c.cors, kPlainJson)); return; }
        if (p == "/v1/models" || p == "/models") return reply(c, models());
        if (p == "/props") return reply(c, props());
        if (p == "/v1/props") return reply(c, obj({{"model_name", cfg_.alias}, {"model_path", cfg_.model_path}, {"modalities", obj({{"vision", cfg_.vision}, {"audio", false}})}, {"n_ctx", n_ctx_}}));
        if (p == "/slots") return reply(c, slots(), kPlainJson);
        if (p == "/slots/list") {
            Json all = list();
            for (int i = 0; i < cfg_.chats; ++i) { std::vector<int32_t> t; { std::lock_guard g(st_.mu); t = st_.slot[i].held; } all.push(obj({{"slot_id", i}, {"token_count", t.size()}, {"prompt", tok_.decode(t, true)}})); }
            return reply(c, all);
        }
        if (p == "/metrics") {
            HttpResponse r; r.type = "text/plain; version=0.0.4"; r.headers = c.cors; r.headers.emplace_back("Process-Start-Time-Unix", std::to_string(t_start_)); r.body = metrics();
            c.call->respond(r);
            return;
        }
        if (p == "/version") return reply(c, obj({{"version", 4}, {"features", obj({{"sql", false}, {"zstd_compression", false}})}, {"build", cfg_.build}}), kPlainJson);
        if (p == "/lora-adapters" || p == "/control-vectors") return reply(c, list(), kPlainJson);
    } else if (c.req.method == "POST") {
        if (p == "/v1/chat/completions" || p == "/chat/completions") return generation(c, chat_request(body(c), Gen::Chat));
        if (p == "/v1/responses" || p == "/responses") return generation(c, chat_request(from_responses(body(c)), Gen::Responses));
        if (p == "/v1/messages") return generation(c, chat_request(from_messages(body(c)), Gen::Messages));
        if (p == "/v1/messages/count_tokens") return aside(c, Gen::Messages, [this, call = c.call, g = std::make_shared<Gen>(chat_request(from_messages(body(c)), Gen::Messages))] { std::vector<PictureAt> pics; return obj({{"input_tokens", tokens(render(*g), pics, *call).size()}}); });
        if (p == "/apply-template") return reply(c, obj({{"prompt", render(chat_request(body(c), Gen::Chat)).text}}));
        if (p == "/completion" || p == "/completions") {
            const Json b = body(c);
            if (!b.has("prompt")) throw invalid("[json.exception.out_of_range.403] key 'prompt' not found");
            Gen g = common(b, Gen::Raw); g.prompt = b.at("prompt");
            return generation(c, std::move(g));
        }
        if (p == "/v1/completions") {
            const Json b = body(c);
            if (!b.has("prompt")) throw std::runtime_error("\"prompt\" is required");
            if (field(b, "n", 1) != 1) throw std::runtime_error("Only one completion choice is allowed");
            if (field(b, "echo", false)) throw std::runtime_error("Only no echo is supported");
            for (const char * k : {"best_of", "suffix"}) if (b.has(k)) throw std::runtime_error(std::string("Unsupported param: ") + k);
            Gen g = common(b, Gen::Text); g.prompt = b.at("prompt");
            if (const int n = field(b, "logprobs", 0); n > 0) g.s.n_probs = std::min(n, MOST_PROBS);
            return generation(c, std::move(g));
        }
        if (p == "/infill") {
            for (const char * k : {"<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>"}) if (tok_.find(k) < 0) throw unsupported("Infill is not supported by this model");
            const Json b = body(c);
            if (!b.has("input_prefix")) throw invalid("\"input_prefix\" is required");
            if (!b.has("input_suffix")) throw invalid("\"input_suffix\" is required");
            Gen g = common(b, Gen::Raw); g.infill = true; g.prompt = b;
            return generation(c, std::move(g));
        }
        if (p == "/tokenize") {
            const Json b = body(c); Json t = list();
            if (b.has("content")) for (const int32_t x : tokenize(b.at("content"))) t.push(x);
            return reply(c, obj({{"tokens", t}}));
        }
        if (p == "/detokenize") {
            const Json b = body(c), t = member(b, "tokens"); std::vector<int32_t> v;
            if (b.has("tokens")) {
                if (!t.is_arr()) throw type_error("array", t);
                for (const Json & x : t.arr()) { if (!x.is_num()) throw type_error("number", x); const double vv = x.as_num(); if (!std::isfinite(vv) || vv < INT32_MIN || vv > INT32_MAX) throw invalid("Invalid token id"); v.push_back((int32_t) vv); }
            }
            return reply(c, obj({{"content", tok_.decode(v, true)}}));
        }
        if (p == "/embedding" || p == "/embeddings" || p == "/v1/embeddings") { body(c); throw unsupported("This server does not support embeddings. Start it with `--embeddings`"); }
        if (p == "/v1/systemone") throw unsupported("This model is not a decision model");
        if (p == "/lora-adapters") { if (body(c).size()) throw std::runtime_error("invalid adapter id"); return reply(c, obj({{"success", true}}), kPlainJson); }
        if (p == "/control-vectors/load" || p == "/control-vectors/unload" || p == "/control-vectors/apply") throw unsupported("This server does not support control vectors");
        if (p.rfind("/slots/", 0) == 0) return slot_action(c);
    }
    throw ApiError(404, "not_found_error", "File Not Found");
}

void Api::handle(HttpRequest req, Call call) {
    // A browser says which site a request comes from. Pages of others may not use the server, and so not read the chats either
    const std::string origin(req.header("origin")), host(req.header("host"));
    const bool listed = !origin.empty() && (cfg_.origins == "*" || ("," + cfg_.origins + ",").find("," + origin + ",") != std::string::npos);
    Ctx c{req, std::move(call), {}};
    if (listed || cfg_.origins == "*") c.cors.emplace_back("Access-Control-Allow-Origin", origin);
    else if (!origin.empty() && origin != "http://" + host && origin != "https://" + host) {
        c.call->respond(json_response(obj({{"error", obj({{"message", "Pages of " + origin.substr(0, 200) + " may not use this server (--allow-origin)"}, {"type", "permission_error"}, {"code", 403}})}}), 403, {}));
        return;
    }
    if (req.method == "OPTIONS") { // browsers ask without credentials
        HttpResponse r; r.type = "text/html"; r.headers = c.cors;
        r.headers.insert(r.headers.end(), {{"Access-Control-Allow-Credentials", "true"}, {"Access-Control-Allow-Headers", "*"}, {"Access-Control-Allow-Methods", "GET, POST"}});
        c.call->respond(r);
        return;
    }
    const std::string & p = req.path;
    if (!keys_.empty() && p != "/" && p != "/health" && p != "/models" && p != "/v1/models") {
        const auto known = [&](std::string_view k) { return std::find(keys_.begin(), keys_.end(), k) != keys_.end(); };
        const auto auth = req.header("authorization");
        if (!(auth.substr(0, 7) == "Bearer " && known(auth.substr(7))) && !known(req.header("x-api-key"))) {
            c.call->respond(json_response(obj({{"error", obj({{"message", "Invalid API Key"}, {"type", "authentication_error"}, {"code", 401}})}}), 401, c.cors));
            return;
        }
    }
    const Gen::Api api = p.rfind("/v1/messages", 0) == 0 ? Gen::Messages : Gen::Raw;
    try { route(c); }
    catch (const ApiError & e) { fail(*c.call, e, api, c.cors); }
    catch (const std::exception & e) { fail(*c.call, invalid(e.what()), api, c.cors); } // the request's fault: a 5xx would be sent again
}

std::atomic<HttpServer *> g_http{nullptr};
void on_signal(int) { if (HttpServer * s = g_http.exchange(nullptr)) s->stop(); else _exit(130); } // the second one does not wait

int Api::run() {
    HttpLimits lim; lim.read_s = cfg_.timeout_s;
    http_ = HttpServer::make("r820d", [this](HttpRequest r, Call c) { handle(std::move(r), std::move(c)); }, lim);
    http_->listen(cfg_.host, cfg_.port);
    g_http = http_.get();
    struct sigaction sa{}, old_int{}, old_term{}; sa.sa_handler = on_signal;
    sigaction(SIGINT, &sa, &old_int); sigaction(SIGTERM, &sa, &old_term);
    printf("listening on http://%s:%d\n", cfg_.host.c_str(), http_->port()); fflush(stdout);
    if (cfg_.on_listen) cfg_.on_listen(http_->port());

    std::thread io([this] {
        unpin_thread(); // it would share the CPU of the engine's first thread, which the other 63 wait for
        http_->run([this] {
            std::deque<Job> left;
            { std::lock_guard g(mu_); stopping_ = true; left.swap(queue_); }
            cancel_ = true; cv_.notify_all();
            for (auto & j : left) if (!j.call->gone()) fail(*j.call, ApiError(503, "unavailable_error", "The server is shutting down"), j.api, j.cors);
        });
        std::unique_lock l(mu_);
        if (!cv_.wait_for(l, std::chrono::seconds(2), [this] { return worker_done_; })) { fprintf(stderr, "the generation did not stop in time\n"); _exit(1); }
    });
    worker();
    { std::lock_guard g(mu_); worker_done_ = true; }
    cv_.notify_all();
    io.join();
    g_http = nullptr;
    sigaction(SIGINT, &old_int, nullptr); sigaction(SIGTERM, &old_term, nullptr);
    return 0;
}

} // namespace

int run_server(const ServerConfig & cfg, Session & session, const Tokenizer & tok) {
    try { return Api(cfg, session, tok).run(); }
    catch (const std::exception & e) { fprintf(stderr, "server: %s\n", e.what()); return 1; }
}

} // namespace rx
