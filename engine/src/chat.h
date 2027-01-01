#pragma once
// DeepSeek V4.1's chat format: messages -> prompt text, generated text -> reasoning, content and tool calls.
#include "constraint.h"
#include "json.h"
#include "tokenizer.h"
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace rx {

struct ChatRequest {
    Json messages;                       // OpenAI shape
    Json tools;                          // array or null
    Json tool_choice;                    // "auto" | "none" | "required" | {"type":"function",...} | null
    Json response_format;                // null or {"type": "text" | "json_object" | "json_schema", ...}
    Json kwargs;                         // chat_template_kwargs: enable_thinking, thinking, thinking_mode, reasoning_effort, drop_thinking ...
    bool parallel_tool_calls = true;
    bool add_generation_prompt = true;
};

inline constexpr std::string_view IMAGE_MARK = "<｜deepseek_image｜>";

struct ChatPrompt {
    std::string text;                    // the parts in `special` are control tokens, all else is plain text whatever it spells
    std::vector<std::pair<size_t, size_t>> special; // position, length
    bool thinking_open = false;          // the generation starts inside <think>
    struct Image { size_t at; std::string url; };
    std::vector<Image> images;           // in the text's order; at each `at` stands IMAGE_MARK
    size_t fixed = 0;                    // the text before it is likely to start other chats too (0: unknown)
};

ChatPrompt render_chat(const ChatRequest & r); // JsonError / std::runtime_error with the template's own messages on bad input

struct ToolCall { std::string id, name, arguments; }; // arguments: JSON text

struct ChatDelta {
    std::string reasoning, content;
    struct Call { int index; std::string id, name; std::string arguments; }; // id and name set on the first delta of a call
    std::vector<Call> calls;
    bool empty() const { return reasoning.empty() && content.empty() && calls.empty(); }
};

// Splits a generation as it arrives. Bytes may be cut anywhere, also inside a UTF-8 character or a marker.
class ChatParser {
public:
    // tools: the request's (argument types are taken from their schemas). parse_tools false: markers are plain text
    static std::unique_ptr<ChatParser> make(bool thinking_open, const Json & tools, bool parse_tools);
    virtual ~ChatParser() = default;
    virtual ChatDelta push(std::string_view bytes) = 0;
    virtual ChatDelta finish() = 0;      // flushes what was held back
    virtual const std::string & reasoning() const = 0;
    virtual const std::string & content() const = 0;
    virtual const std::vector<ToolCall> & calls() const = 0;
};

// The grammar of a request: tool calls (lazy: from the DSML marker on; "required" or a named function: at once after the
// reasoning) or a response format. nullptr when nothing constrains the output.
std::unique_ptr<Constraint> chat_constraint(const Tokenizer & tok, const ChatRequest & r, bool thinking_open);

// GBNF text as in llama.cpp's `grammar` field, and a JSON schema as in `json_schema`
std::unique_ptr<Constraint> gbnf_constraint(const Tokenizer & tok, const std::string & gbnf);
std::unique_ptr<Constraint> schema_constraint(const Tokenizer & tok, const Json & schema);

} // namespace rx
