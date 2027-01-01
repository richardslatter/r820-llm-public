#pragma once
// The HTTP API on top of one Session: chat completions, completions, responses, messages, the native endpoints of the old
// server, a web page.
#include "session.h"
#include "tokenizer.h"
#include <functional>
#include <string>

namespace rx {

struct ServerConfig {
    int  chats = N_CHATS;                // that run side by side, 1 .. N_CHATS
    std::string host = "127.0.0.1";
    int         port = 8080;             // 0: any free one
    std::string alias = "deepseek-v4.1-flash-1214";
    std::string api_key;                 // empty: open; several separated by commas
    std::string origins;                 // sites whose pages may use the server, separated by commas; *: all
    std::string model_path;
    int         n_ctx = 0;               // 0: the session's
    Sampling    sampling;                // what a request that names nothing gets
    std::string chat_template;           // text shown by /props
    bool        vision = false;          // pictures can be read
    std::string slot_save_path;          // directory for /slots/0?action=save|restore; empty: off
    std::string build = "dev";
    int64_t     n_params = 0, model_size = 0; // shown by /v1/models
    int         n_embd = 5120;
    int         timeout_s = 7200;        // a client that sends its request slower than this is dropped
    int         keepalive_s = 15;        // a comment line on silent streams; 0: none
    std::function<void(int port)> on_listen;
};

// Serves until SIGINT / SIGTERM; calls the session from the calling thread only. Returns the exit code.
int run_server(const ServerConfig & cfg, Session & session, const Tokenizer & tok);

} // namespace rx
