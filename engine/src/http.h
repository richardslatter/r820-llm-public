#pragma once
// HTTP/1.1 server transport: one epoll thread reads requests and calls the handler; responses are written by whichever
// thread produces them. It knows nothing about the API.
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rx {

using HttpHeaders = std::vector<std::pair<std::string, std::string>>;

struct HttpRequest {
    std::string method, path, query, body; // path: percent-decoded, without the query
    HttpHeaders headers;                   // names in lower case
    std::string_view header(std::string_view name) const;             // "" if absent
    bool param(std::string_view name, std::string * value = nullptr) const; // of the query string
};

struct HttpResponse {
    int status = 200;
    std::string type = "application/json; charset=utf-8", body;
    HttpHeaders headers;
};

// The response side of one request. Any thread may use it, one at a time.
class HttpCall {
public:
    virtual ~HttpCall() = default;
    virtual bool respond(const HttpResponse & r) = 0;  // everything at once; false: a stream has begun to go out, nothing was sent
    // or a stream: begin() keeps the headers back until the first write (so an early error can still have its own status),
    // write() sends one chunk with one system call and is false once the client is gone
    virtual void begin(const HttpResponse & head) = 0;
    virtual bool write(std::string_view data) = 0;
    virtual void end() = 0;
    // send `text` (and the headers, if still held back) whenever nothing was sent for `seconds`; for streams, before or after begin()
    virtual void heartbeat(const HttpResponse & head, std::string text, int seconds) = 0;
    virtual bool gone() const = 0;                     // the client has closed the connection (cheap)
};

struct HttpLimits {
    size_t header = 64 << 10, body = 256 << 20, backlog = 64 << 20;
    int connections = 1000, header_s = 60, idle_s = 30, read_s = 7200, stop_s = 5;
};

class HttpServer {
public:
    using Handler = std::function<void(HttpRequest, std::shared_ptr<HttpCall>)>; // on the I/O thread: must not wait
    static std::unique_ptr<HttpServer> make(std::string name, Handler h, HttpLimits limits = {});
    virtual ~HttpServer() = default;
    virtual void listen(const std::string & host, int port) = 0; // throws std::runtime_error; port 0: any
    virtual int port() const = 0;
    // until stop() and the open requests have ended, at most stop_s more; on_stop runs once, on this thread, when stop() is seen
    virtual void run(const std::function<void()> & on_stop) = 0;
    virtual void stop() = 0;                           // from any thread or a signal handler
};

} // namespace rx
