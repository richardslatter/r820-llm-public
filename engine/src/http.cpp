#include "http.h"
#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <netdb.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdexcept>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>
#include <unordered_map>

namespace rx {
namespace {

int64_t now_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

const char * reason(int s) {
    switch (s) {
        case 200: return "OK"; case 400: return "Bad Request"; case 401: return "Unauthorized"; case 403: return "Forbidden"; case 404: return "Not Found";
        case 413: return "Payload Too Large"; case 417: return "Expectation Failed"; case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error"; case 501: return "Not Implemented"; case 503: return "Service Unavailable"; case 505: return "HTTP Version Not Supported";
        default: return "Status";
    }
}

int hex(char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; }

std::string decode_url(std::string_view s, bool plus) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() && hex(s[i + 1]) >= 0 && hex(s[i + 2]) >= 0) { o += (char) (hex(s[i + 1]) << 4 | hex(s[i + 2])); i += 2; }
        else o += plus && s[i] == '+' ? ' ' : s[i];
    }
    return o;
}

std::string lower(std::string_view s) { std::string o(s); for (char & c : o) if (c >= 'A' && c <= 'Z') c = (char) (c + 32); return o; }
std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return s;
}
bool has_token(std::string_view list, std::string_view word) { // in a comma separated list, any case
    const std::string l = lower(list);
    for (size_t a = 0, b; a <= l.size(); a = b + 1) {
        b = std::min(l.find(',', a), l.size());
        if (trim(std::string_view(l).substr(a, b - a)) == word) return true;
    }
    return false;
}
bool is_token(std::string_view s) { // RFC 9110 field and method names
    for (const char c : s) if (!isalnum((unsigned char) c) && !strchr("!#$%&'*+-.^_`|~", c)) return false;
    return !s.empty();
}

struct BadRequest { int status; const char * text; };

struct Conn {
    // I/O thread only
    enum State { Head, Body, ChunkSize, ChunkData, ChunkEnd, Trailer, Busy, Drain } state = Head;
    std::string in; size_t pos = 0, scanned = 0; // unread input from pos; no end of headers before `scanned`
    size_t left = 0;                             // of the body or chunk
    bool readable = true, eof = false, half = false; // half: the client has closed its side
    int64_t deadline = 0; bool idle = true;  // idle: nothing of the next request has come
    HttpRequest req;
    // both threads
    std::mutex mu;
    int fd = -1;
    std::string out; size_t sent = 0;
    bool keep = true, http10 = false, head_only = false, closing = false, open = false, streaming = false, head_out = false;
    std::string head;                            // held-back headers of a stream
    std::string beat; int64_t beat_ms = 0, last = 0;
    std::atomic<bool> gone{false};

    void flush() { // with mu held
        while (fd >= 0 && sent < out.size()) {
            const ssize_t n = ::send(fd, out.data() + sent, out.size() - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (n > 0) { sent += (size_t) n; continue; }
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return; // the rest on EPOLLOUT
            gone = true; closing = true;
            break;
        }
        out.clear(); sent = 0;
        if (out.capacity() > 1 << 20) std::string().swap(out);
    }
};
using ConnPtr = std::shared_ptr<Conn>;

class Server;

class Call final : public HttpCall {
public:
    Call(Server & s, ConnPtr c) : s_(s), c_(std::move(c)) {}
    ~Call() override { if (!done_) finish(true); }
    bool respond(const HttpResponse & r) override;
    void begin(const HttpResponse & head) override;
    bool write(std::string_view data) override;
    void end() override;
    void heartbeat(const HttpResponse & head, std::string text, int seconds) override;
    bool gone() const override { return c_->gone.load(std::memory_order_relaxed); }
private:
    Server & s_; ConnPtr c_; bool done_ = false;
    void finish(bool drop);
    std::string header_text(const HttpResponse & r, bool stream) const;
    void hold(const HttpResponse & head);
};

class Server final : public HttpServer {
public:
    Server(std::string name, Handler h, HttpLimits l) : name(std::move(name)), handler_(std::move(h)), lim(l) {
        ep_ = epoll_create1(EPOLL_CLOEXEC); wake_ = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK); spare_ = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
        if (ep_ < 0 || wake_ < 0) throw std::runtime_error("epoll: " + std::string(strerror(errno)));
        add(wake_, EPOLLIN);
    }
    ~Server() override {
        for (auto & [fd, c] : conns_) { std::lock_guard g(c->mu); ::close(c->fd); c->fd = -1; }
        for (const int fd : {listen_, ep_, wake_, spare_}) if (fd >= 0) ::close(fd);
    }

    void listen(const std::string & host, int port) override {
        addrinfo hint{}, * list = nullptr;
        hint.ai_socktype = SOCK_STREAM; hint.ai_flags = AI_PASSIVE;
        if (const int e = getaddrinfo(host.empty() ? nullptr : host.c_str(), std::to_string(port).c_str(), &hint, &list)) throw std::runtime_error("cannot resolve " + host + ": " + gai_strerror(e));
        int err = 0;
        for (auto * a = list; a && listen_ < 0; a = a->ai_next) {
            const int fd = socket(a->ai_family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0), one = 1;
            if (fd < 0) { err = errno; continue; }
            setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
            if (bind(fd, a->ai_addr, a->ai_addrlen) == 0 && ::listen(fd, 512) == 0) listen_ = fd;
            else { err = errno; ::close(fd); }
        }
        freeaddrinfo(list);
        if (listen_ < 0) throw std::runtime_error("cannot listen on " + host + ":" + std::to_string(port) + ": " + strerror(err));
        sockaddr_storage sa; socklen_t n = sizeof sa;
        getsockname(listen_, (sockaddr *) &sa, &n);
        port_ = ntohs(sa.ss_family == AF_INET6 ? ((sockaddr_in6 *) &sa)->sin6_port : ((sockaddr_in *) &sa)->sin_port);
        add(listen_, EPOLLIN);
    }
    int port() const override { return port_; }
    void stop() override { stop_ = true; wake(); }

    void run(const std::function<void()> & on_stop) override {
        io_ = pthread_self(); has_io_ = true;
        int64_t end = 0;
        std::vector<ConnPtr> todo;
        for (epoll_event ev[64];;) {
            const int n = epoll_wait(ep_, ev, 64, wait_ms(end));
            for (int i = 0; i < n; ++i) {
                const int fd = ev[i].data.fd;
                if (fd == wake_) { uint64_t x; while (::read(wake_, &x, sizeof x) > 0) {} }
                else if (fd == listen_) accept_all();
                else if (const auto it = conns_.find(fd); it != conns_.end()) event(ConnPtr(it->second), ev[i].events);
            }
            for (;; todo.clear()) {
                { std::lock_guard g(ready_mu_); todo.swap(ready_); }
                if (todo.empty()) break;
                for (auto & c : todo) resume(c);
            }
            timers();
            if (stop_ && !end) {
                end = now_ms() + lim.stop_s * 1000;
                ::close(listen_); listen_ = -1;
                on_stop();
                for (auto & c : all()) if (c->state != Conn::Busy) close(c);
            }
            if (end && (conns_.empty() || now_ms() >= end)) return;
        }
    }

    // a response is complete: the I/O thread goes on with the connection
    void finished(ConnPtr c) {
        { std::lock_guard g(ready_mu_); ready_.push_back(std::move(c)); }
        wake_io();
    }
    void wake_io() { if (!has_io_ || !pthread_equal(pthread_self(), io_)) wake(); }

    const std::string name;

private:
    Handler handler_;
public:
    const HttpLimits lim;
private:
    int ep_ = -1, wake_ = -1, listen_ = -1, spare_ = -1, port_ = 0;
    std::atomic<bool> stop_{false}, has_io_{false};
    pthread_t io_{};
    std::unordered_map<int, ConnPtr> conns_;
    std::mutex ready_mu_; std::vector<ConnPtr> ready_;
    std::vector<char> buf_ = std::vector<char>(256 << 10);

    void add(int fd, uint32_t events) { epoll_event e{}; e.events = events; e.data.fd = fd; if (epoll_ctl(ep_, EPOLL_CTL_ADD, fd, &e)) throw std::runtime_error("epoll_ctl: " + std::string(strerror(errno))); }
    void wake() { const uint64_t one = 1; [[maybe_unused]] const ssize_t r = ::write(wake_, &one, sizeof one); }
    std::vector<ConnPtr> all() const { std::vector<ConnPtr> v; for (auto & [fd, c] : conns_) v.push_back(c); return v; }

    void accept_all() {
        for (;;) {
            const int fd = accept4(listen_, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
            if (fd < 0) {
                if (errno == EINTR || errno == ECONNABORTED) continue;
                if ((errno == EMFILE || errno == ENFILE) && spare_ >= 0) { // drop the client instead of spinning on it
                    ::close(spare_); const int d = accept4(listen_, nullptr, nullptr, SOCK_CLOEXEC); if (d >= 0) ::close(d);
                    spare_ = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
                    if (d >= 0) continue;
                }
                return;
            }
            if ((int) conns_.size() >= lim.connections) { ::close(fd); continue; }
            const auto opt = [&](int level, int name, int v) { setsockopt(fd, level, name, &v, sizeof v); };
            opt(IPPROTO_TCP, TCP_NODELAY, 1);
            // a client that vanished without a word is noticed within two minutes, also while it only waits
            opt(SOL_SOCKET, SO_KEEPALIVE, 1); opt(IPPROTO_TCP, TCP_KEEPIDLE, 60); opt(IPPROTO_TCP, TCP_KEEPINTVL, 15); opt(IPPROTO_TCP, TCP_KEEPCNT, 4); opt(IPPROTO_TCP, TCP_USER_TIMEOUT, 120000);
            auto c = std::make_shared<Conn>();
            c->fd = fd; c->deadline = now_ms() + lim.header_s * 1000;
            conns_[fd] = c;
            // edge triggered: no epoll_ctl per request, and no wake-ups while a stream is written
            try { add(fd, EPOLLIN | EPOLLOUT | EPOLLRDHUP | EPOLLET); }
            catch (const std::exception & e) { fprintf(stderr, "http: accept: %s\n", e.what()); close(c); }
        }
    }

    void close(const ConnPtr & c) {
        std::lock_guard g(c->mu);
        if (c->fd < 0) return;
        conns_.erase(c->fd); ::close(c->fd); c->fd = -1; c->gone = true;
    }

    void event(const ConnPtr & c, uint32_t e) {
        if (e & (EPOLLRDHUP | EPOLLHUP | EPOLLERR)) { c->half = true; if (c->state == Conn::Busy) c->gone = true; }
        if (e & EPOLLOUT) { std::lock_guard g(c->mu); if (!c->out.empty()) c->flush(); }
        if (e & (EPOLLIN | EPOLLRDHUP | EPOLLHUP | EPOLLERR)) c->readable = true;
        advance(c);
    }

    void resume(const ConnPtr & c) { // after a response
        if (c->fd < 0) return;
        c->state = Conn::Head; c->idle = true; c->scanned = 0; c->req = {};
        { std::lock_guard g(c->mu); if (!c->closing) c->gone = false; if (stop_) c->closing = true; }
        c->in.erase(0, c->pos); c->pos = 0;
        if (c->in.capacity() > 1 << 20) c->in.shrink_to_fit();
        c->deadline = now_ms() + lim.idle_s * 1000;
        advance(c);
    }

    void advance(const ConnPtr & c) {
        {
            std::lock_guard g(c->mu);
            if (c->closing && c->out.empty() && c->state != Conn::Busy && c->state != Conn::Drain) {
                // closing with unread input would reset the connection and could destroy the response on its way
                if (c->eof || c->gone) c->state = Conn::Drain, c->eof = true;
                else { ::shutdown(c->fd, SHUT_WR); c->state = Conn::Drain; c->deadline = now_ms() + (stop_ ? 200 : 2000); }
            }
            if (c->closing && c->state != Conn::Busy && c->state != Conn::Drain) return; // more to send first
        }
        try {
            while (c->state != Conn::Busy && !(c->state == Conn::Drain && c->eof)) {
                if (c->state != Conn::Drain && parse(c)) continue;
                if (c->state == Conn::Busy || !fill(c)) break;
            }
        } catch (const BadRequest & e) {
            c->state = Conn::Busy; c->in.clear(); c->pos = 0;
            { std::lock_guard g(c->mu); c->keep = false; c->http10 = c->head_only = false; c->open = true; }
            HttpResponse r; r.status = e.status;
            r.body = "{\"error\":{\"code\":" + std::to_string(e.status) + ",\"message\":\"" + e.text + "\",\"type\":\"invalid_request_error\"}}";
            Call(*this, c).respond(r);
            return;
        }
        if (c->eof && c->state != Conn::Busy) close(c);
    }

    bool fill(const ConnPtr & c) { // read what is there; false: nothing new
        if (!c->readable || c->eof) return false;
        const ssize_t n = ::recv(c->fd, buf_.data(), buf_.size(), 0);
        if (n > 0) {
            if (c->state == Conn::Body) { // straight to its place
                const size_t k = std::min((size_t) n, c->left);
                c->req.body.append(buf_.data(), k); c->left -= k; c->in.assign(buf_.data() + k, (size_t) n - k); c->pos = 0;
            } else if (c->state != Conn::Drain) c->in.append(buf_.data(), (size_t) n);
            if (c->state == Conn::Body) c->deadline = now_ms() + lim.read_s * 1000ll;
            else if (c->state == Conn::Head && c->idle) { c->idle = false; c->deadline = now_ms() + lim.header_s * 1000ll; } // for all of the header: single bytes do not buy more time
            return true;
        }
        if (n < 0 && errno == EINTR) return true;
        c->readable = false;
        if (n == 0 || (errno != EAGAIN && errno != EWOULDBLOCK)) c->eof = true;
        return false;
    }

    // one step on the buffered input; false: more input needed
    bool parse(const ConnPtr & c) {
        std::string & in = c->in; size_t & p = c->pos;
        const auto line = [&](size_t max, std::string_view & l) { // up to CRLF
            const size_t e = in.find("\r\n", p);
            if (e == std::string::npos) { if (in.size() - p > max) throw BadRequest{400, "Malformed chunk"}; return false; }
            l = std::string_view(in).substr(p, e - p); p = e + 2; return true;
        };
        std::string_view l;
        switch (c->state) {
            case Conn::Head: {
                while (in.size() - p >= 2 && in[p] == '\r' && in[p + 1] == '\n') p += 2;
                if (p < in.size() && in[p] != '\r' && !isupper((unsigned char) in[p])) throw BadRequest{400, "Malformed request"};
                const size_t e = in.find("\r\n\r\n", std::max(p, c->scanned));
                if ((e == std::string::npos ? in.size() : e) - p > lim.header) throw BadRequest{431, "Headers too large"};
                if (e == std::string::npos) { c->scanned = in.size() > 3 ? in.size() - 3 : 0; return false; }
                headers(c, std::string_view(in).substr(p, e - p));
                p = e + 4;
                if (c->state == Conn::Body) {
                    const size_t k = std::min(c->left, in.size() - p);
                    c->req.body.assign(in, p, k); c->left -= k; p += k;
                }
                if (c->state != Conn::Head && c->state != Conn::Body ? p == in.size() : c->left > 0)
                    if (const auto x = c->req.header("expect"); !x.empty()) {
                        if (lower(x) != "100-continue") throw BadRequest{417, "Unknown expectation"};
                        std::lock_guard g(c->mu); c->out += "HTTP/1.1 100 Continue\r\n\r\n"; c->flush();
                    }
                if (c->state == Conn::Head) { dispatch(c); return false; }
                return true;
            }
            case Conn::Body:
                if (c->left) return false;
                dispatch(c); return false;
            case Conn::ChunkSize: {
                if (!line(4096, l)) return false;
                size_t n = 0, k = 0;
                for (; k < l.size() && hex(l[k]) >= 0; ++k) if ((n = n << 4 | (size_t) hex(l[k])) > lim.body) throw BadRequest{413, "Body too large"};
                if (k == 0 || (k < l.size() && l[k] != ';' && l[k] != ' ' && l[k] != '\t')) throw BadRequest{400, "Malformed chunk"};
                if (c->req.body.size() + n > lim.body) throw BadRequest{413, "Body too large"};
                c->left = n; c->state = n ? Conn::ChunkData : Conn::Trailer; c->scanned = 0;
                return true;
            }
            case Conn::ChunkData: {
                const size_t k = std::min(c->left, in.size() - p);
                c->req.body.append(in, p, k); p += k; c->left -= k;
                if (p == in.size()) { in.clear(); p = 0; }
                if (c->left) return false;
                c->state = Conn::ChunkEnd;
                return true;
            }
            case Conn::ChunkEnd:
                if (in.size() - p < 2) return false;
                if (in[p] != '\r' || in[p + 1] != '\n') throw BadRequest{400, "Malformed chunk"};
                p += 2; c->state = Conn::ChunkSize;
                return true;
            case Conn::Trailer:
                if (!line(lim.header, l)) return false;
                if ((c->scanned += l.size()) > lim.header) throw BadRequest{431, "Trailers too large"};
                if (l.empty()) { dispatch(c); return false; }
                return true;
            default: return false;
        }
    }

    void headers(const ConnPtr & c, std::string_view h) {
        const BadRequest bad{400, "Malformed request"};
        HttpRequest & r = c->req;
        const size_t e = std::min(h.find("\r\n"), h.size());
        const std::string_view first = h.substr(0, e);
        const size_t a = first.find(' '), b = first.rfind(' ');
        if (a == std::string_view::npos || a == b) throw bad;
        std::string_view target = first.substr(a + 1, b - a - 1); const std::string_view version = first.substr(b + 1);
        r.method = first.substr(0, a);
        if (!is_token(r.method) || target.empty()) throw bad;
        for (const char x : target) if ((unsigned char) x <= ' ' || x == 127) throw bad;
        if (version.size() != 8 || version.substr(0, 5) != "HTTP/") throw bad;
        if (version != "HTTP/1.1" && version != "HTTP/1.0") throw BadRequest{505, "Unknown HTTP version"};
        for (size_t i = e + 2; i < h.size();) {
            const size_t n = std::min(h.find("\r\n", i), h.size());
            const std::string_view l = h.substr(i, n - i);
            const size_t colon = l.find(':');
            if (colon == std::string_view::npos || !is_token(l.substr(0, colon)) || r.headers.size() >= 200) throw bad;
            for (const char x : l) if ((unsigned char) x < ' ' && x != '\t') throw bad;
            r.headers.emplace_back(lower(l.substr(0, colon)), trim(l.substr(colon + 1)));
            i = n + 2;
        }
        if (const size_t s = target.find("://"); target[0] != '/' && s != std::string_view::npos) { const size_t slash = target.find('/', s + 3); target = slash == std::string_view::npos ? "/" : target.substr(slash); }
        target = target.substr(0, target.find('#'));
        const size_t q = target.find('?');
        r.path = decode_url(target.substr(0, q), false);
        if (q != std::string_view::npos) r.query = target.substr(q + 1);

        const auto conn = r.header("connection");
        {
            std::lock_guard g(c->mu);
            c->http10 = version == "HTTP/1.0"; c->head_only = r.method == "HEAD";
            c->keep = !has_token(conn, "close") && (!c->http10 || has_token(conn, "keep-alive"));
        }
        bool sized = false; c->left = 0;
        for (auto & [k, v] : r.headers) if (k == "content-length") {
            size_t n = 0;
            if (v.empty()) throw bad;
            for (const char x : v) { if (x < '0' || x > '9') throw bad; if ((n = n * 10 + (size_t) (x - '0')) > lim.body) throw BadRequest{413, "Body too large"}; }
            if (sized && n != c->left) throw bad;
            sized = true; c->left = n;
        }
        if (const auto te = r.header("transfer-encoding"); !te.empty()) {
            if (sized || c->http10) throw bad; // two lengths: a proxy in between may believe the other one
            if (lower(te) != "chunked") throw BadRequest{501, "Unknown transfer encoding"};
            c->state = Conn::ChunkSize;
        } else if (c->left) { c->state = Conn::Body; r.body.reserve(std::min(c->left, (size_t) 16 << 20)); }
    }

    void dispatch(const ConnPtr & c) {
        c->state = Conn::Busy; c->deadline = 0;
        {
            std::lock_guard g(c->mu);
            c->open = true; c->streaming = c->head_out = false; c->head.clear(); c->beat.clear(); c->last = now_ms();
        }
        if (c->half || c->eof) c->gone = true; // still answered, but nothing long is started for it
        auto call = std::make_shared<Call>(*this, c);
        try { handler_(std::move(c->req), call); }
        catch (const std::exception & e) { fprintf(stderr, "http: handler: %s\n", e.what()); } // ~Call closes the connection
    }

    int wait_ms(int64_t end) const {
        int64_t t = end ? end : INT64_MAX;
        for (auto & [fd, c] : conns_) {
            if (c->deadline) t = std::min(t, c->deadline);
            if (c->state == Conn::Busy) { std::lock_guard g(c->mu); if (c->open && !c->beat.empty()) t = std::min(t, c->last + c->beat_ms); }
        }
        return t == INT64_MAX ? -1 : (int) std::clamp<int64_t>(t - now_ms() + 1, 0, INT_MAX);
    }

    void timers() {
        const int64_t now = now_ms();
        std::vector<ConnPtr> late;
        for (auto & [fd, c] : conns_) {
            std::lock_guard g(c->mu);
            if (c->deadline && now >= c->deadline) {
                if (c->out.empty()) late.push_back(c);
                else c->deadline = now + lim.idle_s * 1000; // still reading; TCP_USER_TIMEOUT ends a dead one
            }
            if (c->state != Conn::Busy) continue;
            if (c->gone || c->fd < 0 || !c->open || c->beat.empty() || now < c->last + c->beat_ms) continue;
            c->last = now;
            if (c->out.empty()) chunk(*c, c->beat);
        }
        for (auto & c : late) close(c);
    }

public:
    void chunk(Conn & c, std::string_view data) const { // with mu held
        if (!c.head_out) { c.out += c.head; c.head_out = true; }
        if (!c.head_only) {
            if (c.http10) c.out += data;
            else { char n[24]; snprintf(n, sizeof n, "%zx\r\n", data.size()); c.out += n; c.out += data; c.out += "\r\n"; }
        }
        c.last = now_ms();
        c.flush();
        if (c.out.size() - c.sent > lim.backlog) { c.out.clear(); c.out.shrink_to_fit(); c.sent = 0; c.closing = true; c.gone = true; } // reads far too slowly
    }
};

std::string Call::header_text(const HttpResponse & r, bool stream) const {
    std::string h = "HTTP/1.1 " + std::to_string(r.status) + " " + reason(r.status) + "\r\n";
    h += c_->keep ? "Keep-Alive: timeout=5, max=100\r\n" : "Connection: close\r\n";
    h += "Content-Type: " + r.type + "\r\nServer: " + s_.name + "\r\n";
    if (!stream) h += "Content-Length: " + std::to_string(r.body.size()) + "\r\n";
    else if (!c_->http10) h += "Transfer-Encoding: chunked\r\n";
    for (auto & [k, v] : r.headers) h += k + ": " + v + "\r\n";
    return h + "\r\n";
}

bool Call::respond(const HttpResponse & r) {
    if (done_) return true;
    {
        std::lock_guard g(c_->mu);
        if (c_->head_out) return false;
        c_->open = false;
        c_->out += header_text(r, false);
        if (!c_->head_only) c_->out += r.body;
        c_->flush();
    }
    finish(false);
    return true;
}

void Call::hold(const HttpResponse & head) { // with mu held
    if (c_->streaming) return;
    c_->streaming = true;
    if (c_->http10) c_->keep = false; // the end of the stream is the end of the connection
    c_->head = header_text(head, true);
}

void Call::begin(const HttpResponse & head) { std::lock_guard g(c_->mu); hold(head); }

void Call::heartbeat(const HttpResponse & head, std::string text, int seconds) {
    {
        std::lock_guard g(c_->mu);
        hold(head);
        c_->beat = std::move(text); c_->beat_ms = seconds * 1000ll;
    }
    s_.wake_io();
}

bool Call::write(std::string_view data) {
    std::lock_guard g(c_->mu);
    if (c_->fd < 0 || c_->gone) return false;
    if (!data.empty()) s_.chunk(*c_, data);
    return !c_->gone;
}

void Call::end() {
    if (done_) return;
    {
        std::lock_guard g(c_->mu);
        c_->open = false;
        if (!c_->head_out) c_->out += c_->head;
        c_->head_out = true;
        if (!c_->http10 && !c_->head_only) c_->out += "0\r\n\r\n";
        c_->flush();
    }
    finish(false);
}

void Call::finish(bool drop) {
    done_ = true;
    {
        std::lock_guard g(c_->mu);
        c_->open = false; c_->beat.clear();
        if (drop || !c_->keep) c_->closing = true;
    }
    s_.finished(c_);
}

} // namespace

std::string_view HttpRequest::header(std::string_view name) const {
    for (auto & [k, v] : headers) if (k == name) return v;
    return {};
}

bool HttpRequest::param(std::string_view name, std::string * value) const {
    for (std::string_view q = query; !q.empty();) {
        const size_t e = std::min(q.find('&'), q.size());
        const std::string_view kv = q.substr(0, e);
        const size_t eq = std::min(kv.find('='), kv.size());
        if (decode_url(kv.substr(0, eq), true) == name) { if (value) *value = eq < kv.size() ? decode_url(kv.substr(eq + 1), true) : ""; return true; }
        q.remove_prefix(std::min(e + 1, q.size()));
    }
    return false;
}

std::unique_ptr<HttpServer> HttpServer::make(std::string name, Handler h, HttpLimits limits) {
    return std::make_unique<Server>(std::move(name), std::move(h), limits);
}

} // namespace rx
