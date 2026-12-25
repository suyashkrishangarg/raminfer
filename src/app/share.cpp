// Remote access: the API-key gateway and the Cloudflare tunnel (see share.hpp and docs/REMOTE.md).

#include "app/share.hpp"

#include "app/model_store.hpp"
#include "app/server.hpp"
#include "core/json_min.hpp"
#include "core/sha256.hpp"
#include "platform/os.hpp"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <bcrypt.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
using SOCKET = int;
#define INVALID_SOCKET (-1)
#define SD_BOTH SHUT_RDWR
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>

namespace winfer {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

bool api_key_equal(const std::string& presented, const std::string& key) {
    if (key.empty()) return false;
    volatile unsigned char diff = presented.size() == key.size() ? 0 : 1;
    for (size_t i = 0; i < key.size(); ++i) {
        const char c = i < presented.size() ? presented[i] : '\0';
        diff = static_cast<unsigned char>(diff | (static_cast<unsigned char>(c) ^ static_cast<unsigned char>(key[i])));
    }
    return diff == 0;
}

std::string bearer_key(const std::string& a) {
    if (a.size() < 8) return {};
    std::string scheme = a.substr(0, 7);
    for (char& c : scheme) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (scheme != "bearer ") return {};
    const size_t b = a.find_first_not_of(' ', 7);
    return b == std::string::npos ? std::string() : a.substr(b, a.find_last_not_of(" \t") - b + 1);
}

namespace {

constexpr int    kMaxConnections = 32;
constexpr size_t kMaxHead = 64u << 10;
constexpr size_t kMaxBody = 32u << 20;
constexpr int    kHeadSeconds = 15;       // to send the request line and headers
constexpr int    kBodySeconds = 120;      // to send the body
constexpr int    kKeepAliveSeconds = 15;  // silence before a keep-alive comment (Cloudflare gives up after 125 s)

void close_socket(SOCKET s) {
#ifdef _WIN32
    ::closesocket(s);
#else
    ::close(s);
#endif
}

struct SocketGuard {
    SOCKET s;
    ~SocketGuard() { if (s != INVALID_SOCKET) { shutdown(s, SD_BOTH); close_socket(s); } }
};

bool send_all(SOCKET s, std::string_view d) {
#ifdef MSG_NOSIGNAL
    const int flags = MSG_NOSIGNAL;
#else
    const int flags = 0;
#endif
    while (!d.empty()) {
        const auto n = ::send(s, d.data(), static_cast<int>((std::min)(d.size(), size_t(1) << 20)), flags);
        if (n <= 0) return false;
        d.remove_prefix(static_cast<size_t>(n));
    }
    return true;
}

// Waits until one of the sockets has data (or is closed). Bit 0: a, bit 1: b; 0 = timeout, -1 = error.
int wait_readable(SOCKET a, SOCKET b, int ms) {
#ifdef _WIN32
    WSAPOLLFD p[2] = {{a, POLLRDNORM, 0}, {b, POLLRDNORM, 0}};
    const int n = WSAPoll(p, b == INVALID_SOCKET ? 1 : 2, ms);
#else
    pollfd p[2] = {{a, POLLIN, 0}, {b, POLLIN, 0}};
    const int n = ::poll(p, b == INVALID_SOCKET ? 1 : 2, ms);
    if (n < 0 && errno == EINTR) return 0;
#endif
    if (n < 0) return -1;
    return n == 0 ? 0 : (p[0].revents ? 1 : 0) | (b != INVALID_SOCKET && p[1].revents ? 2 : 0);
}

// Appends what arrives to `buf`. False when the peer closed or `until` passed.
bool recv_some(SOCKET s, std::string& buf, Clock::time_point until) {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(until - Clock::now()).count();
    if (left <= 0 || wait_readable(s, INVALID_SOCKET, static_cast<int>(left)) <= 0) return false;
    char tmp[16384];
    const auto n = ::recv(s, tmp, sizeof(tmp), 0);
    if (n <= 0) return false;
    buf.append(tmp, static_cast<size_t>(n));
    return true;
}

void send_json(SOCKET s, int code, const char* status, const std::string& body, const char* extra = "") {
    send_all(s, "HTTP/1.1 " + std::to_string(code) + " " + status + "\r\nContent-Type: application/json\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-store\r\n" + extra +
                    "Connection: close\r\n\r\n" + body);
}

void send_error(SOCKET s, int code, const char* status, const std::string& msg, const char* type = "invalid_request_error",
                const char* extra = "") {
    send_json(s, code, status, "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"" + type + "\"}}", extra);
}

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

struct Request {
    std::string method, path, content_type, authorization, x_api_key;
    size_t content_length = 0;
    bool has_length = false, chunked = false, expect_continue = false;
};

bool parse_head(const std::string& head, Request& r) {
    size_t e = head.find("\r\n");
    const std::string line = head.substr(0, e);
    const size_t a = line.find(' '), b = line.find(' ', a == std::string::npos ? a : a + 1);
    if (a == std::string::npos || b == std::string::npos || line.compare(b + 1, 7, "HTTP/1.") != 0) return false;
    r.method = line.substr(0, a);
    r.path = line.substr(a + 1, b - a - 1);
    r.path.resize((std::min)(r.path.size(), r.path.find('?'))); // no allowed endpoint takes a query
    while (e != std::string::npos) {
        const size_t from = e + 2;
        e = head.find("\r\n", from);
        const std::string l = head.substr(from, e == std::string::npos ? e : e - from);
        const size_t c = l.find(':');
        if (l.empty() || c == std::string::npos) continue;
        const std::string k = lower(l.substr(0, c)), v = trim(l.substr(c + 1));
        if (k == "content-length") {
            if (r.has_length || v.empty() || v.size() > 12 || v.find_first_not_of("0123456789") != std::string::npos) return false;
            r.has_length = true;
            r.content_length = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
        } else if (k == "transfer-encoding") {
            if (r.chunked || lower(v) != "chunked") return false;
            r.chunked = true;
        } else if (k == "expect") r.expect_continue = lower(v) == "100-continue";
        else if (k == "content-type") r.content_type = v;
        else if (k == "authorization") r.authorization = v;
        else if (k == "x-api-key") r.x_api_key = v;
    }
    return !(r.has_length && r.chunked); // two lengths: the start of a request-smuggling attempt
}

// Reads the body (`buf` holds what came after the headers). Returns 0, or the HTTP error code.
int read_body(SOCKET s, const Request& r, std::string& buf, std::string& body) {
    const auto until = Clock::now() + std::chrono::seconds(kBodySeconds);
    if (!r.chunked) {
        if (r.content_length > kMaxBody) return 413;
        while (buf.size() < r.content_length)
            if (!recv_some(s, buf, until)) return 408;
        body = buf.substr(0, r.content_length);
        return 0;
    }
    size_t pos = 0;
    auto line_end = [&]() -> size_t {
        for (;;) {
            const size_t e = buf.find("\r\n", pos);
            if (e != std::string::npos) return e;
            if (buf.size() - pos > 1024 || !recv_some(s, buf, until)) return std::string::npos;
        }
    };
    for (;;) {
        size_t e = line_end();
        if (e == std::string::npos) return 400;
        const std::string hex = trim(buf.substr(pos, (std::min)(e, buf.find(';', pos)) - pos));
        if (hex.empty() || hex.size() > 8 || hex.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos) return 400;
        const size_t n = static_cast<size_t>(std::strtoull(hex.c_str(), nullptr, 16));
        pos = e + 2;
        if (n == 0) return 0; // trailers are not used
        if (body.size() + n > kMaxBody) return 413;
        while (buf.size() < pos + n + 2)
            if (!recv_some(s, buf, until)) return 408;
        if (buf.compare(pos + n, 2, "\r\n") != 0) return 400;
        body.append(buf, pos, n);
        buf.erase(0, pos + n + 2);
        pos = 0;
    }
}

// What a remote caller may use. Everything else (the web page, /raminfer/*, /slots, /props, stopping someone's
// reply, ...) stays on this computer.
bool allowed(const std::string& method, const std::string& path) {
    static const char* const get[] = {"/v1/models", "/models", "/api/tags", "/api/ps", "/api/version"};
    static const char* const post[] = {
        "/v1/chat/completions", "/chat/completions", "/v1/completions", "/v1/messages", "/v1/messages/count_tokens",
        "/v1/responses", "/v1/embeddings", "/v1/audio/transcriptions", "/api/chat", "/api/generate", "/api/embed",
        "/api/embeddings", "/api/show", "/tokenize", "/detokenize"};
    if (method == "GET") return std::find(std::begin(get), std::end(get), path) != std::end(get);
    if (method == "POST") return std::find(std::begin(post), std::end(post), path) != std::end(post);
    return false;
}

struct Gateway {
    ShareOptions opt;
    uint16_t server_port = 0;
    std::string server_key;
    std::atomic<int> connections{0};
    std::mutex log_mu;
    Clock::time_point last_denied{};
    uint64_t denied = 0;

    void note_denied() { // one line per 10 s at most: the address is public and gets scanned
        std::lock_guard<std::mutex> lk(log_mu);
        ++denied;
        if (last_denied != Clock::time_point{} && Clock::now() - last_denied < std::chrono::seconds(10)) return;
        last_denied = Clock::now();
        std::fprintf(stderr, "[share] refused %llu request(s) without the right API key\n", static_cast<unsigned long long>(denied));
        denied = 0;
    }

    SOCKET connect_server() const {
        SOCKET u = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (u == INVALID_SOCKET) return u;
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(server_port);
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (connect(u, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) { close_socket(u); return INVALID_SOCKET; }
        return u;
    }

    // Copies the server's reply to the caller. A streamed reply that is silent (a long prompt, or a queue) gets SSE
    // comments, which clients ignore, so that no proxy on the way gives up. When the caller goes away, so do we, and the
    // server stops generating.
    void relay(SOCKET c, SOCKET u, bool wants_sse) const {
        static const std::string kAlive = ": keep-alive\n\n";
        std::string head;             // the server's headers until complete
        std::string held;             // the whole reply, when streaming is held back
        std::string tail;             // last two bytes sent: a comment may only follow a finished event
        bool have_head = false, started = false, sse = false, wrap_error = false;
        const bool hold = opt.buffer_stream;
        auto forward = [&](std::string_view d) {
            if (d.empty()) return true;
            if (wrap_error || (sse && hold)) { held.append(d); return true; }
            tail.append(d.substr(d.size() > 2 ? d.size() - 2 : 0));
            if (tail.size() > 2) tail.erase(0, tail.size() - 2);
            return send_all(c, d);
        };
        for (;;) {
            const int w = wait_readable(u, c, kKeepAliveSeconds * 1000);
            if (w < 0) return;
            if (w & 2) {
                char x[512];
                if (::recv(c, x, sizeof(x), 0) <= 0) return; // the caller is gone
            }
            if (w == 0) {
                if (hold || wrap_error) continue;
                if (!have_head && wants_sse && !started) {
                    started = sse = true;
                    if (!send_all(c, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                                     "X-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n")) return;
                    tail = "\n\n";
                }
                if (sse && tail == "\n\n" && !send_all(c, kAlive)) return;
                continue;
            }
            if (!(w & 1)) continue;
            char tmp[16384];
            const auto n = ::recv(u, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            std::string_view d(tmp, static_cast<size_t>(n));
            if (have_head) { if (!forward(d)) return; continue; }
            head.append(d);
            const size_t he = head.find("\r\n\r\n");
            if (he == std::string::npos) { if (head.size() > kMaxHead) return; continue; }
            have_head = true;
            const std::string rest = head.substr(he + 4);
            head.resize(he + 4);
            const bool ok = head.compare(0, 12, "HTTP/1.1 200") == 0;
            if (started) wrap_error = !ok; // our 200 is already out: the error becomes an event
            else {
                sse = ok && lower(head).find("content-type: text/event-stream") != std::string::npos;
                if (!(sse && hold) && !send_all(c, head)) return;
            }
            if (!forward(rest)) return;
        }
        if (wrap_error) {
            std::replace(held.begin(), held.end(), '\n', ' ');
            send_all(c, "data: " + held + "\n\n");
        } else if (sse && hold) {
            send_all(c, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nContent-Length: " +
                            std::to_string(held.size()) + "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n" + held);
        } else if (!have_head && !started) {
            send_error(c, 502, "Bad Gateway", "the model server closed the connection", "server_error");
        }
    }

    void handle(SOCKET c) {
        std::string buf, body;
        size_t he;
        const auto until = Clock::now() + std::chrono::seconds(kHeadSeconds);
        while ((he = buf.find("\r\n\r\n")) == std::string::npos) {
            if (buf.size() > kMaxHead) { send_error(c, 431, "Request Header Fields Too Large", "the headers are too long"); return; }
            if (!recv_some(c, buf, until)) return;
        }
        Request r;
        if (!parse_head(buf.substr(0, he), r)) { send_error(c, 400, "Bad Request", "malformed request"); return; }
        buf.erase(0, he + 4);
        if (r.method == "OPTIONS") { // a browser asks before it sends the key
            send_all(c, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: "
                        "Authorization, Content-Type, X-Api-Key, *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                        "Access-Control-Max-Age: 600\r\nConnection: close\r\n\r\n");
            return;
        }
        if (r.method == "GET" && (r.path == "/health" || r.path == "/v1/health")) {
            send_json(c, 200, "OK", "{\"status\":\"ok\"}");
            return;
        }
        const bool k1 = api_key_equal(bearer_key(r.authorization), opt.key), k2 = api_key_equal(r.x_api_key, opt.key);
        if (!k1 && !k2) { // the body is not even read
            note_denied();
            send_error(c, 401, "Unauthorized", "missing or wrong API key (send it as 'Authorization: Bearer <key>')",
                       "authentication_error", "WWW-Authenticate: Bearer\r\n");
            return;
        }
        if (!allowed(r.method, r.path)) {
            send_error(c, 403, "Forbidden", "this endpoint is not available remotely", "permission_error");
            return;
        }
        if (r.expect_continue && buf.empty()) send_all(c, "HTTP/1.1 100 Continue\r\n\r\n");
        if (const int bad = read_body(c, r, buf, body)) {
            send_error(c, bad, bad == 413 ? "Content Too Large" : bad == 408 ? "Request Timeout" : "Bad Request",
                       bad == 413 ? "the request is larger than 32 MB" : "the request body did not arrive in full");
            return;
        }
        // The stream may start before the server answers only where the reply is an SSE stream.
        bool wants_sse = false;
        if (r.path.rfind("/v1/", 0) == 0 || r.path == "/chat/completions") {
            if (r.path.find("completions") != std::string::npos || r.path == "/v1/messages" || r.path == "/v1/responses")
                if (auto j = parse_json(body)) {
                    const JsonValue* v = j->get("stream");
                    const auto b = v ? v->as_bool() : std::nullopt;
                    wants_sse = b && *b;
                }
        }
        std::fprintf(stderr, "[share] %s %s\n", r.method.c_str(), r.path.c_str());
        SocketGuard u{connect_server()};
        if (u.s == INVALID_SOCKET) { send_error(c, 502, "Bad Gateway", "the model server is not running", "server_error"); return; }
        // A new request with only what the server needs: no header of the caller's is passed on but the content type.
        std::string h = r.method + " " + r.path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n" + kRemoteHeader + ": 1\r\nContent-Length: " +
                        std::to_string(body.size()) + "\r\n";
        if (!r.content_type.empty()) h += "Content-Type: " + r.content_type + "\r\n";
        if (!server_key.empty()) h += "Authorization: Bearer " + server_key + "\r\n";
        if (!send_all(u.s, h + "Connection: close\r\n\r\n") || !send_all(u.s, body)) {
            send_error(c, 502, "Bad Gateway", "the model server closed the connection", "server_error");
            return;
        }
        relay(c, u.s, wants_sse);
    }

    void serve(SOCKET ls) {
        for (;;) {
            SOCKET c = accept(ls, nullptr, nullptr);
            if (c == INVALID_SOCKET) { std::this_thread::sleep_for(std::chrono::milliseconds(50)); continue; }
#ifdef _WIN32
            const DWORD t = 60000;
            setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&t), sizeof(t));
#else
            const timeval t{60, 0};
            setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof(t));
#endif
            if (++connections > kMaxConnections) {
                --connections;
                SocketGuard g{c};
                send_error(c, 503, "Service Unavailable", "too many connections; try again in a moment", "server_error",
                           "Retry-After: 5\r\n");
                continue;
            }
            std::thread([this, c] {
                { SocketGuard g{c}; handle(c); }
                --connections;
            }).detach();
        }
    }
};

// ---------------------------------------------------------------- the API key

fs::path key_file() { const fs::path d = raminfer_config_dir(); return d.empty() ? d : d / "share_key"; }

std::string random_bytes(size_t n) {
    std::string b(n, '\0');
#ifdef _WIN32
    if (BCryptGenRandom(nullptr, reinterpret_cast<PUCHAR>(b.data()), static_cast<ULONG>(n), BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) return {};
#else
    std::ifstream f("/dev/urandom", std::ios::binary);
    if (!f.read(b.data(), static_cast<std::streamsize>(n))) return {};
#endif
    return b;
}

std::string make_key() { // 256 random bits
    const std::string b = random_bytes(32);
    if (b.size() != 32) return {};
    std::string k = "rk-";
    char h[3];
    for (unsigned char c : b) { std::snprintf(h, sizeof(h), "%02x", c); k += h; }
    return k;
}

std::string load_key() {
    std::ifstream f(key_file(), std::ios::binary);
    std::string k;
    if (f) std::getline(f, k);
    return trim(k);
}

std::string new_key() { // "" on failure
    const std::string k = make_key();
    if (k.empty() || key_file().empty() || !write_user_only_file(key_file(), k + "\n")) return {};
    return k;
}

// ---------------------------------------------------------------- cloudflared

constexpr const char* kCfVersion = "2026.12.2";
#ifdef _WIN32
constexpr const char* kCfAsset = "cloudflared-windows-amd64.exe";
constexpr const char* kCfSha256 = "6957105acaf646bd45a85f651057bde93738a7124dc41d6324f8abfe530a7264";
#else
constexpr const char* kCfAsset = "cloudflared-linux-amd64";
constexpr const char* kCfSha256 = "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2";
#endif

std::string path_u8(const fs::path& p) { const auto u = p.u8string(); return std::string(u.begin(), u.end()); }
fs::path u8_path(const std::string& s) { return fs::path(std::u8string(s.begin(), s.end())); }

struct Child {
#ifdef _WIN32
    HANDLE process = nullptr, out = nullptr;
#else
    pid_t pid = -1;
    int out = -1;
#endif
};

#ifdef _WIN32
std::wstring quote_arg(const std::wstring& a) { // the rules of CommandLineToArgvW
    std::wstring q = L"\"";
    size_t bs = 0;
    for (wchar_t c : a) {
        if (c == L'\\') { ++bs; continue; }
        q.append(c == L'"' ? bs * 2 + 1 : bs, L'\\');
        bs = 0;
        q += c;
    }
    q.append(bs * 2, L'\\');
    return q + L"\"";
}
#endif

// Starts a program without a shell. It ends when we do (also if we are killed). capture: its output goes to c.out.
bool spawn(const std::vector<std::string>& args, bool capture, Child& c) {
#ifdef _WIN32
    static const HANDLE job = [] {
        HANDLE j = CreateJobObjectW(nullptr, nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
        li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (j && !SetInformationJobObject(j, JobObjectExtendedLimitInformation, &li, sizeof(li))) { CloseHandle(j); j = nullptr; }
        return j;
    }();
    if (!job) return false;
    std::wstring cmd;
    for (const std::string& a : args) cmd += (cmd.empty() ? L"" : L" ") + quote_arg(u8_path(a).wstring());
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(STARTUPINFOW);
    HANDLE rd = nullptr, wr = nullptr, nul = nullptr;
    std::vector<unsigned char> attr;
    HANDLE inherit[2];
    DWORD flags = CREATE_SUSPENDED;
    if (capture) { // the child gets these two handles and no others (not our sockets)
        SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
        if (!CreatePipe(&rd, &wr, &sa, 0)) return false;
        SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
        nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
        inherit[0] = wr;
        inherit[1] = nul;
        SIZE_T n = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &n);
        attr.resize(n);
        si.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr.data());
        if (!InitializeProcThreadAttributeList(si.lpAttributeList, 1, 0, &n) ||
            !UpdateProcThreadAttribute(si.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit, sizeof(inherit), nullptr, nullptr)) {
            CloseHandle(rd); CloseHandle(wr); CloseHandle(nul);
            return false;
        }
        si.StartupInfo.cb = sizeof(si);
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        si.StartupInfo.hStdInput = nul;
        si.StartupInfo.hStdOutput = si.StartupInfo.hStdError = wr;
        flags |= CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT;
    }
    PROCESS_INFORMATION pi{};
    const std::wstring exe = u8_path(args[0]).wstring();
    const BOOL ok = CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, capture, flags, nullptr, nullptr, &si.StartupInfo, &pi);
    if (capture) { DeleteProcThreadAttributeList(si.lpAttributeList); CloseHandle(wr); CloseHandle(nul); }
    if (!ok || !AssignProcessToJobObject(job, pi.hProcess)) {
        if (ok) { TerminateProcess(pi.hProcess, 1); CloseHandle(pi.hProcess); CloseHandle(pi.hThread); }
        if (rd) CloseHandle(rd);
        return false;
    }
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    c.process = pi.hProcess;
    c.out = rd;
    return true;
#else
    int p[2] = {-1, -1};
    if (capture && pipe2(p, O_CLOEXEC) != 0) return false;
    std::vector<char*> av;
    for (const std::string& a : args) av.push_back(const_cast<char*>(a.c_str()));
    av.push_back(nullptr);
    const pid_t parent = getpid();
    const long maxfd = sysconf(_SC_OPEN_MAX);
    const pid_t pid = fork();
    if (pid < 0) { if (capture) { ::close(p[0]); ::close(p[1]); } return false; }
    if (pid == 0) {
        prctl(PR_SET_PDEATHSIG, SIGTERM);
        if (getppid() != parent) _exit(127);
        if (capture) {
            const int nul = ::open("/dev/null", O_RDONLY);
            dup2(nul, 0); dup2(p[1], 1); dup2(p[1], 2);
        }
        for (int fd = 3; fd < (maxfd > 0 && maxfd < 4096 ? maxfd : 4096); ++fd) ::close(fd); // not our sockets
        execv(av[0], av.data());
        _exit(127);
    }
    if (capture) { ::close(p[1]); c.out = p[0]; }
    c.pid = pid;
    return true;
#endif
}

int read_child(Child& c, char* b, int n) {
#ifdef _WIN32
    DWORD got = 0;
    return ReadFile(c.out, b, static_cast<DWORD>(n), &got, nullptr) ? static_cast<int>(got) : 0;
#else
    return static_cast<int>(::read(c.out, b, static_cast<size_t>(n)));
#endif
}

int wait_child(Child& c) { // its exit code
#ifdef _WIN32
    WaitForSingleObject(c.process, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(c.process, &code);
    CloseHandle(c.process);
    if (c.out) CloseHandle(c.out);
    return static_cast<int>(code);
#else
    int st = 0;
    while (waitpid(c.pid, &st, 0) < 0 && errno == EINTR) {}
    if (c.out >= 0) ::close(c.out);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
#endif
}

int run(const std::vector<std::string>& args) { // in this console
    std::fflush(stdout);
    Child c;
    return spawn(args, false, c) ? wait_child(c) : 127;
}

std::string find_in_path(const std::string& name) {
#ifdef _WIN32
    const wchar_t* e = _wgetenv(L"PATH");
    std::wstring all = e ? e : L"";
    const wchar_t sep = L';';
#else
    const char* e = std::getenv("PATH");
    std::string all = e ? e : "";
    const char sep = ':';
#endif
    for (size_t a = 0; a <= all.size();) {
        const size_t b = (std::min)(all.find(sep, a), all.size());
        const fs::path dir(all.substr(a, b - a));
        std::error_code ec;
        if (dir.is_absolute() && fs::is_regular_file(dir / name, ec)) return path_u8(dir / name);
        a = b + 1;
    }
    return {};
}

bool hash_ok(const fs::path& p) {
    auto d = sha256_file(p.wstring());
    return d && sha256_hex(*d) == kCfSha256;
}

// The cloudflared to run: the one installed on this computer, else our own copy (downloaded once and checked).
std::string get_cloudflared() {
#ifdef _WIN32
    const char *exe = "cloudflared.exe", *curl_name = "curl.exe";
#else
    const char *exe = "cloudflared", *curl_name = "curl";
#endif
    if (const std::string p = find_in_path(exe); !p.empty()) return p;
    const fs::path dir = raminfer_config_dir();
    if (dir.empty()) return {};
    const fs::path mine = dir / "bin" / (std::string("cloudflared-") + kCfVersion + (std::strstr(kCfAsset, ".exe") ? ".exe" : ""));
    std::error_code ec;
    if (fs::is_regular_file(mine, ec) && hash_ok(mine)) return path_u8(mine);
    const std::string url = std::string("https://github.com/cloudflare/cloudflared/releases/download/") + kCfVersion + "/" + kCfAsset;
    const std::string curl = find_in_path(curl_name);
    if (curl.empty()) {
        std::fprintf(stderr, "curl is not installed. Install cloudflared yourself and put it on PATH:\n  %s\n", url.c_str());
        return {};
    }
    fs::create_directories(mine.parent_path(), ec);
    const fs::path part = fs::path(mine.wstring() + L".part");
    std::printf("Downloading Cloudflare's tunnel program (cloudflared %s, one time) ...\n", kCfVersion);
    if (run({curl, "-L", "--proto", "=https", "--proto-redir", "=https", "--fail", "--retry", "3", "-#", "-o", path_u8(part), url}) != 0) {
        std::fprintf(stderr, "The download failed. Check the internet connection and try again.\n");
        fs::remove(part, ec);
        return {};
    }
    if (!hash_ok(part)) {
        fs::remove(part, ec);
        std::fprintf(stderr, "The downloaded cloudflared is not the expected file (SHA-256 differs); it was deleted.\n");
        return {};
    }
    fs::permissions(part, fs::perms::owner_all, ec);
    fs::rename(part, mine, ec);
    if (ec) { std::fprintf(stderr, "Cannot save %s\n", path_u8(mine).c_str()); return {}; }
    return path_u8(mine);
}

bool valid_domain(const std::string& d) {
    if (d.size() > 253 || d.find('.') == std::string::npos) return false;
    size_t label = 0;
    for (size_t i = 0; i <= d.size(); ++i) {
        if (i == d.size() || d[i] == '.') {
            if (label == 0 || label > 63 || d[i - 1] == '-') return false;
            label = 0;
            continue;
        }
        const char c = d[i];
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || (c == '-' && label > 0))) return false;
        ++label;
    }
    return true;
}

std::string yaml_str(const std::string& s) { // single-quoted
    std::string o = "'";
    for (char c : s) { o += c; if (c == '\'') o += c; }
    return o + "'";
}

// Sets up (once) or finds the named tunnel for opt.domain and writes its config. Returns "" or the error.
std::string prepare_tunnel(ShareOptions& o) {
    const fs::path dir = raminfer_config_dir();
    if (dir.empty()) return "no settings folder (is HOME / APPDATA set?)";
    if (o.domain.empty()) {
        // A config of our own, so that a config.yml the user has for another tunnel is not picked up.
        const fs::path cfg = dir / "tunnel-quick.yml";
        if (!write_user_only_file(cfg, "no-autoupdate: true\n")) return "cannot write " + path_u8(cfg);
        o.tunnel_config = path_u8(cfg);
        return {};
    }
    const fs::path cred = dir / ("tunnel-" + o.domain + ".json"), cfg = dir / ("tunnel-" + o.domain + ".yml"),
                   routed = dir / ("tunnel-" + o.domain + ".routed");
    std::error_code ec;
    const std::string& cf = o.cloudflared;
    const bool have_cred = fs::is_regular_file(cred, ec);
    if (!have_cred || !fs::exists(routed, ec)) {
#ifdef _WIN32
        const wchar_t* h = _wgetenv(L"USERPROFILE");
#else
        const char* h = std::getenv("HOME");
#endif
        if (!h || !fs::exists(fs::path(h) / ".cloudflared" / "cert.pem", ec)) {
            std::printf("\nFirst time: sign in to Cloudflare in the browser and pick the domain that %s belongs to.\n"
                        "(The domain must already use Cloudflare's nameservers; see docs/REMOTE.md.)\n\n", o.domain.c_str());
            if (run({cf, "tunnel", "login"}) != 0) return "the Cloudflare sign-in did not finish";
        }
    }
    if (!have_cred) {
        const std::string id = random_bytes(4);
        if (id.size() != 4) return "no random numbers from the system";
        char name[32];
        std::snprintf(name, sizeof(name), "raminfer-%02x%02x%02x%02x", (unsigned char)id[0], (unsigned char)id[1],
                      (unsigned char)id[2], (unsigned char)id[3]);
        if (run({cf, "tunnel", "create", "--credentials-file", path_u8(cred), name}) != 0 || !fs::is_regular_file(cred, ec))
            return "cloudflared could not create the tunnel";
#ifndef _WIN32
        fs::permissions(cred, fs::perms::owner_read | fs::perms::owner_write, ec);
#endif
    }
    std::ifstream f(cred, std::ios::binary);
    const std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto j = parse_json(txt);
    const JsonValue* idv = j ? j->get("TunnelID") : nullptr;
    const std::string id = idv && idv->as_string() ? *idv->as_string() : std::string();
    if (id.size() != 36 || id.find_first_not_of("0123456789abcdefABCDEF-") != std::string::npos)
        return path_u8(cred) + " is damaged; delete it to make a new tunnel";
    if (!fs::exists(routed, ec)) {
        // Without --overwrite-dns: a record that already exists for this name is left alone.
        if (run({cf, "tunnel", "route", "dns", id, o.domain}) != 0)
            return "cannot point " + o.domain + " at the tunnel. If the name already has a DNS record, delete that record in "
                   "Cloudflare or pick another name";
        write_user_only_file(routed, id + "\n");
    }
    if (!write_user_only_file(cfg, "tunnel: " + id + "\ncredentials-file: " + yaml_str(path_u8(cred)) +
                                       "\nno-autoupdate: true\ningress:\n  - hostname: " + o.domain + "\n    service: http://127.0.0.1:" +
                                       std::to_string(o.port) + "\n  - service: http_status:404\n"))
        return "cannot write " + path_u8(cfg);
    o.tunnel_config = path_u8(cfg);
    return {};
}

void print_address(const std::string& base, bool quick) {
    std::fprintf(stderr,
                 "\n  Your model is online:    %s\n"
                 "  OpenAI-compatible API:   %s/v1\n"
                 "  API key:                 show it with `raminfer share key`\n%s\n",
                 base.c_str(), base.c_str(),
                 quick ? "  This is a temporary address: it changes every time. Streamed replies arrive in one piece, and a\n"
                         "  reply must be ready within about 2 minutes. For a fixed address with live streaming: --domain\n"
                       : "");
}

// The https://<words>.trycloudflare.com address in a line of cloudflared's log.
std::string quick_address(const std::string& line) {
    for (size_t a = line.find("https://"); a != std::string::npos; a = line.find("https://", a + 8)) {
        size_t e = a + 8;
        while (e < line.size() && (std::isalnum(static_cast<unsigned char>(line[e])) || line[e] == '-' || line[e] == '.')) ++e;
        const std::string u = line.substr(a, e - a);
        if (u.ends_with(".trycloudflare.com") && u != "https://api.trycloudflare.com") return u;
    }
    return {};
}

// Keeps cloudflared running. This thread never ends (Linux: a child is tied to the thread that started it).
void tunnel_loop(ShareOptions o) {
    const bool quick = o.domain.empty();
    int wait_s = 2;
    for (;;) {
        std::vector<std::string> args = {o.cloudflared, "tunnel", "--config", o.tunnel_config, "--no-autoupdate"};
        if (quick) { args.push_back("--url"); args.push_back("http://127.0.0.1:" + std::to_string(o.port)); }
        else args.push_back("run");
        Child c;
        const auto t0 = Clock::now();
        std::string last;
        if (spawn(args, true, c)) {
            std::string buf, addr = quick ? "" : "https://" + o.domain;
            bool shown = false;
            char tmp[4096];
            for (int n; (n = read_child(c, tmp, sizeof(tmp))) > 0;) {
                buf.append(tmp, static_cast<size_t>(n));
                for (size_t e; (e = buf.find('\n')) != std::string::npos; buf.erase(0, e + 1)) {
                    const std::string line = trim(buf.substr(0, e));
                    if (addr.empty()) addr = quick_address(line);
                    if (line.find(" ERR ") != std::string::npos) last = line;
                    if (!shown && !addr.empty() && line.find("Registered tunnel connection") != std::string::npos) {
                        shown = true;
                        print_address(addr, quick);
                    }
                }
                if (buf.size() > 65536) buf.clear();
            }
            wait_child(c);
        } else last = "cannot start " + o.cloudflared;
        if (Clock::now() - t0 > std::chrono::minutes(5)) wait_s = 2;
        std::fprintf(stderr, "[share] the tunnel stopped%s%s; starting it again in %d s\n", last.empty() ? "" : ": ", last.c_str(), wait_s);
        std::this_thread::sleep_for(std::chrono::seconds(wait_s));
        wait_s = (std::min)(wait_s * 2, 60);
    }
}

} // namespace

std::string start_share(const ShareOptions& opt, uint16_t server_port, const std::string& server_key) {
    if (opt.key.empty()) return "no API key"; // never open without one
    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == INVALID_SOCKET) return "socket() failed";
#ifdef _WIN32
    const BOOL excl = TRUE; // no other program may take over the port
    setsockopt(ls, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&excl), sizeof(excl));
#else
    const int on = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
#endif
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(opt.port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(ls, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0 || listen(ls, 64) != 0) {
        close_socket(ls);
        return "port " + std::to_string(opt.port) + " is in use; try --share-port " + std::to_string(opt.port + 1);
    }
    auto* g = new Gateway; // lives as long as the process
    g->opt = opt;
    g->server_port = server_port;
    g->server_key = server_key;
    std::thread([g, ls] { g->serve(ls); }).detach();
    if (opt.tunnel) {
        std::fprintf(stderr, "Connecting to Cloudflare ...\n");
        std::thread([opt] { tunnel_loop(opt); }).detach();
    } else {
        std::fprintf(stderr, "[share] gateway on http://127.0.0.1:%u (API key needed; no tunnel)\n", opt.port);
    }
    return {};
}

int cmd_share(int argc, char** argv) {
    const std::string sub = argc >= 3 ? argv[2] : "";
    if (sub == "key" || sub == "new-key") {
        const bool fresh = sub == "new-key" || load_key().empty();
        const std::string k = fresh ? new_key() : load_key();
        if (k.empty()) { std::fprintf(stderr, "Cannot save the API key.\n"); return 1; }
        std::printf("%s\n", k.c_str());
        if (sub == "new-key") std::fprintf(stderr, "The old key stops working when `raminfer share` is started again.\n");
        return 0;
    }
    ShareOptions o;
    std::vector<char*> rest = {argv[0], argv[1]}; // options for the server itself
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--domain") {
            o.domain = lower(next());
            if (!valid_domain(o.domain)) { std::fprintf(stderr, "--domain takes a name such as api.example.com\n"); return 1; }
        } else if (a == "--share-port") {
            const int p = std::atoi(next().c_str());
            if (p < 1 || p > 65535) { std::fprintf(stderr, "--share-port takes a port number\n"); return 1; }
            o.port = static_cast<uint16_t>(p);
        } else if (a == "--api-key") {
            o.key = next();
            if (o.key.size() < 16 || o.key.find_first_of(" \t\r\n") != std::string::npos) {
                std::fprintf(stderr, "--api-key needs at least 16 characters, without spaces (the address is public)\n");
                return 1;
            }
        } else if (a == "--no-tunnel") o.tunnel = false;
        else if (a == "--buffer-stream") o.buffer_stream = true;
        else if (a == "--cloudflared") o.cloudflared = next();
        else if (a == "--host") {
            std::fprintf(stderr, "`raminfer share` keeps the server itself on this computer; --host does not go with it\n");
            return 1;
        } else if (a == "-h" || a == "--help") {
            std::printf("raminfer share [-m model]                    use your model from anywhere, with an API key\n"
                        "raminfer share --domain api.example.com      the same at a fixed address on your own domain (Cloudflare)\n"
                        "raminfer share key | new-key                 show the API key / make a new one\n\n"
                        "  --share-port 8090    local port of the gateway\n"
                        "  --api-key KEY        use this key instead of the saved one (16+ characters)\n"
                        "  --cloudflared FILE   the cloudflared program to use (default: the installed one, or a checked download)\n"
                        "  --no-tunnel          only the gateway on 127.0.0.1, for a tunnel or proxy of your own\n"
                        "  --buffer-stream      send streamed replies in one piece (for proxies that hold back streams)\n"
                        "All options of `raminfer serve` except --host work too. Guide: docs/REMOTE.md\n");
            return 0;
        } else rest.push_back(argv[i]);
    }
    if (o.key.empty()) {
        o.key = load_key();
        if (o.key.empty()) {
            o.key = new_key();
            if (o.key.empty()) { std::fprintf(stderr, "Cannot save an API key in the settings folder.\n"); return 1; }
            std::printf("Your new API key (anyone who has it can use your model; `raminfer share key` shows it again):\n\n  %s\n\n",
                        o.key.c_str());
        }
    }
    if (o.tunnel) {
        if (o.domain.empty()) o.buffer_stream = true; // quick tunnels do not carry server-sent events
        if (o.cloudflared.empty()) o.cloudflared = get_cloudflared();
        if (o.cloudflared.empty()) return 1;
        if (const std::string e = prepare_tunnel(o); !e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
    }
    const int n = static_cast<int>(rest.size());
    rest.push_back(nullptr);
    return cmd_serve(n, rest.data(), false, &o);
}

} // namespace winfer
