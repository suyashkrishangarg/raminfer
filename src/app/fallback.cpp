#include "app/fallback.hpp"

#include "app/presets.hpp"
#include "core/sha256.hpp"
#include "gpu_cuda/cuda_driver.hpp"
#include "models/lora.hpp"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <csignal>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
using SOCKET = int;
#define INVALID_SOCKET (-1)
#define SD_BOTH SHUT_RDWR
static inline int closesocket(SOCKET s) { return ::close(s); }
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <thread>

namespace winfer {

namespace fs = std::filesystem;

namespace {

constexpr const char* kBuild = "b13712";
constexpr const char* kBase = "https://github.com/ggml-org/llama.cpp/releases/download/b13712/";

struct Asset { const char* file; double mb; const char* sha256; };
struct Flavor { const char* name; const char* label; std::vector<Asset> assets; };

// SHA-256 as published by GitHub for the release's files.
const Flavor& flavor(const std::string& name) {
    static const std::vector<Flavor> all = {
#ifdef _WIN32
        {"cuda13", "NVIDIA GPU (CUDA 13)", {
            {"llama-b13712-bin-win-cuda-13.5-x64.zip", 230, "a9e90f33388c6c58017137243b78a17caaf465fe9e1d93f1ffcc80cf48675304"},
            {"cudart-llama-bin-win-cuda-13.5-x64.zip", 426, "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba"}}},
        {"cuda12", "NVIDIA GPU (CUDA 12)", {
            {"llama-b13712-bin-win-cuda-12.4-x64.zip", 392, "2389ac1a959867e9bcc5ece85aef6c23cc681d407cb8a379d69816aa8c99d338"},
            {"cudart-llama-bin-win-cuda-12.4-x64.zip", 391, "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"}}},
        {"vulkan", "graphics card (Vulkan)", {
            {"llama-b13712-bin-win-vulkan-x64.zip", 31, "af10159ab94a14ed420f0b47107d6e912bf9385e6729e8991a0d27692c9e865b"}}},
        {"cpu", "processor", {
            {"llama-b13712-bin-win-cpu-x64.zip", 28, "6581956c33d377e206cb29090cbc36266412b47c2e9a20f710739e7f1ab3957a"}}},
#else
        {"cuda13", "NVIDIA GPU (CUDA 13)", {
            {"llama-b13712-bin-ubuntu-cuda-13.5-x64.tar.gz", 228, "acb2fb786167d7656d136ef2f9b8cca3e780a89cb825a32a281d875bcef7d817"},
            {"cudart-llama-b13712-bin-ubuntu-cuda-13.5-x64.tar.gz", 444, "e8f3449a9b8d56356afc688380327760c438ad85eb9e86448bda41df7b9aa24b"}}},
        {"cuda12", "NVIDIA GPU (CUDA 12)", {
            {"llama-b13712-bin-ubuntu-cuda-12.8-x64.tar.gz", 244, "4def28d6cc87846414c502ff105a03d93e961e9f8079830963d03a3331cafeb2"},
            {"cudart-llama-b13712-bin-ubuntu-cuda-12.8-x64.tar.gz", 594, "0053e9a6df6bca6922854aede7ac79cf4783828a6c3188dd7afef788ca34fcda"}}},
        {"vulkan", "graphics card (Vulkan)", {
            {"llama-b13712-bin-ubuntu-vulkan-x64.tar.gz", 30, "f6726919c8a77998565524a2e872303b9a4219947d20976e0867c845b98beb6b"}}},
        {"cpu", "processor", {
            {"llama-b13712-bin-ubuntu-x64.tar.gz", 25, "d3c9ba3865eb52b2eea80f84a3185cf6a2cb4b5a80c8909d43f5eda2368bfeec"}}},
#endif
    };
    for (const Flavor& f : all) if (name == f.name) return f;
    return all.back();
}

std::string u8(const fs::path& p) {
    const auto s = p.u8string();
    return std::string(reinterpret_cast<const char*>(s.data()), s.size());
}

fs::path env_dir(const char* name) {
#ifdef _WIN32
    const wchar_t* v = _wgetenv(std::wstring(name, name + std::strlen(name)).c_str());
#else
    const char* v = std::getenv(name);
#endif
    return (v && *v) ? fs::path(v) : fs::path();
}

// Big files that can be fetched again: $RAMINFER_CACHE, else the usual per-user place.
fs::path cache_dir() {
    if (fs::path p = env_dir("RAMINFER_CACHE"); !p.empty()) return p;
#ifdef _WIN32
    if (fs::path p = env_dir("LOCALAPPDATA"); !p.empty()) return p / "raminfer";
#else
    if (fs::path p = env_dir("XDG_CACHE_HOME"); !p.empty()) return p / "raminfer";
    if (fs::path p = env_dir("HOME"); !p.empty()) return p / ".cache" / "raminfer";
#endif
    return fs::temp_directory_path() / "raminfer";
}

// ---- Processes. Arguments are passed as a list, never through a shell. ----
class Child {
public:
    ~Child() { kill(); }
    bool start(const std::vector<std::string>& args, bool quiet, const fs::path& log = {});
    bool running();
    int  wait(); // exit code, -1 on error
    void kill();
private:
#ifdef _WIN32
    HANDLE proc_ = nullptr, job_ = nullptr;
#else
    pid_t pid_ = -1;
    int   code_ = -1;
#endif
};

#ifdef _WIN32
std::wstring wide(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}
// The quoting CommandLineToArgvW undoes.
std::wstring quote_arg(const std::wstring& a) {
    if (!a.empty() && a.find_first_of(L" \t\"") == std::wstring::npos) return a;
    std::wstring q = L"\"";
    size_t slashes = 0;
    for (wchar_t c : a) {
        if (c == L'\\') { ++slashes; continue; }
        q.append(c == L'"' ? slashes * 2 + 1 : slashes, L'\\');
        slashes = 0;
        q += c;
    }
    q.append(slashes * 2, L'\\');
    return q + L"\"";
}
bool Child::start(const std::vector<std::string>& args, bool quiet, const fs::path&) {
    std::wstring cmd;
    for (const std::string& a : args) cmd += (cmd.empty() ? L"" : L" ") + quote_arg(wide(a));
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    // No inherited handles: a child must not keep the server's port or files open.
    if (!CreateProcessW(wide(args[0]).c_str(), cmd.data(), nullptr, nullptr, FALSE,
                        CREATE_SUSPENDED | (quiet ? CREATE_NO_WINDOW : 0), nullptr, nullptr, &si, &pi)) return false;
    // The job ends the child whenever this process ends, however it ends.
    job_ = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
    li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (job_) {
        SetInformationJobObject(job_, JobObjectExtendedLimitInformation, &li, sizeof(li));
        AssignProcessToJobObject(job_, pi.hProcess);
    }
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    proc_ = pi.hProcess;
    return true;
}
bool Child::running() { return proc_ && WaitForSingleObject(proc_, 0) == WAIT_TIMEOUT; }
int Child::wait() {
    DWORD code = 1;
    if (!proc_) return -1;
    WaitForSingleObject(proc_, INFINITE);
    return GetExitCodeProcess(proc_, &code) ? static_cast<int>(code) : -1;
}
void Child::kill() {
    if (proc_) {
        TerminateProcess(proc_, 1);
        WaitForSingleObject(proc_, 5000); // its memory must be free before the next model loads
        CloseHandle(proc_);
    }
    if (job_) CloseHandle(job_);
    proc_ = job_ = nullptr;
}
#else
bool Child::start(const std::vector<std::string>& args, bool quiet, const fs::path& log) {
    std::vector<char*> av;
    for (const std::string& a : args) av.push_back(const_cast<char*>(a.c_str()));
    av.push_back(nullptr);
    const std::string logs = log.empty() ? "/dev/null" : log.string() + ".out"; // what comes before --log-file opens
    const pid_t parent = getpid();
    const long max_fd = (std::min)(sysconf(_SC_OPEN_MAX), 65536L);
    pid_ = fork();
    if (pid_ < 0) return false;
    if (pid_ == 0) { // only async-signal-safe calls until exec
        prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (getppid() != parent) _exit(127);
        if (quiet) {
            setsid(); // Ctrl+C in the terminal stops a reply, not llama-server
            const int in = open("/dev/null", O_RDONLY), out = open(logs.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
            if (in >= 0) dup2(in, 0);
            if (out >= 0) { dup2(out, 1); dup2(out, 2); }
        }
        for (int fd = 3; fd < max_fd; ++fd) close(fd);
        execvp(av[0], av.data());
        _exit(127);
    }
    return true;
}
bool Child::running() {
    if (pid_ <= 0) return false;
    int st = 0;
    if (waitpid(pid_, &st, WNOHANG) == 0) return true;
    code_ = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    pid_ = -1;
    return false;
}
int Child::wait() {
    int st = 0;
    if (pid_ <= 0) return code_;
    if (waitpid(pid_, &st, 0) < 0) return -1;
    pid_ = -1;
    return code_ = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}
void Child::kill() {
    if (pid_ <= 0) return;
    ::kill(pid_, SIGKILL);
    waitpid(pid_, nullptr, 0);
    pid_ = -1;
}
#endif

int run_program(const std::vector<std::string>& args) {
    Child c;
    return c.start(args, false) ? c.wait() : -1;
}

std::string system_tool(const char* name) {
#ifdef _WIN32
    wchar_t dir[MAX_PATH];
    const UINT n = GetSystemDirectoryW(dir, MAX_PATH);
    return u8(fs::path(std::wstring(dir, n)) / (std::string(name) + ".exe")); // Windows 10 1803+ has curl and tar
#else
    return name;
#endif
}

Result<void> fetch(const Asset& a, const fs::path& dest) {
    std::error_code ec;
    const fs::path part = fs::path(dest) += ".part";
    std::fprintf(stderr, "Downloading %s (%.0f MB) ...\n", a.file, a.mb);
    const std::string url = std::string(kBase) + a.file;
    int rc = run_program({system_tool("curl"), "-L", "--fail", "--retry", "5", "--retry-delay", "3", "-#", "-C", "-", "-o", u8(part), url});
#ifndef _WIN32
    if (rc == 127) rc = run_program({"wget", "-c", "-O", u8(part), url});
#endif
    // curl says 33 (or 22 for HTTP 416) when an earlier run had already fetched every byte: the checksum decides.
    if (rc != 0 && !((rc == 33 || rc == 22) && fs::exists(part, ec)))
        return fail(std::string("could not download ") + a.file + " (code " + std::to_string(rc) + "). Check the internet connection and try again");
    auto d = sha256_file(part.wstring());
    if (!d) return d.error();
    if (sha256_hex(*d) != a.sha256) {
        fs::remove(part, ec);
        return fail(std::string(a.file) + " is damaged or was changed (wrong SHA-256); it was deleted. Try again");
    }
    fs::rename(part, dest, ec);
    if (ec) return fail("cannot save " + u8(dest) + ": " + ec.message());
    return {};
}

fs::path find_server(const fs::path& dir) {
#ifdef _WIN32
    const char* exe = "llama-server.exe";
#else
    const char* exe = "llama-server";
#endif
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(dir, ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec))
        if (it->path().filename() == exe) return it->path();
    return {};
}

// The llama-server for this flavor, downloaded, checked and unpacked if it is not there yet.
Result<fs::path> install_llama(const std::string& name) {
    const Flavor& f = flavor(name);
    const fs::path root = cache_dir() / "llama.cpp", home = root / (std::string(kBuild) + "-" + f.name);
    if (fs::path p = find_server(home); !p.empty()) return p;
    std::error_code ec;
    fs::create_directories(root, ec);
    double mb = 0;
    for (const Asset& a : f.assets) mb += a.mb;
    std::fprintf(stderr, "Getting llama.cpp %s for your %s: %.0f MB, once, into %s\n", kBuild, f.label, mb, u8(root).c_str());
    // Unpacked next to the final place and renamed when complete, so a half-finished try is never used.
    const fs::path tmp = root / (std::string(kBuild) + "-" + f.name + ".new");
    fs::remove_all(tmp, ec);
    std::vector<fs::path> archives;
    fs::path server;
    for (const Asset& a : f.assets) {
        const fs::path arc = root / a.file;
        if (auto r = fetch(a, arc); !r) return r.error();
        archives.push_back(arc);
        const fs::path out = tmp / std::to_string(archives.size());
        fs::create_directories(out, ec);
        if (ec) return fail("cannot create " + u8(out) + ": " + ec.message());
        if (const int rc = run_program({system_tool("tar"), "-xf", u8(arc), "-C", u8(out)}); rc != 0)
            return fail(std::string("could not unpack ") + a.file + " (code " + std::to_string(rc) + ")");
        if (server.empty()) { server = find_server(out); continue; }
        // The CUDA runtime libraries go next to the program.
        for (const auto& e : fs::recursive_directory_iterator(out, ec))
            if (!e.is_directory()) fs::rename(e.path(), server.parent_path() / e.path().filename(), ec);
    }
    if (server.empty()) return fail("llama-server is missing from the llama.cpp download");
    fs::remove_all(home, ec);
    fs::rename(tmp, home, ec);
    if (ec) return fail("cannot save " + u8(home) + ": " + ec.message());
    for (const fs::path& a : archives) fs::remove(a, ec);
    server = find_server(home);
    if (server.empty()) return fail("llama-server is missing from " + u8(home));
    return server;
}

std::string pick_flavor(vk::GpuMode mode) {
    if (const char* v = std::getenv("RAMINFER_LLAMA_BUILD"); v && *v) return v; // cuda13, cuda12, vulkan or cpu
    if (mode == vk::GpuMode::Off) return "cpu";
    if (mode != vk::GpuMode::Vk) {
        if (cuda_total_vram() > 0) {
            std::string why;
            const cuda::DriverApi* api = cuda::load_driver(&why);
            int v = 0;
            if (api && api->cuDriverGetVersion && api->cuDriverGetVersion(&v) == 0) {
                if (v >= 13000) return "cuda13";
                if (v >= 12000) return "cuda12";
            }
        }
    }
    vk::GpuVkBackend vkb;
    if (vkb.init() && (mode == vk::GpuMode::Vk || vkb.info().is_discrete)) return "vulkan";
    return "cpu"; // integrated graphics are usually slower than the processor at this
}

uint16_t free_port() {
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return 0;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(a);
    uint16_t port = 0;
    if (bind(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0 && getsockname(s, reinterpret_cast<sockaddr*>(&a), &len) == 0)
        port = ntohs(a.sin_port);
    closesocket(s);
    return port;
}

std::string random_key() {
    std::random_device rd; // the operating system's generator on every compiler we build with
    char b[9];
    std::string k;
    for (int i = 0; i < 8; ++i) { std::snprintf(b, sizeof(b), "%08x", static_cast<unsigned>(rd())); k += b; }
    return k;
}

std::string tail_of(const fs::path& p, size_t lines) {
    std::ifstream f(p, std::ios::binary);
    std::vector<std::string> v;
    for (std::string l; std::getline(f, l);) {
        while (!l.empty() && l.back() == '\r') l.pop_back();
        if (!l.empty()) v.push_back(l);
    }
    std::string out;
    for (size_t i = v.size() > lines ? v.size() - lines : 0; i < v.size(); ++i) out += "\n    " + v[i];
    return out;
}

// An mmproj*.gguf next to the model whose name contains the model's name without its quantization.
fs::path find_projector(const EngineOptions& o) {
    if (o.mmproj == "off" || o.mmproj.empty()) return {};
    if (o.mmproj != "auto") return fs::path(std::u8string(o.mmproj.begin(), o.mmproj.end()));
    auto lower = [](std::string s) { for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); return s; };
    const fs::path model(o.model_path);
    std::string base = lower(u8(model.stem()));
    for (const char* tag : {"-ud-q", "-iq", "-q", "-bf16", "-f16", "-f32"})
        if (const size_t at = base.rfind(tag); at != std::string::npos) base.resize(at);
    std::error_code ec;
    for (const fs::path& dir : {model.parent_path(), model.parent_path() / "vision"})
        for (const auto& e : fs::directory_iterator(dir, ec)) {
            const std::string n = lower(u8(e.path().filename()));
            const size_t at = n.find(base);
            if (n.starts_with("mmproj") && n.ends_with(".gguf") && at != std::string::npos &&
                std::strchr("-._", n[at + base.size()])) return e.path();
        }
    return {};
}

class FallbackEngine final : public ChatEngine, public LlamaFallback {
public:
    ~FallbackEngine() override { child_.kill(); }

    Result<void> load(const EngineOptions& o, const GGUFFile* gf, const std::string& why) {
        const fs::path model(o.model_path);
        if (model.extension() == ".packed")
            return fail(why + ". llama.cpp could run it, but only from the original .gguf file (raminfer unpack makes one)");
        std::fprintf(stderr, "\nNote: %s.\nIt runs on llama.cpp %s instead (the fallback engine), so raminfer's own speedups do not apply.\n\n",
                     why.c_str(), kBuild);
#ifdef _WIN32
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return fail("WSAStartup failed");
#endif
        fs::path exe = env_dir("RAMINFER_LLAMA_SERVER"); // your own build instead of the download
        std::string how = "your llama-server";
        if (exe.empty()) {
            const std::string fl = pick_flavor(o.gpu_mode);
            auto r = install_llama(fl);
            if (!r) return r.error();
            exe = *r;
            how = flavor(fl).label;
        }
        arch_ = gf ? gf->get_str("general.architecture").value_or("unknown") : "unknown";
        embeds_ = gf && gf->get_u64(arch_ + ".pooling_type").value_or(0) != 0;
        ctx_ = o.max_context;
        if (gf) ctx_ = static_cast<uint32_t>((std::min<uint64_t>)(ctx_, gf->get_u64(arch_ + ".context_length").value_or(ctx_)));
        const fs::path mm = find_projector(o);
        sees_ = !mm.empty();
        key_ = random_key();
        port_ = free_port();
        if (!port_) return fail("no free network port for llama.cpp");
        std::error_code ec;
        const fs::path logdir = cache_dir() / "logs";
        fs::create_directories(logdir, ec);
        const fs::path log = logdir / ("llama-server-" + std::to_string(port_) + ".log");
        std::vector<std::string> a = {u8(exe), "-m", u8(model), "--host", "127.0.0.1", "--port", std::to_string(port_),
                                      "-c", std::to_string(ctx_), "--no-ui", "--log-file", u8(log),
                                      "--alias", u8(model.stem())}; // else replies would carry the file's full path
        auto add = [&](std::initializer_list<std::string> v) { a.insert(a.end(), v); };
        if (o.threads) add({"-t", std::to_string(o.threads)});
        if (o.gpu_mode == vk::GpuMode::Off) add({"--device", "none", "-ngl", "0"});
        if (o.cache_type == "q8_0" || o.cache_type == "q4_0") add({"-ctk", o.cache_type, "-ctv", o.cache_type});
        if (!mm.empty()) add({"--mmproj", u8(mm)});
        if (embeds_) add({"--embeddings"});
        // llama-server turns thinking on for every template that can think. Small Qwen3.5 models' templates think only
        // when asked, so keep that default; a request's enable_thinking still turns it on.
        if (gf && gf->get_str("tokenizer.chat_template").value_or("").find("enable_thinking is defined and enable_thinking is true") != std::string::npos)
            add({"--reasoning", "off"});
        for (const std::string& l : o.loras) {
            const auto la = parse_lora_arg(l);
            char sc[32];
            std::snprintf(sc, sizeof(sc), ":%g", static_cast<double>(la.scale));
            add({"--lora-scaled", u8(fs::path(la.path)) + sc});
        }
        // The key goes through the environment, where other users' process lists do not show it.
#ifdef _WIN32
        SetEnvironmentVariableW(L"LLAMA_API_KEY", wide(key_).c_str());
        const bool started = child_.start(a, true, log);
        SetEnvironmentVariableW(L"LLAMA_API_KEY", nullptr);
#else
        setenv("LLAMA_API_KEY", key_.c_str(), 1);
        const bool started = child_.start(a, true, log);
        unsetenv("LLAMA_API_KEY");
#endif
        if (!started) return fail("could not start " + u8(exe));
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            if (!child_.running())
                return fail("llama.cpp could not load the model either. Its last messages (" + u8(log) + "):" + tail_of(log, 8) + tail_of(fs::path(log) += ".out", 4));
            int status = 0;
            const auto r = forward("GET", "/health", "", [&](int code, const std::string&) { status = code; return true; },
                                   [](std::string_view) { return true; }, {});
            if (r && status == 200) break;
            if (std::chrono::steady_clock::now() - t0 > std::chrono::minutes(15)) return fail("llama.cpp did not finish loading the model");
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const std::string tmpl = gf ? gf->get_str("tokenizer.chat_template").value_or("") : "";
        set_file_info(o.model_path, tmpl);
        char b[96];
        std::snprintf(b, sizeof(b), ", context %u) loaded in %.1f s", ctx_, sec);
        desc_ = u8(model.filename()) + " (" + arch_ + ", on llama.cpp " + kBuild + ", " + how + b + (sees_ ? ", sees images" : "");
        return {};
    }

    // ChatEngine
    LlamaFallback* fallback() override { return this; }
    const Tokenizer& tokenizer() const override { return tok_; }
    uint32_t context() const override { return ctx_; }
    std::string description() const override { return desc_; }
    bool can_see_images() const override { return sees_; }
    size_t parallel() const override { return 4; } // llama-server queues requests itself
    bool enable_parallel(size_t, std::function<void()>) override { return true; }
    Result<EngineResult> generate(const std::vector<int32_t>&, size_t, const SamplerParams&, const std::function<void(int32_t)>&) override {
        return fail("this is not available for a model that runs on llama.cpp");
    }
    void request_stop() override { // llama-server stops generating when the connection closes
        // Also called from the chat's Ctrl+C signal handler, maybe while this very thread holds the lock: never block.
        for (int i = 0; i < 1000; ++i) {
            if (std::unique_lock<std::mutex> lk(mu_, std::try_to_lock); lk) {
                for (SOCKET s : open_) shutdown(s, SD_BOTH);
                return;
            }
            std::this_thread::yield();
        }
    }

    // LlamaFallback
    bool embeds() const override { return embeds_; }
    Result<void> forward(const std::string& method, const std::string& path, const std::string& body,
                         const std::function<bool(int, const std::string&)>& on_head,
                         const std::function<bool(std::string_view)>& on_body,
                         const std::function<bool()>& wanted) override {
        SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (s == INVALID_SOCKET) return fail("socket() failed");
        struct Closer {
            FallbackEngine& e; SOCKET s;
            ~Closer() { { std::lock_guard<std::mutex> lk(e.mu_); e.open_.erase(s); } closesocket(s); }
        } closer{*this, s};
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(port_);
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (connect(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) return fail("llama.cpp is not running any more");
        { std::lock_guard<std::mutex> lk(mu_); open_.insert(s); }
        std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nAuthorization: Bearer " + key_ +
                          "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        for (size_t off = 0; off < req.size();) {
            const auto n = send(s, req.data() + off, static_cast<int>((std::min)(req.size() - off, size_t(1) << 20)), 0);
            if (n <= 0) return fail("llama.cpp closed the connection");
            off += static_cast<size_t>(n);
        }
        std::string buf;
        std::vector<char> tmp(16384);
        auto more = [&] {
            while (wanted) {
                fd_set f;
                FD_ZERO(&f);
#ifndef _WIN32
                if (s >= FD_SETSIZE) break;
#endif
                FD_SET(s, &f);
                timeval half{0, 500000};
                if (select(static_cast<int>(s) + 1, &f, nullptr, nullptr, &half) != 0) break;
                if (!wanted()) return false;
            }
            const auto n = recv(s, tmp.data(), static_cast<int>(tmp.size()), 0);
            if (n <= 0) return false;
            buf.append(tmp.data(), static_cast<size_t>(n));
            return true;
        };
        size_t end;
        while ((end = buf.find("\r\n\r\n")) == std::string::npos)
            if (buf.size() > (1u << 16) || !more()) return fail(child_running() ? "llama.cpp ended the request" : "llama.cpp stopped unexpectedly");
        std::string head = buf.substr(0, end), low = head;
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        buf.erase(0, end + 4);
        const int status = head.size() > 12 ? std::atoi(head.c_str() + 9) : 0;
        auto field = [&](const char* name) -> std::string {
            const std::string k = std::string("\r\n") + name + ":";
            const size_t at = low.find(k);
            if (at == std::string::npos) return {};
            const size_t b = head.find_first_not_of(' ', at + k.size()), e = head.find("\r\n", at + 2);
            return b == std::string::npos || (e != std::string::npos && b >= e) ? std::string() : head.substr(b, e == std::string::npos ? e : e - b);
        };
        const bool chunked = low.find("\r\ntransfer-encoding: chunked") != std::string::npos;
        const std::string len = field("content-length");
        size_t left = len.empty() ? SIZE_MAX : static_cast<size_t>(std::strtoull(len.c_str(), nullptr, 10));
        const std::string type = field("content-type");
        if (!on_head(status, type.empty() ? "application/json" : type)) return {};
        ChunkedDecoder dec;
        for (;;) {
            if (!buf.empty()) {
                std::string out;
                if (chunked) { if (!dec.feed(buf, out)) return fail("unreadable reply from llama.cpp"); }
                else { out = buf.substr(0, left); if (left != SIZE_MAX) left -= out.size(); }
                buf.clear();
                if (!out.empty() && !on_body(out)) return {};
            }
            if (chunked ? dec.done() : left == 0) return {};
            if (!more()) return {}; // closed: by llama-server at the end, or by request_stop()
        }
    }

private:
    bool child_running() { std::lock_guard<std::mutex> lk(child_mu_); return child_.running(); }

    Child child_;
    std::mutex child_mu_, mu_;
    std::set<SOCKET> open_;
    uint16_t port_ = 0;
    std::string key_, desc_;
    uint32_t ctx_ = 0;
    bool sees_ = false, embeds_ = false;
    Tokenizer tok_; // empty: llama-server does the tokenizing
};

std::string error_text(const std::string& body, int status) {
    if (auto j = parse_json(body))
        if (const JsonValue* e = j->get("error")) {
            if (e->as_string()) return *e->as_string();
            if (const JsonValue* m = e->get("message"); m && m->as_string()) return *m->as_string();
        }
    return "llama.cpp answered with HTTP status " + std::to_string(status);
}

std::string jstr(const JsonValue& v, const char* key) {
    const JsonValue* x = v.get(key);
    return x && x->as_string() ? *x->as_string() : std::string();
}
double jnum(const JsonValue* v, const char* key) {
    const JsonValue* x = v ? v->get(key) : nullptr;
    return x ? x->as_double().value_or(0.0) : 0.0;
}

} // namespace

bool ChunkedDecoder::feed(std::string_view in, std::string& out) {
    while (!in.empty() && state_ != State::Done) {
        if (state_ == State::Data) {
            const size_t n = (std::min)(left_, in.size());
            out.append(in.substr(0, n));
            in.remove_prefix(n);
            left_ -= n;
            if (left_ == 0) state_ = State::DataEnd;
            continue;
        }
        const char c = in.front();
        in.remove_prefix(1);
        if (c != '\n') {
            if (line_.size() > 8192) return false;
            line_.push_back(c);
            continue;
        }
        if (!line_.empty() && line_.back() == '\r') line_.pop_back();
        if (state_ == State::DataEnd) {
            if (!line_.empty()) return false;
            state_ = State::Size;
        } else if (state_ == State::Size) {
            char* e = nullptr;
            const unsigned long long n = std::strtoull(line_.c_str(), &e, 16);
            if (e == line_.c_str() || (*e && *e != ';' && *e != ' ')) return false;
            left_ = static_cast<size_t>(n);
            state_ = n ? State::Data : State::Trailer;
        } else if (line_.empty()) {
            state_ = State::Done;
        }
        line_.clear();
    }
    return true;
}

Result<FallbackReply> LlamaFallback::chat(JsonObject body, const std::function<bool(const FallbackDelta&)>& on_delta,
                                          const std::function<bool()>& wanted) {
    body["stream"] = JsonValue{true};
    JsonObject so;
    so["include_usage"] = JsonValue{true};
    body["stream_options"] = JsonValue{so};
    FallbackReply r;
    int status = 0;
    bool finished = false;
    std::string line, err_body, stream_err;
    std::map<int64_t, ToolCall> calls; // pieces of each call arrive under its index
    auto event = [&](const std::string& data) {
        if (data == "[DONE]") return true;
        auto j = parse_json(data);
        if (!j) return true;
        if (j->get("error")) { stream_err = error_text(data, status); return false; }
        if (const JsonValue* u = j->get("usage"); u && u->as_object()) {
            r.prompt_tokens = static_cast<size_t>(jnum(u, "prompt_tokens"));
            r.output_tokens = static_cast<size_t>(jnum(u, "completion_tokens"));
        }
        if (const JsonValue* t = j->get("timings"); t && t->as_object()) {
            r.cached_tokens = static_cast<size_t>(jnum(t, "cache_n"));
            r.prompt_ms = jnum(t, "prompt_ms");
            r.decode_ms = jnum(t, "predicted_ms");
        }
        const JsonValue* ch = j->get("choices");
        if (!ch || !ch->as_array() || ch->as_array()->empty()) return true;
        const JsonValue& c = ch->as_array()->front();
        if (const std::string f = jstr(c, "finish_reason"); !f.empty()) { r.finish = f; finished = true; }
        const JsonValue* d = c.get("delta");
        if (!d) return true;
        if (const JsonValue* tc = d->get("tool_calls"); tc && tc->as_array())
            for (const JsonValue& x : *tc->as_array()) {
                ToolCall& t = calls[static_cast<int64_t>(jnum(&x, "index"))];
                if (const std::string id = jstr(x, "id"); !id.empty()) t.id = id;
                if (const JsonValue* fn = x.get("function")) { t.name += jstr(*fn, "name"); t.arguments += jstr(*fn, "arguments"); }
            }
        FallbackDelta fd{jstr(*d, "reasoning_content"), jstr(*d, "content")};
        r.thinking += fd.thinking;
        r.text += fd.content;
        if ((fd.thinking.empty() && fd.content.empty()) || on_delta(fd)) return true;
        r.cut = true;
        return false;
    };
    auto fr = forward("POST", "/v1/chat/completions", dump_json(JsonValue{std::move(body)}),
        [&](int code, const std::string&) { status = code; return true; },
        [&](std::string_view b) {
            if (status != 200) { err_body.append(b); return err_body.size() < (1u << 20); }
            for (char ch : b) {
                if (ch != '\n') { line.push_back(ch); continue; }
                if (!line.empty() && line.back() == '\r') line.pop_back();
                const bool go = !line.starts_with("data:") || event(line.substr(line.size() > 5 && line[5] == ' ' ? 6 : 5));
                line.clear();
                if (!go) return false;
            }
            return true;
        });
    if (!fr) return fr.error();
    if (status != 200) return fail(error_text(err_body, status));
    if (!stream_err.empty()) return fail(stream_err);
    if (!finished) r.cut = true;
    for (auto& [i, t] : calls) r.calls.push_back(std::move(t));
    return r;
}

Result<size_t> LlamaFallback::count_tokens(const JsonObject& body) {
    auto ask = [&](const char* path, const JsonObject& b) -> Result<JsonValue> {
        int status = 0;
        std::string out;
        auto r = forward("POST", path, dump_json(JsonValue{b}), [&](int c, const std::string&) { status = c; return true; },
                         [&](std::string_view x) { out.append(x); return out.size() < (64u << 20); });
        if (!r) return r.error();
        if (status != 200) return fail(error_text(out, status));
        return parse_json(out);
    };
    auto p = ask("/apply-template", body);
    if (!p) return p.error();
    JsonObject t;
    t["content"] = JsonValue{jstr(*p, "prompt")};
    t["parse_special"] = JsonValue{true};
    t["add_special"] = JsonValue{true}; // /apply-template leaves out the first token (BOS)
    auto k = ask("/tokenize", t);
    if (!k) return k.error();
    const JsonValue* v = k->get("tokens");
    return v && v->as_array() ? v->as_array()->size() : size_t(0);
}

void fallback_sampling(JsonObject& body, const ModelPreset& preset, const SamplingOverrides& flags, bool thinks) {
    auto put = [&](const char* key, double v) { if (!body.count(key)) body[key] = JsonValue{v}; };
    SamplingOverrides given = flags;
    if (auto it = body.find("temperature"); it != body.end() && it->second.as_double())
        given.temperature = static_cast<float>(*it->second.as_double());
    if (preset.known) {
        const bool exact = body.count("tools") || body.count("response_format") || body.count("json_schema") || body.count("grammar");
        const SamplingPreset p = preset.pick(thinks, exact, false, given);
        put("temperature", p.temperature);
        put("top_p", p.top_p);
        if (!body.count("top_k")) body["top_k"] = JsonValue{static_cast<int64_t>(p.top_k)};
        put("min_p", p.min_p);
        put("presence_penalty", p.presence_penalty);
        put("repeat_penalty", p.repeat_penalty);
        return;
    }
    if (flags.temperature) put("temperature", *flags.temperature);
    if (flags.top_p) put("top_p", *flags.top_p);
    if (flags.top_k && !body.count("top_k")) body["top_k"] = JsonValue{static_cast<int64_t>(*flags.top_k)};
    if (flags.min_p) put("min_p", *flags.min_p);
    if (flags.presence_penalty) put("presence_penalty", *flags.presence_penalty);
    if (flags.repeat_penalty) put("repeat_penalty", *flags.repeat_penalty);
}

Result<std::unique_ptr<ChatEngine>> load_fallback_engine(const EngineOptions& opt, const GGUFFile* gguf, const std::string& why) {
    auto e = std::make_unique<FallbackEngine>();
    if (auto r = e->load(opt, gguf, why); !r) return r.error();
    return std::unique_ptr<ChatEngine>(std::move(e));
}

} // namespace winfer
