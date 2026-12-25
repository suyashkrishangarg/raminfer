// A stand-in for cloudflared in tests/test_share.py: takes the same commands and connects to nothing.
// Each call is appended to $FAKE_CF_LOG as "<pid> <arguments>".
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif

int main(int argc, char** argv) {
    std::string all;
    for (int i = 1; i < argc; ++i) all += (i > 1 ? " " : "") + std::string(argv[i]);
    if (const char* log = std::getenv("FAKE_CF_LOG")) std::ofstream(log, std::ios::app) << getpid() << " " << all << "\n";
    auto has = [&](const char* s) { return all.find(s) != std::string::npos; };
    if (has("tunnel login")) {
        const char* home = std::getenv(
#ifdef _WIN32
            "USERPROFILE"
#else
            "HOME"
#endif
        );
        std::filesystem::create_directories(std::filesystem::path(home) / ".cloudflared");
        std::ofstream(std::filesystem::path(home) / ".cloudflared" / "cert.pem") << "test\n";
        return 0;
    }
    if (has("tunnel create")) {
        for (int i = 1; i + 1 < argc; ++i)
            if (!std::strcmp(argv[i], "--credentials-file"))
                std::ofstream(argv[i + 1]) << "{\"TunnelID\":\"01234567-89ab-cdef-0123-456789abcdef\"}\n";
        return 0;
    }
    if (has("route dns")) return has("taken.") ? 1 : 0;
    if (has("--url")) {
        std::fprintf(stderr, "2026-01-01T00:00:00Z INF Requesting new quick Tunnel on trycloudflare.com... https://api.trycloudflare.com\n"
                             "2026-01-01T00:00:00Z INF |  https://some-test-words.trycloudflare.com  |\n");
    }
    std::fprintf(stderr, "2026-01-01T00:00:00Z INF Registered tunnel connection connIndex=0\n");
    std::fflush(stderr);
    if (has("--url") && std::getenv("FAKE_CF_CRASH")) return 1;
    std::this_thread::sleep_for(std::chrono::minutes(10));
}
