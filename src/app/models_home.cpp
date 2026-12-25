#include "app/models_home.hpp"

#ifdef _WIN32
#include <windows.h>
#endif

#include <cstdlib>
#include <fstream>
#include <string>

namespace winfer {

namespace fs = std::filesystem;

fs::path exe_folder() {
    std::error_code ec;
#ifdef _WIN32
    wchar_t buf[4096];
    const DWORD n = GetModuleFileNameW(nullptr, buf, 4096);
    if (n == 0 || n >= 4096) return fs::current_path(ec);
    return fs::path(std::wstring(buf, n)).parent_path();
#else
    const fs::path p = fs::read_symlink("/proc/self/exe", ec);
    return ec ? fs::current_path(ec) : p.parent_path();
#endif
}

fs::path models_home() {
#ifdef _WIN32
    if (const wchar_t* v = _wgetenv(L"RAMINFER_MODELS"); v && *v) return fs::path(v);
#else
    if (const char* v = std::getenv("RAMINFER_MODELS"); v && *v) return fs::path(v);
#endif
    std::error_code ec;
    if (fs::is_directory("models", ec)) return "models";
    std::ifstream f(exe_folder() / "models-folder.txt", std::ios::binary);
    std::string line;
    if (f && std::getline(f, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.starts_with("\xEF\xBB\xBF")) line.erase(0, 3);
        if (!line.empty()) return exe_folder() / fs::path(std::u8string(line.begin(), line.end()));
    }
    return "models";
}

} // namespace winfer
