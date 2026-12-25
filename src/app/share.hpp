#pragma once

#include <cstdint>
#include <string>

namespace winfer {

// Remote access (docs/REMOTE.md). `raminfer share` runs the normal server on 127.0.0.1 and, next to it, a gateway on a
// second loopback port. Only the Cloudflare tunnel connects to the gateway. The gateway wants the API key on every
// request, lets only the API endpoints through, and marks what it forwards as remote (kRemoteHeader), so the
// server refuses to switch models or list this computer's files for it.
struct ShareOptions {
    uint16_t    port = 8090;       // the gateway's loopback port
    std::string key;               // API key every remote request must carry
    std::string domain;            // fixed address (api.example.com); empty = a random *.trycloudflare.com address
    bool        tunnel = true;     // false: only the gateway (--no-tunnel), for another tunnel or proxy
    bool        buffer_stream = false; // hold streamed replies and send them whole (quick tunnels do not carry SSE)
    std::string cloudflared;       // the program to run
    std::string tunnel_config;     // its config file
};

// Header the gateway adds to what it forwards. It only ever removes rights, so it does no harm if a local program sends it.
inline constexpr const char* kRemoteHeader = "x-raminfer-remote";

// True if `presented` equals `key`; the time taken does not depend on where they differ.
bool api_key_equal(const std::string& presented, const std::string& key);
// The key in an "Authorization: Bearer <key>" value, or "" if it is something else.
std::string bearer_key(const std::string& authorization);

// Starts the gateway, then the tunnel. `server_port` is the local server's port and `server_key` its own key (or "").
// Returns "" or what went wrong. Everything runs on background threads until the process ends.
std::string start_share(const ShareOptions& opt, uint16_t server_port, const std::string& server_key);

// raminfer share [key | new-key] [--domain D] [--share-port N] [--api-key K] [--no-tunnel] [serve options]
int cmd_share(int argc, char** argv);

} // namespace winfer
