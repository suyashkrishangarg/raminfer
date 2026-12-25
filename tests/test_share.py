#!/usr/bin/env python3
"""Tests `raminfer share` and `serve --api-key` on this computer only (no tunnel, nothing leaves 127.0.0.1).

  python tests/test_share.py <raminfer exe> <model> [--other MODEL] [--fake-cloudflared EXE] [--threads N]

--other: a second model file, to check that a remote caller cannot load it. Settings go to a temporary folder.
"""
import argparse, json, os, re, shutil, socket, subprocess, sys, tempfile, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("exe"); ap.add_argument("model")
ap.add_argument("--other"); ap.add_argument("--fake-cloudflared"); ap.add_argument("--threads", default="4")
A = ap.parse_args()
A.exe, A.model = os.path.abspath(A.exe), os.path.abspath(A.model)

tmp = tempfile.mkdtemp(prefix="raminfer_share_")
env = dict(os.environ, APPDATA=tmp, XDG_CONFIG_HOME=tmp, HOME=tmp, USERPROFILE=tmp, FAKE_CF_LOG=os.path.join(tmp, "cf.log"))
env.pop("RAMINFER_API_KEY", None)
failed = 0

def check(ok, what):
    global failed
    print(("  ok    " if ok else "  FAIL  ") + what, flush=True)
    failed += not ok

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]

def raw(port, data, timeout=120, times=None):
    """Sends bytes, returns everything received."""
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
        s.sendall(data); out = b""
        while True:
            try: d = s.recv(65536)
            except ConnectionResetError: break
            if not d: break
            if times is not None: times.append(time.time())
            out += d
    return out

def req(port, method, path, body=None, key=None, headers=(), **kw):
    h = [f"{method} {path} HTTP/1.1", "Host: x"] + list(headers)
    if key: h.append("Authorization: Bearer " + key)
    b = b"" if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
    if body is not None: h += ["Content-Type: application/json"] * (not any("Content-Type" in x for x in h)) + [f"Content-Length: {len(b)}"]
    out = raw(port, "\r\n".join(h).encode() + b"\r\n\r\n" + b, **kw)
    head, _, data = out.partition(b"\r\n\r\n")
    return (int(head.split()[1]) if head else 0), head.decode("latin1"), data

class Server:
    def __init__(self, *args, extra_env=None, wait=True):
        self.port, self.share = free_port(), free_port()
        cmd = [A.exe, args[0], "-m", A.model, "--port", str(self.port), "--gpu", "off", "-t", A.threads, "--ctx", "2048", *args[1:]]
        if args[0] == "share": cmd += ["--share-port", str(self.share)]
        self.log = open(os.path.join(tmp, f"log{self.port}.txt"), "w+", encoding="utf-8", errors="replace")
        self.p = subprocess.Popen(cmd, env=dict(env, **(extra_env or {})), stdout=self.log, stderr=self.log, stdin=subprocess.DEVNULL)
        if wait:
            port = self.share if args[0] == "share" else self.port
            for _ in range(240):
                try:
                    if req(port, "GET", "/health")[0] == 200: return
                except OSError: pass
                if self.p.poll() is not None: break
                time.sleep(0.5)
            sys.exit("the server did not start:\n" + self.text())
    def text(self):
        self.log.flush()
        with open(self.log.name, encoding="utf-8", errors="replace") as f: return f.read()
    def wait_text(self, s, sec=30):
        for _ in range(sec * 5):
            if s in self.text(): return True
            time.sleep(0.2)
        return False
    def stop(self):
        self.p.kill(); self.p.wait(); self.log.close()
    def __enter__(self): return self
    def __exit__(self, *a): self.stop()

def cli(*args, **kw):
    return subprocess.run([A.exe, *args], env=env, capture_output=True, text=True, timeout=120, **kw)

def chat(n=8, **kw):
    return dict({"messages": [{"role": "user", "content": "What is the capital of France? One word."}], "max_tokens": n,
                 "temperature": 0, "reasoning_effort": "none"}, **kw)

try:
    print("key commands")
    k1 = cli("share", "key").stdout.strip()
    check(re.fullmatch(r"rk-[0-9a-f]{64}", k1) is not None, "a key is made on first use")
    check(cli("share", "key").stdout.strip() == k1, "the key is kept")
    KEY = cli("share", "new-key").stdout.strip()
    check(KEY != k1 and cli("share", "key").stdout.strip() == KEY, "new-key replaces it")
    if os.name != "nt":
        check(os.stat(os.path.join(tmp, "raminfer", "share_key")).st_mode & 0o077 == 0, "only the user can read the key file")
    for bad in (["--domain", "nodot"], ["--domain", "a..b"], ["--domain", "x.com --url"], ["--api-key", "short"], ["--host", "0.0.0.0"]):
        check(cli("share", *bad).returncode != 0, "refused: share " + " ".join(bad))

    print("gateway")
    with Server("share", "--no-tunnel") as s:
        g, l = s.share, s.port
        check(req(g, "GET", "/health")[0] == 200, "/health needs no key")
        for name, key in (("no key", None), ("wrong key", "rk-" + "0" * 64), ("old key", k1), ("key cut short", KEY[:-1]), ("key plus one", KEY + "0")):
            check(req(g, "GET", "/v1/models", key=key)[0] == 401, name + " -> 401")
            check(req(g, "POST", "/v1/chat/completions", chat(), key=key)[0] == 401, name + " on chat -> 401")
        check(req(g, "GET", "/raminfer/downloads")[0] == 401, "a blocked endpoint without a key says 401 too")
        check(req(g, "POST", "/v1/chat/completions", None, None, ["Content-Length: 999999"], timeout=10)[0] == 401,
              "without a key the body is not waited for")
        c, h, d = req(g, "GET", "/v1/models", key=KEY)
        check(c == 200 and len(json.loads(d)["data"]) == 1, "the right key lists the loaded model only")
        check(req(g, "GET", "/v1/models", headers=["X-Api-Key: " + KEY])[0] == 200, "x-api-key works")
        check(req(g, "GET", "/v1/models", headers=["authorization: bearer  " + KEY])[0] == 200, "the header names' case does not matter")
        check(req(g, "OPTIONS", "/v1/chat/completions")[0] == 204, "browser preflight works without a key")
        blocked = [("GET", "/"), ("GET", "/lite"), ("GET", "/props"), ("GET", "/slots"), ("POST", "/slots/0?action=save"),
                   ("DELETE", "/v1/stream"), ("GET", "/raminfer/downloads"), ("POST", "/raminfer/load"), ("GET", "/raminfer/models"),
                   ("GET", "/raminfer/hf?p=/api/whoami-v2"), ("POST", "/v1/chat/completions/control"), ("POST", "/apply-template"),
                   ("GET", "/tools"), ("GET", "/cors-proxy"), ("POST", "/api/pull"), ("DELETE", "/api/delete"),
                   ("GET", "/v1/models/../../props"), ("GET", "//props"), ("GET", "/%70rops"), ("PUT", "/v1/models"),
                   ("GET", "/v1/chat/completions"), ("GET", "http://x/props")]
        for m, p in blocked:
            check(req(g, m, p, {} if m == "POST" else None, key=KEY)[0] == 403, f"blocked: {m} {p}")

        c, h, d = req(g, "POST", "/v1/chat/completions", chat(), key=KEY)
        r = json.loads(d)
        check(c == 200 and "Paris" in r["choices"][0]["message"]["content"], "chat answers")
        check(re.fullmatch(r"chatcmpl-[0-9A-Za-z]{32}", r["id"]) is not None, "reply ids are random")
        model = r["model"]
        b = json.dumps(chat()).encode()
        ch = b"".join(b"%x\r\n%s\r\n" % (len(b[i:i + 50]), b[i:i + 50]) for i in range(0, len(b), 50)) + b"0\r\n\r\n"
        hd = f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {KEY}\r\nContent-Type: application/json\r\n".encode()
        check(b"Paris" in raw(g, hd + b"Transfer-Encoding: chunked\r\n\r\n" + ch), "a chunked request body works")
        for name, extra in (("two lengths", b"Content-Length: 3\r\nTransfer-Encoding: chunked\r\n"),
                            ("two Content-Lengths", b"Content-Length: 3\r\nContent-Length: 4\r\n"), ("bad length", b"Content-Length: -1\r\n")):
            check(b" 400 " in raw(g, hd + extra + b"\r\n")[:20], name + " -> 400")
        check(req(g, "POST", "/v1/chat/completions", None, KEY, ["Content-Length: 99999999"])[0] == 413, "a huge body -> 413")
        check(req(g, "POST", "/v1/chat/completions", b"[" * 200000, KEY)[0] == 400, "deeply nested JSON -> 400, no crash")

        t = []
        c, h, d = req(g, "POST", "/v1/chat/completions", chat(60, stream=True, messages=[{"role": "user", "content": "Count from 1 to 30."}]), KEY, times=t)
        check(c == 200 and "text/event-stream" in h and d.rstrip().endswith(b"data: [DONE]") and d.count(b"data: ") > 5, "streaming works")
        check(len(t) > 5 and t[-1] - t[0] > 0.1, f"the stream arrives bit by bit ({len(t)} parts over {t[-1] - t[0]:.2f} s)")
        c, h, d = req(g, "POST", "/v1/messages", {"model": "m", "max_tokens": 8, "stream": True, "messages": chat()["messages"]}, headers=["x-api-key: " + KEY])
        check(c == 200 and b"message_stop" in d, "Anthropic streaming works")
        c, h, d = req(g, "POST", "/api/chat", {"model": "m", "messages": chat()["messages"], "think": False, "options": {"num_predict": 8}}, KEY)
        check(c == 200 and b'"done":true' in d, "Ollama streaming works")
        for p, body in (("/v1/completions", {"prompt": "1 2 3", "max_tokens": 4}), ("/tokenize", {"content": "hi"}),
                        ("/v1/embeddings", {"input": "hi"}), ("/api/show", {}), ("/v1/messages/count_tokens", {"messages": chat()["messages"]})):
            check(req(g, "POST", p, body, KEY)[0] == 200, "works: " + p)

        print("models and conversations")
        names = ["/etc/passwd", "no-such-model"]
        if A.other: names += [os.path.abspath(A.other), os.path.basename(A.other)]
        for n in names:
            for p, body in (("/v1/chat/completions", chat(2, model=n)), ("/v1/embeddings", {"input": "hi", "model": n}),
                            ("/api/chat", {"model": n, "stream": False, "messages": chat()["messages"], "options": {"num_predict": 2}})):
                req(g, "POST", p, body, KEY)
                now = json.loads(req(g, "GET", "/v1/models", key=KEY)[2])["data"][0]["id"]
                check(now == model and "switching model" not in s.text(), f"{p} with \"model\": {os.path.basename(n)} keeps the loaded model")
        c, h, d = req(l, "POST", "/v1/responses", {"input": "My secret word is zebra.", "max_output_tokens": 4})
        rid = json.loads(d)["id"]
        check(re.fullmatch(r"resp_[0-9a-f]{32}", rid) is not None, "conversation ids cannot be guessed")
        check(req(g, "POST", "/v1/responses", {"input": "hi", "previous_response_id": "resp_1"}, KEY)[0] == 400, "a guessed id finds nothing")
        check(req(g, "POST", "/v1/responses", {"input": "What is my word?", "previous_response_id": rid}, KEY)[0] == 400,
              "a local conversation is not readable remotely even with its id")
        c, h, d = req(g, "POST", "/v1/responses", {"input": "Hi", "max_output_tokens": 4}, KEY)
        check(req(g, "POST", "/v1/responses", {"input": "again", "max_output_tokens": 4, "previous_response_id": json.loads(d)["id"]}, KEY)[0] == 200,
              "a remote conversation can be continued")

        print("connections")
        long = chat(1500, messages=[{"role": "user", "content": "Write a very long story."}])
        b = json.dumps(long).encode()
        with socket.create_connection(("127.0.0.1", g)) as x:
            x.sendall(hd + b"Content-Length: %d\r\n\r\n" % len(b) + b); time.sleep(3)
            busy = b'"is_processing":true' in req(l, "GET", "/slots")[2]
        idle = False
        for _ in range(20):
            time.sleep(0.5)
            if b'"is_processing":false' in req(l, "GET", "/slots")[2]: idle = True; break
        check(busy and idle, "generation stops when the remote caller goes away")
        conns = [socket.create_connection(("127.0.0.1", g)) for _ in range(32)]
        time.sleep(0.5)
        check(req(g, "GET", "/health")[0] == 503, "the 33rd connection is turned away")
        t0 = time.time(); conns[0].settimeout(30)
        check(conns[0].recv(10) == b"" and 5 < time.time() - t0 < 25, "a silent connection is closed")
        for x in conns: x.close()
        time.sleep(0.5)
        check(req(g, "GET", "/health")[0] == 200, "and there is room again")
        check(req(l, "GET", "/props")[0] == 200 and req(l, "GET", "/v1/models")[0] == 200, "the local server still needs no key")
        check(KEY not in s.text(), "the key is not written to the log")

    print("replies in one piece (quick tunnels)")
    with Server("share", "--no-tunnel", "--buffer-stream", "--api-key", "my-own-key-0123456789") as s:
        check(req(s.share, "GET", "/v1/models", key=KEY)[0] == 401, "--api-key replaces the saved key")
        c, h, d = req(s.share, "POST", "/v1/chat/completions", chat(20, stream=True), "my-own-key-0123456789")
        check(c == 200 and f"Content-Length: {len(d)}" in h and d.rstrip().endswith(b"data: [DONE]"), "a stream is sent whole, with its length")

    print("a long wait")
    with Server("share", "--no-tunnel", "--parallel", "1") as s: # one reply at a time: the second request queues
        b = json.dumps(chat(2000, stream=True, messages=[{"role": "user", "content": "Write a very long story."}])).encode()
        first = socket.create_connection(("127.0.0.1", s.port))
        first.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(b) + b)
        time.sleep(1)
        out = {}
        def queued(name, body): out[name] = req(s.share, "POST", "/v1/chat/completions", body, KEY)
        th = [threading.Thread(target=queued, args=x) for x in (("ok", chat(stream=True)), ("bad", chat(stream=True, messages=[])))]
        for x in th: x.start()
        time.sleep(20); first.close()
        for x in th: x.join()
        c, h, d = out["ok"]
        check(c == 200 and d.startswith(b": keep-alive\n\n") and b"Paris" in d and d.rstrip().endswith(b"[DONE]") and b"HTTP/1.1" not in d,
              "a queued stream gets keep-alive comments, then the reply")
        c, h, d = out["bad"]
        check(c == 200 and b'data: {"error"' in d and b"HTTP/1.1" not in d, "an error after that arrives as an event")

    if shutil.which("ffmpeg"):
        print("audio files")
        def audio(name, data):
            body = (b'--B\r\nContent-Disposition: form-data; name="file"; filename="x"\r\n\r\n' + data + b"\r\n--B--\r\n")
            c, h, d = req(s.port, "POST", "/v1/audio/transcriptions", body, headers=["Content-Type: multipart/form-data; boundary=B"])
            return c, d
        with Server("serve", "--asr", "off") as s: # decoding comes first: 400 = refused, 503 = decoded, no speech model
            wav = os.path.join(tmp, "a.wav"); mp3 = os.path.join(tmp, "a.mp3")
            for f in (wav, mp3):
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=d=1", f], check=True)
            check(audio("mp3", open(mp3, "rb").read())[0] == 503, "mp3 is decoded")
            u = wav.replace("\\", "/")
            check(audio("m3u8", f"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\nfile:{u}\n#EXT-X-ENDLIST\n".encode())[0] == 400, "an HLS playlist is refused")
            check(audio("concat", f"ffconcat version 1.0\nfile '{u}'\n".encode())[0] == 400, "a concat list is refused")

    print("serve --api-key")
    with Server("serve", "--api-key", "lan-key") as s:
        check(req(s.port, "GET", "/v1/models")[0] == 401 and req(s.port, "GET", "/props")[0] == 401, "no key -> 401")
        check(req(s.port, "POST", "/v1/chat/completions", chat(), key="nope")[0] == 401, "wrong key -> 401")
        check(req(s.port, "POST", "/v1/chat/completions", chat(), key="lan-key")[0] == 200, "right key -> 200")
        check(req(s.port, "GET", "/", headers=["Accept-Encoding: gzip"])[0] == 200, "the chat page loads (it asks for the key)")

    if A.fake_cloudflared:
        fake = os.path.abspath(A.fake_cloudflared)
        calls = lambda: open(env["FAKE_CF_LOG"]).read().splitlines()
        def alive(pid):
            if os.name == "nt": return str(pid) in subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
            try: os.kill(pid, 0); return True
            except OSError: return False
        print("tunnel program (stand-in, no network)")
        with Server("share", "--cloudflared", fake) as s:
            check(s.wait_text("https://some-test-words.trycloudflare.com/v1"), "the quick address is shown")
            pid = int(calls()[-1].split()[0])
            check(alive(pid), "the tunnel program runs")
        time.sleep(1.5)
        check(not alive(pid), "it ends when raminfer is killed")
        with Server("share", "--cloudflared", fake, extra_env={"FAKE_CF_CRASH": "1"}) as s:
            n = len(calls()); time.sleep(5)
            check(len(calls()) > n and "the tunnel stopped" in s.text(), "a tunnel that stops is started again")
        open(env["FAKE_CF_LOG"], "w").close()
        for turn in (1, 2):
            with Server("share", "--cloudflared", fake, "--domain", "API.example.com") as s:
                check(s.wait_text("https://api.example.com/v1"), f"fixed address, run {turn}")
        seen = [c.split(" ", 1)[1] for c in calls()]
        check([sum(k in c for c in seen) for k in ("tunnel login", "tunnel create", "route dns", " run")] == [1, 1, 1, 2],
              "sign-in, tunnel and DNS are set up once and reused")
        check(not any("overwrite" in c for c in seen), "existing DNS records are never overwritten")
        r = cli("share", "-m", A.model, "--cloudflared", fake, "--domain", "taken.example.com")
        check(r.returncode != 0 and "already has a DNS record" in r.stderr, "a name that is taken gives a clear error")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("\nALL SHARE TESTS PASSED" if not failed else f"\n{failed} FAILED")
sys.exit(bool(failed))
