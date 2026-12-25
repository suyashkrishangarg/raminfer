# Use your model from anywhere

`raminfer share` puts the model running on your computer online, protected by an API key. Phones, laptops and apps anywhere can use it like the OpenAI API. No router settings are needed: the connection goes out through a free [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/).

The address works while `raminfer share` is running and the computer is awake.

## Try it (no account)

```
raminfer share
```

The first time, it creates your API key and downloads Cloudflare's `cloudflared` program (about 55 MB, checked by SHA-256). Then it prints an address like `https://some-random-words.trycloudflare.com`.

This is Cloudflare's test service (a "quick tunnel"), and it has limits:

- The address changes every time you start it, and there is no uptime guarantee.
- It does not support live streaming. raminfer sends streamed replies in one piece instead.
- A reply must be ready within about 2 minutes (see [Limits](#limits)).

For regular use, set up a fixed address.

## A fixed address on your own domain

You need a domain and a free Cloudflare account. The examples use `api.example.com`; put your own name there.

### 1. Move the domain's DNS to Cloudflare (once)

Your website can stay where it is hosted. Only the DNS records move.

1. Create a free account at <https://dash.cloudflare.com>, choose to add a domain, and enter `example.com`.
2. Cloudflare lists the DNS records it found. **Compare them with the records at your current DNS provider** and add any that are missing: `A`, `AAAA` and `CNAME` for the website, `MX` and `TXT` for email. A missing record takes that service offline after the move.
3. If your website's host manages its own HTTPS certificate, set its records to "DNS only" (grey cloud), so the site keeps working as before.
4. If DNSSEC is on at your registrar, turn it off first.
5. At your registrar (where you bought the domain), replace the nameservers with the two Cloudflare shows you.
6. Wait until Cloudflare marks the domain as active. This can take from minutes to a day.

### 2. Start sharing

```
raminfer share --domain api.example.com
```

The first time, your browser opens. Sign in to Cloudflare and pick `example.com`. raminfer then creates a tunnel and adds the DNS record for `api.example.com`. It never replaces a record that already exists.

From then on, the same command always gives the same address, `https://api.example.com`, with live streaming.

## Connect an app

| Setting | Value |
|---|---|
| Base URL | `https://api.example.com/v1` |
| API key | what `raminfer share key` prints |
| Model | any name; the model that is loaded answers |

```bash
curl https://api.example.com/v1/chat/completions \
  -H "Authorization: Bearer $RAMINFER_KEY" -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="https://api.example.com/v1", api_key="rk-...")
for part in client.chat.completions.create(model="raminfer", stream=True,
                                           messages=[{"role": "user", "content": "Hello!"}]):
    if part.choices:
        print(part.choices[0].delta.content or "", end="")
```

Anthropic-style clients can send the key as `x-api-key`.

## The API key

- `raminfer share key` shows it. `raminfer share new-key` makes a new one; restart `raminfer share` and the old one stops working.
- Everyone you give it to shares the same key, and so the same access. Give it only to people you trust.
- It is 256 random bits, stored in `%APPDATA%\raminfer\share_key` (Linux: `~/.config/raminfer/share_key`), and is never written to the log.

## What a remote caller can and cannot do

With the key: chat, completions, embeddings, speech to text, token counting, and the Anthropic and Ollama versions of these, on the model you loaded.

Never, even with the key: open the chat page, load or switch models, see your other models or files, download or delete anything, stop your replies, or continue a conversation held on your computer. Without the key only `/health` answers.

The server itself still listens on this computer only. The tunnel connects to a separate port (`--share-port`, default 8090) that enforces these rules.

Cloudflare handles the HTTPS connection, so prompts and replies pass through its servers in readable form.

## Limits

- **About 2 minutes for the first byte.** [Cloudflare gives up](https://developers.cloudflare.com/support/troubleshooting/http-status-codes/cloudflare-5xx-errors/error-524/) with error 524 when nothing has arrived after 125 seconds. With a fixed address, use `"stream": true` for long replies: raminfer sends keep-alive comments while a request waits. This covers the `/v1` chat endpoints, not the Ollama ones. Replies that are not streamed must finish in time, so lower `max_tokens` if needed.
- Requests up to 32 MB, and 32 connections at once.
- [Quick tunnels do not support server-sent events](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/do-more-with-tunnels/trycloudflare/).

## Other setups

- **Your own tunnel or proxy** (Tailscale, nginx, ...): `raminfer share --no-tunnel` starts only the protected port on `127.0.0.1:8090`.
- **Only your home network:** `raminfer serve --host 0.0.0.0 --api-key KEY`. The key can also come from the `RAMINFER_API_KEY` environment variable, which keeps it out of the list of running programs. This is plain HTTP, so do not open it to the internet.

## Problems

- **"cannot point ... at the tunnel":** the name already has a DNS record. Delete it in Cloudflare or pick another name.
- **The wrong domain was picked at sign-in:** delete `cert.pem` in the `.cloudflared` folder of your user folder, and the `tunnel-<name>.*` files in raminfer's settings folder, then start again.
- **Error 1033 or 530 in the browser:** `raminfer share` is not running, or the computer is asleep.
- **Error 524:** the reply took too long; see [Limits](#limits).

## Testing changes

`tests/test_share.py` checks all of this on `127.0.0.1`, without a tunnel.
