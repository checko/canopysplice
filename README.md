# CanopySplice

**One model picker, local or remote.**

CanopySplice is a companion gateway for the [Bonsai Demo](https://github.com/PrismML-Eng/Bonsai-demo) web UI. It serves the existing UI and combines model catalogs from configured backends. The gateway loads no models and uses no GPU memory for inference; the selected backend runs the model.

```text
Browser -> CanopySplice (127.0.0.1:18180)
             |-- Existing Bonsai server (UI and local inference, port 18080)
             |-- Configured Chat Completions backends
             `-- Configured Responses backends
```

## Quick start

1. Start Bonsai Demo with its built-in web UI on `127.0.0.1:18080`, or use an already-running instance.
2. Install Python 3.11+ and [uv](https://docs.astral.sh/uv/), then run:

   ```sh
   git clone https://github.com/checko/canopysplice.git
   cd canopysplice
   uv sync --locked
   uv run --locked python -m canopysplice --config canopysplice.example.toml
   ```

3. Open <http://127.0.0.1:18180/> and choose a model next to the Send button. The direct Bonsai URL on port `18080` is unchanged. Keep Bonsai running as it supplies the UI, even when you select a remote model.
4. Press **Ctrl+C** in the gateway terminal to stop CanopySplice. This does not stop Bonsai or any remote server.

## Backends and privacy

Copy `canopysplice.example.toml` to `canopysplice.toml` before adding private endpoints. The latter is ignored by Git. Run `uv run --locked python -m canopysplice` to use it, and restart the gateway after edits.

- Use `api = "chat"` for `/v1/chat/completions` or `api = "responses"` for `/v1/responses`. The example shows a Responses backend.
- Models are listed from the TOML allowlist, not discovered automatically. Each appears as `<backend>/<id>`; `upstream` is the exact model name sent to the provider.
- Use `api_key_env` to name a server-side token. Keep its value in `.env` or the process environment, not in TOML or the browser. See [backend tokens](#backend-tokens).
- Set `base_url` to the HTTP or HTTPS API URL reachable from the gateway. Prefer HTTPS, especially when sending API keys. SSH forwarding is optional.
- Set `vision = true` only for models that accept images. The gateway accepts inline base64 images, not external image URLs, video, or audio. A text-only model rejects images rather than silently dropping them.

When you select a remote model, prompts and supported attachments are sent to that backend. This gateway binds to loopback and has no user authentication. Use it only on a trusted local host.

### Backend tokens

For a backend that needs Bearer authentication, set `api_key_env = "CANOPYSPLICE_REMOTE_KEY"` in its TOML section. Create `.env` beside that TOML file with an editor, using `.env.example` as the template. On Linux/macOS, if `.env` does not already exist, `(umask 077; touch .env)` creates it with owner-only permissions before you enter any secrets. `.env` is Git-ignored but stores tokens in plaintext; never commit it or your private deployment TOML.

The normal command, `uv run --locked python -m canopysplice`, reads `.env` beside `canopysplice.toml` at startup. If you pass `--config PATH`, the default `.env` is next to that TOML file, even when launching from another directory. A missing default `.env` is fine. To use a different file, pass `--env-file PATH` **after** `python -m canopysplice`. A relative override path is resolved from the current working directory. The override replaces the default; a missing or unreadable explicit file is a startup error.

Use UTF-8 `NAME=value` assignments; quotes and comments are supported, but variable references are not expanded and the file is not executed. Only names configured via `api_key_env` are used, and nothing is exported to the process environment. An existing process environment value takes priority, even if empty or invalid. Missing or invalid tokens still prevent authenticated requests from reaching their backend. File edits take effect the next time the gateway starts.

## Connect directly to a remote endpoint

CanopySplice uses the configured URL regardless of whether it points to a LAN, Tailscale, or internet endpoint. Set `base_url` to the API URL your backend provides (without credentials, a query string, or a fragment). No transport flag is needed. Remove any `allow_http` or `allow_tailnet_http` settings from older local configs.

```toml
[backends.private_model]
base_url = "http://inference.example:8080/v1" # Replace with your model server's URL.
api = "chat"
models = [{ id = "my-model", upstream = "exact-upstream-model-id" }]
```

`api_key_env` works with either scheme. Plain HTTP does not encrypt prompts, attachments, or API keys, or protect them from tampering in transit. Prefer HTTPS; use HTTP only over a trusted network path or encrypted tunnel. CanopySplice does not probe backends at startup or when listing models. It connects to the selected model API when you send an inference request. No SSH setup is required for a directly reachable endpoint.

## Connect an HTTP-only backend over SSH

**SSH owns the port mapping, not CanopySplice.** In this example, `ssh` listens on `127.0.0.1:19090` on the gateway machine and forwards connections through `you@inference.example` to port `8080` on the SSH host. CanopySplice only sees the local end of the tunnel, so `base_url` starts with `127.0.0.1` even though inference runs elsewhere. SSH encrypts the traffic between the gateway machine and the SSH host.

On the machine running CanopySplice, start the tunnel and leave it running:

```sh
ssh -NT -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:19090:127.0.0.1:8080 you@inference.example
```

The first `127.0.0.1` is local to the gateway; the second is relative to the SSH host. If the model server listens only on a different interface, replace the second address with one reachable from the SSH host. Use a different local port for each tunnel.

From another terminal, check the forward (`/v1/models` assumes an OpenAI-compatible catalog):

```sh
curl --noproxy '*' --fail --show-error http://127.0.0.1:19090/v1/models
```

Add this to your ignored `canopysplice.toml`, substituting the exact upstream model ID, then restart CanopySplice and refresh the picker:

```toml
[backends.remote]
base_url = "http://127.0.0.1:19090/v1"
api = "chat"
models = [{ id = "my-model", upstream = "exact-upstream-model-id" }]
```

On Linux with a systemd user session, you can run the tunnel as a separate transient service **instead of** the foreground SSH command. This assumes SSH key authentication and an already trusted host key:

```sh
systemd-run --user --unit=canopysplice-remote --collect \
  ssh -nNT -o BatchMode=yes -o StrictHostKeyChecking=yes \
  -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -L 127.0.0.1:19090:127.0.0.1:8080 you@inference.example

systemctl --user cat canopysplice-remote.service
```

The service definition shows the actual `-L` mapping. A transient service does not start automatically after reboot. If the tunnel stops, that backend is unreachable even if its model still appears in the picker.

## Troubleshooting

- **The page will not load:** Verify Bonsai is already serving its UI on port `18080`, and that another gateway process is not occupying port `18180`.
- **A model appears but does not respond:** The picker lists configured models, not live readiness. Check the backend URL, API type, exact model ID, and token if applicable.
- **“Responses adapter supports single-choice text and image chat only”:** The bundled UI may attach Browser tools even to an ordinary message. For a Responses model, open **+ → Tools → Browser** and disable the Browser group so it shows `0/2`, then retry. CanopySplice does not silently drop tool requests.

## Scope and tests

The Responses adapter handles single-choice chat (streaming and non-streaming), not tool calls. The gateway does not manage model loading, proxy MCP endpoints, or resume interrupted streams. The catalog shows configured models, not a live readiness check. The bundled UI's read-only `GET /models/sse` watcher receives SSE keepalive comments only; it does not query backends or report model status changes.

```sh
uv run --locked pytest -q
uv run --locked ruff check .
```

CanopySplice is an independent project, not an official PrismML product.
