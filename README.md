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

3. Open <http://127.0.0.1:18180/>. The direct Bonsai URL on port `18080` is unchanged.

## Backends and privacy

Copy `canopysplice.example.toml` to `canopysplice.toml` before adding private endpoints. The latter is ignored by Git. Run `uv run --locked python -m canopysplice` to use it, and restart the gateway after edits.

- Use `api = "chat"` for `/v1/chat/completions` or `api = "responses"` for `/v1/responses`. The example shows a Responses backend.
- Models are listed from the TOML allowlist, not discovered automatically. Each appears as `<backend>/<id>`; `upstream` is the exact model name sent to the provider.
- Use `api_key_env` to name a server-side environment variable. Set it before launching the gateway; do not put its value in TOML or the browser.
- Remote backends require HTTPS. For an HTTP-only service, you can forward its port to a local loopback address over SSH and point `base_url` at the forwarded port (for example, `http://127.0.0.1:19090/v1`).
- Set `vision = true` only for models that accept images. The gateway accepts inline base64 images, not external image URLs, video, or audio. A text-only model rejects images rather than silently dropping them.

When you select a remote model, prompts and supported attachments are sent to that backend. This gateway binds to loopback and has no user authentication. Use it only on a trusted local host.

## Scope and tests

The Responses adapter handles single-choice chat (streaming and non-streaming), not tool calls. The gateway does not manage model loading, proxy MCP endpoints, or resume interrupted streams. The catalog shows configured models, not a live readiness check.

```sh
uv run --locked pytest -q
uv run --locked ruff check .
```

CanopySplice is an independent project, not an official PrismML product.
