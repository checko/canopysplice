"""Same-origin gateway for the bundled Prism UI."""

import asyncio
import json
import os
import re
from collections.abc import Mapping
from contextlib import asynccontextmanager
from http.cookiejar import CookieJar, DefaultCookiePolicy

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .config import Settings
from .protocol import (
    UI_FIELDS,
    close_upstream,
    native_stream,
    responses_completion,
    responses_request,
    responses_stream,
    validate_messages,
)

LOCAL_HOST = re.compile(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?", re.IGNORECASE)
STATIC_PATH = re.compile(
    r"/(?:_app/(?:[\w-]+/)*[\w-][\w.-]*|favicon(?:-dark)?\.(?:ico|svg)|"
    r"(?:apple|pwa|maskable)-[\w-]+\.png|recommended-mcp/[\w-]+\.(?:png|ico)|"
    r"workbox-[\w-]+\.js|manifest\.webmanifest|index\.html|sw\.js|robots\.txt)\Z",
    re.ASCII,
)
SPA_PATH = re.compile(r"/chat/[A-Za-z0-9_-]+\Z")
MODEL_WATCH_KEEPALIVE_SECONDS = 15


class NoUpstreamCookies(DefaultCookiePolicy):
    def set_ok(self, cookie, request):
        return False


def error(status, message):
    return JSONResponse({"error": {"message": message, "type": "gateway_error"}}, status)


def capabilities(model):
    return {
        "input_modalities": ["text", "image"] if model.vision else ["text"],
        "output_modalities": ["text"],
    }


def create_app(
    settings: Settings,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    file_tokens: Mapping[str, str] | None = None,
    shutdown_event: asyncio.Event | None = None,
):
    file_tokens = file_tokens or {}
    if shutdown_event is None:
        shutdown_event = asyncio.Event()
    routes = {
        f"{name}/{model.id}": (backend, model)
        for name, backend in settings.backends.items()
        for model in backend.models
    }
    ui = settings.backends[settings.server.ui_backend]
    ui_root = ui.base_url.removesuffix("/v1")
    default = next(
        (key for key, (backend, model) in routes.items() if backend is ui and model.default),
        f"{settings.server.ui_backend}/{ui.models[0].id}",
    )

    def credentials(backend):
        if not backend.api_key_env:
            return {}
        token = os.environ.get(backend.api_key_env, file_tokens.get(backend.api_key_env))
        if not token or not token.isascii() or any(not 33 <= ord(c) <= 126 for c in token):
            raise ValueError("Backend credential missing or invalid")
        return {"Authorization": f"Bearer {token}"}

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(
            transport=transport,
            trust_env=False,
            cookies=CookieJar(policy=NoUpstreamCookies()),
            follow_redirects=False,
            timeout=httpx.Timeout(settings.server.timeout_seconds, connect=10),
        ) as client:
            app.state.upstream = client
            yield

    app = FastAPI(
        lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False
    )

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        hosts = request.headers.getlist("host")
        if len(hosts) != 1 or not LOCAL_HOST.fullmatch(hosts[0]):
            return error(400, "Invalid local Host")
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origins = request.headers.getlist("origin")
            if origins and origins != [f"{request.url.scheme}://{hosts[0]}"]:
                return error(403, "Cross-origin request denied")
            if (
                request.headers.get("content-type", "").split(";")[0].strip().lower()
                != "application/json"
            ):
                return error(415, "Expected application/json")
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [
                {
                    "id": key,
                    "object": "model",
                    "created": 0,
                    "owned_by": key.split("/")[0],
                    "aliases": [],
                    "tags": [],
                    "status": {"value": "loaded", "args": []},
                    "architecture": capabilities(model),
                }
                for key, (_, model) in routes.items()
            ],
            "models": [
                {
                    "name": key,
                    "model": key,
                    "type": "model",
                    "description": "",
                    "tags": [],
                    "capabilities": ["completion", "multimodal"]
                    if model.vision
                    else ["completion"],
                }
                for key, (_, model) in routes.items()
            ],
        }

    @app.get("/models/sse")
    async def model_watcher():
        # Prism retries on EOF. The catalog is static, so keep the watcher connected
        # without inventing status events or contacting a backend.
        async def events():
            yield b": connected\n\n"
            while not shutdown_event.is_set():
                try:
                    await asyncio.wait_for(shutdown_event.wait(), MODEL_WATCH_KEEPALIVE_SECONDS)
                except TimeoutError:
                    yield b": keepalive\n\n"

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @app.get("/props")
    async def props(request: Request, model: str | None = None):
        key = default if model is None else model
        route = routes.get(key)
        if route is None:
            return error(404, "Unknown model")
        backend, selected = route
        info = {}
        if backend is ui:
            try:
                response = await request.app.state.upstream.get(
                    f"{ui_root}/props",
                    headers=credentials(ui),
                    params={"model": selected.upstream, "autoload": "false"}
                    if selected.upstream
                    else {"autoload": "false"},
                )
                response.raise_for_status()
                upstream = response.json()
                info = {
                    field: upstream[field]
                    for field in (
                        "default_generation_settings",
                        "build_info",
                        "total_slots",
                        "chat_template_caps",
                    )
                    if field in upstream
                }
            except (httpx.HTTPError, ValueError, TypeError):
                return error(502, "Unable to read local model properties")
        return {
            **info,
            "role": "router",
            "model_alias": key,
            "model_path": key,
            "modalities": {"vision": selected.vision, "video": False, "audio": False},
            "cors_proxy_enabled": False,
            "endpoint_slots": False,
            "endpoint_props": False,
        }

    @app.post("/v1/streams/lookup")
    async def stream_lookup():
        # Generation is tied to its HTTP request; reconnect/session storage is not supported.
        return []

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        try:
            body = await request.json()
        except (ValueError, RecursionError):
            return error(400, "Invalid JSON")
        if not isinstance(body, dict):
            return error(400, "Expected a JSON object")
        key = body.get("model", default)
        if not isinstance(key, str) or key not in routes:
            return error(404, "Unknown model")
        backend, model = routes[key]
        if (
            not isinstance(body.get("messages"), list)
            or type(body.get("stream", False)) is not bool
        ):
            return error(400, "Expected a messages array and boolean stream flag")
        body = dict(body)
        if model.upstream is None:
            body.pop("model", None)
        else:
            body["model"] = model.upstream
        streaming = body.get("stream", False)
        options = body.get("stream_options")
        adapted = backend.api == "responses"
        try:
            validate_messages(body["messages"], model.vision)
            if adapted:
                outbound = responses_request(body)
            elif backend is not ui:
                outbound = {k: v for k, v in body.items() if k not in UI_FIELDS}
                if outbound.get("max_tokens") == -1:
                    del outbound["max_tokens"]
            else:
                outbound = body
            encoded = json.dumps(outbound, ensure_ascii=True, allow_nan=False)
        except (ValueError, TypeError, RecursionError) as exc:
            return error(400, str(exc))
        try:
            headers = credentials(backend)
        except ValueError:
            return error(503, "Backend credential missing or invalid")

        response = None
        handed_off = False
        try:
            client = request.app.state.upstream
            upstream_request = client.build_request(
                "POST",
                backend.api_url("responses" if adapted else "chat/completions"),
                content=encoded,
                headers={
                    **headers,
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream" if streaming else "application/json",
                },
            )
            response = await client.send(upstream_request, stream=True)
            if not response.is_success:
                status = (
                    response.status_code if response.status_code in (400, 413, 422, 429) else 502
                )
                return error(status, f"Backend returned HTTP {response.status_code}")
            if streaming:
                if (
                    response.headers.get("content-type", "").split(";")[0].strip()
                    != "text/event-stream"
                ):
                    return error(502, "Backend did not return an event stream")
                events = (
                    responses_stream(
                        response,
                        key,
                        isinstance(options, dict) and options.get("include_usage") is True,
                    )
                    if adapted
                    else native_stream(response, key)
                )

                async def forward():
                    try:
                        async for event in events:
                            yield event
                    finally:
                        await close_upstream(response)

                handed_off = True
                return StreamingResponse(
                    forward(),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
                )
            await response.aread()
            payload = response.json()
            # Responses includes an explicit null error on successful completions.
            if not isinstance(payload, dict) or (
                payload.get("error") is not None if adapted else "error" in payload
            ):
                return error(502, "Backend returned an invalid completion")
            return JSONResponse(
                responses_completion(payload, key) if adapted else {**payload, "model": key}
            )
        except httpx.TimeoutException:
            return error(504, "Backend timed out")
        except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
            return error(502, "Backend request failed")
        finally:
            if response is not None and not handed_off:
                await close_upstream(response)

    @app.api_route("/{path:path}", methods=["GET", "HEAD"])
    async def static(request: Request, path: str):
        path = f"/{path}"
        spa = SPA_PATH.fullmatch(path)
        if path != "/" and not spa and not STATIC_PATH.fullmatch(path):
            return error(404, "Not found")
        try:
            upstream = await request.app.state.upstream.request(
                request.method,
                f"{ui_root}{'/' if spa else path}",
                headers={"Accept-Encoding": "gzip", **credentials(ui)},
            )
        except (httpx.HTTPError, ValueError):
            return error(502, "Unable to read local UI")
        if upstream.status_code >= 300:
            return error(404 if upstream.status_code == 404 else 502, "Unable to read local UI")
        content = upstream.content
        if spa:
            content = content.replace(b"<head>", b'<head><base href="/">', 1)
        return Response(
            content,
            upstream.status_code,
            media_type=upstream.headers.get("content-type", "application/octet-stream"),
        )

    return app
