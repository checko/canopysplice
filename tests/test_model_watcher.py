import asyncio
import http.client
import os
import signal
import socket
import subprocess
import sys
import time

import pytest


def test_model_watcher_sends_sse_without_contacting_upstream(gateway, monkeypatch):
    monkeypatch.setattr("canopysplice.app.MODEL_WATCH_KEEPALIVE_SECONDS", 0.02)
    client, calls, _ = gateway

    async def check():
        incoming = asyncio.Queue()
        incoming.put_nowait({"type": "http.request"})
        outgoing = asyncio.Queue()
        scope = {
            "type": "http",
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/models/sse",
            "headers": [
                (b"host", b"localhost:18180"),
                (b"origin", b"https://other.example"),
            ],
            "query_string": b"",
        }
        task = asyncio.create_task(client.app(scope, incoming.get, outgoing.put))
        try:
            start = await asyncio.wait_for(outgoing.get(), timeout=1)
            assert start["status"] == 200
            headers = dict(start["headers"])
            assert headers[b"content-type"].startswith(b"text/event-stream")
            assert headers[b"cache-control"] == b"no-store"
            assert headers[b"x-accel-buffering"] == b"no"
            assert b"access-control-allow-origin" not in headers
            first = await asyncio.wait_for(outgoing.get(), timeout=1)
            assert first["body"] == b": connected\n\n"
            assert first["more_body"]
            keepalive = await asyncio.wait_for(outgoing.get(), timeout=1)
            assert keepalive["body"] == b": keepalive\n\n"
            assert keepalive["more_body"]
        finally:
            incoming.put_nowait({"type": "http.disconnect"})
            await asyncio.wait_for(task, timeout=1)

    asyncio.run(check())
    assert client.get("/models/sse", headers={"Host": "other.example"}).status_code == 400
    assert not calls


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX SIGINT delivery")
def test_cli_shuts_down_with_connected_model_watcher(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = tmp_path / "watcher.toml"
    config.write_text(
        f"""
[server]
port = {port}
ui_backend = "local"

[backends.local]
base_url = "http://127.0.0.1:18080"
models = [{{id = "bonsai"}}]
""",
        encoding="utf-8",
    )
    log = tmp_path / "gateway.log"
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    with (
        log.open("wb") as output,
        subprocess.Popen(
            [sys.executable, "-m", "canopysplice", "--config", str(config)],
            stdout=output,
            stderr=subprocess.STDOUT,
        ) as process,
    ):
        try:
            deadline = time.monotonic() + 5
            while True:
                try:
                    connection.request("GET", "/models/sse")
                    break
                except ConnectionRefusedError:
                    connection.close()
                    assert process.poll() is None, log.read_text()
                    assert time.monotonic() < deadline, log.read_text()
                    time.sleep(0.02)
            with connection.getresponse() as response:
                assert response.status == 200
                assert response.readline() == b": connected\n"
                assert response.readline() == b"\n"
                process.send_signal(signal.SIGINT)
                assert response.read() == b""
                assert process.wait(timeout=3) in (0, -signal.SIGINT)
            assert "Application shutdown complete" in log.read_text()
        finally:
            connection.close()
            if process.poll() is None:
                process.kill()
