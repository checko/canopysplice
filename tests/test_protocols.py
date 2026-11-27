import json

import httpx
import pytest

PATH = "/v1/chat/completions"


def request(model="remote/text", content="Hi", **kwargs):
    return {"model": model, "messages": [{"role": "user", "content": content}], **kwargs}


def sse(*events):
    body = "".join(
        f"data: {json.dumps(event) if isinstance(event, dict) else event}\r\n\r\n"
        for event in events
    )
    return httpx.Response(200, text=body, headers={"Content-Type": "text/event-stream"})


def data(reply):
    return [
        json.loads(line[6:]) if line[6:] != "[DONE]" else "[DONE]"
        for line in reply.text.splitlines()
        if line.startswith("data: ")
    ]


def test_remote_chat_drops_prism_options(gateway):
    client, calls, _ = gateway
    result = client.post(
        PATH,
        json=request(
            "remote_chat/chat", reasoning_control=True, return_progress=True, max_tokens=-1
        ),
    )
    assert result.is_success
    assert str(calls[0].url) == "https://chat.provider.example/v1/chat/completions"
    assert json.loads(calls[0].content) == request("upstream-chat")


def test_native_stream_rewrites_model(gateway):
    client, calls, respond = gateway
    respond(sse({"model": "exact.gguf", "choices": [{"delta": {"content": "OK"}}]}, "[DONE]"))
    reply = client.post(PATH, json=request("local/bonsai", stream=True))
    assert reply.headers["content-type"].startswith("text/event-stream")
    assert data(reply)[0]["model"] == "local/bonsai"
    assert data(reply)[-1] == "[DONE]"
    assert json.loads(calls[0].content)["stream"] is True


def test_native_stream_forwards_comments_without_splitting_multiline_data(gateway):
    client, _, respond = gateway
    respond(
        httpx.Response(
            200,
            text=(
                ": keepalive\r\n\r\n"
                'data: {"model": "exact.gguf",\r\n'
                ": still working\r\n"
                'data: "choices": []}\r\n\r\n'
                "data: [DONE]\r\n\r\n"
            ),
            headers={"Content-Type": "text/event-stream"},
        )
    )
    reply = client.post(PATH, json=request("local/bonsai", stream=True))
    assert reply.text.split("\n\n") == [
        ": keepalive",
        ": still working",
        'data: {"model": "local/bonsai", "choices": []}',
        "data: [DONE]",
        "",
    ]


def test_responses_stream_converts_terminal_and_keeps_credentials_server_side(gateway, monkeypatch):
    monkeypatch.setenv("CANOPY_TEST_KEY", "fake-test-key")
    client, calls, respond = gateway
    respond(
        sse(
            {"type": "response.output_text.delta", "delta": "OK"},
            {"type": "response.completed", "response": {"status": "completed"}},
        )
    )
    reply = client.post(
        PATH,
        json=request(stream=True, max_tokens=42),
        headers={"Authorization": "Bearer browser-token"},
    )
    assert reply.status_code == 200
    out = data(reply)
    assert [chunk["choices"][0]["delta"] for chunk in out[:-1]] == [
        {"role": "assistant"},
        {"content": "OK"},
        {},
    ]
    assert out[-2]["choices"][0]["finish_reason"] == "stop"
    assert out[-1] == "[DONE]"
    assert {chunk["model"] for chunk in out[:-1]} == {"remote/text"}
    assert str(calls[0].url) == "https://api.provider.example/v1/responses"
    assert calls[0].headers["authorization"] == "Bearer fake-test-key"
    assert json.loads(calls[0].content) == {
        "model": "upstream-text",
        "input": [{"role": "user", "content": "Hi"}],
        "stream": True,
        "max_output_tokens": 42,
        "store": False,
    }


@pytest.mark.parametrize(
    "terminal",
    [
        None,
        {"type": "response.failed"},
        {"type": "error"},
        {
            "type": "response.incomplete",
            "response": {"incomplete_details": {"reason": "content_filter"}},
        },
    ],
)
def test_responses_stream_failure_is_not_success(gateway, monkeypatch, terminal):
    monkeypatch.setenv("CANOPY_TEST_KEY", "fake-test-key")
    client, _, respond = gateway
    events = [{"type": "response.output_text.delta", "delta": "partial"}]
    respond(sse(*events, *([terminal] if terminal else []), "[DONE]"))
    out = data(client.post(PATH, json=request(stream=True)))
    assert "error" in out[-1]
    assert "[DONE]" not in out


def test_responses_max_output_limit_maps_to_length(gateway, monkeypatch):
    monkeypatch.setenv("CANOPY_TEST_KEY", "fake-test-key")
    client, _, respond = gateway
    respond(
        sse(
            {
                "type": "response.incomplete",
                "response": {"incomplete_details": {"reason": "max_output_tokens"}},
            }
        )
    )
    out = data(client.post(PATH, json=request(stream=True)))
    assert out[-2]["choices"][0]["finish_reason"] == "length"
    assert out[-1] == "[DONE]"


def test_responses_accepts_bundled_ui_stream_options(gateway, monkeypatch):
    monkeypatch.setenv("CANOPY_TEST_KEY", "fake-test-key")
    client, calls, respond = gateway
    respond(sse({"type": "response.completed", "response": {}}))
    result = client.post(
        PATH,
        json=request(
            stream=True,
            return_progress=True,
            sse_ping_interval=1,
            reasoning_format="auto",
            reasoning_control=True,
            max_tokens=-1,
            top_k=40,
        ),
    )
    assert result.status_code == 200
    assert data(result)[-1] == "[DONE]"
    assert json.loads(calls[0].content) == {
        "model": "upstream-text",
        "input": [{"role": "user", "content": "Hi"}],
        "stream": True,
        "store": False,
    }


def test_responses_rejects_tool_requests(gateway):
    client, calls, _ = gateway
    result = client.post(PATH, json=request(tools=[{"type": "function"}]))
    assert result.status_code == 400
    assert not calls


@pytest.mark.parametrize(
    ("status", "incomplete_details", "finish_reason"),
    [("completed", None, "stop"), ("incomplete", {"reason": "max_output_tokens"}, "length")],
)
def test_responses_nonstream_accepts_null_error(
    gateway, monkeypatch, status, incomplete_details, finish_reason
):
    monkeypatch.setenv("CANOPY_TEST_KEY", "fake-test-key")
    client, _, respond = gateway
    respond(
        httpx.Response(
            200,
            json={
                "status": status,
                "error": None,
                "incomplete_details": incomplete_details,
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "OK"}]}],
            },
        )
    )
    reply = client.post(PATH, json=request(stream=False))
    assert reply.status_code == 200, reply.text
    assert reply.json()["model"] == "remote/text"
    assert reply.json()["choices"][0] == {
        "index": 0,
        "message": {"role": "assistant", "content": "OK"},
        "finish_reason": finish_reason,
    }


def test_responses_nonstream_rejects_non_null_error(gateway, monkeypatch):
    monkeypatch.setenv("CANOPY_TEST_KEY", "fake-test-key")
    client, _, respond = gateway
    respond(
        httpx.Response(
            200,
            json={
                "status": "completed",
                "error": {"message": "private upstream detail"},
                "output": [],
            },
        )
    )
    reply = client.post(PATH, json=request(stream=False))
    assert reply.status_code == 502
    assert reply.json()["error"]["message"] == "Backend returned an invalid completion"


def test_native_nonstream_still_rejects_null_error(gateway):
    client, _, respond = gateway
    respond(httpx.Response(200, json={"choices": [], "error": None}))
    reply = client.post(PATH, json=request("remote_chat/chat", stream=False))
    assert reply.status_code == 502


def test_responses_nonstream_image_translation(gateway, monkeypatch):
    monkeypatch.setenv("CANOPY_TEST_KEY", "fake-test-key")
    client, calls, respond = gateway
    respond(
        httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {"type": "reasoning"},
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": "white pixel"},
                        ],
                    },
                ],
                "usage": {"input_tokens": 20, "output_tokens": 3, "total_tokens": 23},
            },
        )
    )
    image = "data:image/png;base64,aGVsbG8="
    reply = client.post(
        PATH,
        json=request(
            "remote/vision",
            [
                {"type": "text", "text": "Describe it"},
                {"type": "image_url", "image_url": {"url": image, "detail": "low"}},
            ],
        ),
    )
    assert reply.status_code == 200
    assert reply.json()["choices"][0]["message"]["content"] == "white pixel"
    assert reply.json()["usage"] == {
        "prompt_tokens": 20,
        "completion_tokens": 3,
        "total_tokens": 23,
    }
    assert json.loads(calls[0].content)["input"][0]["content"] == [
        {"type": "input_text", "text": "Describe it"},
        {"type": "input_image", "image_url": image, "detail": "low"},
    ]


@pytest.mark.parametrize(
    ("model", "part"),
    [
        ("remote/text", {"type": "image_url", "image_url": {"url": "data:image/png;base64,aA=="}}),
        ("local/bonsai", {"type": "image_url", "image_url": {"url": "https://example.com/test"}}),
        ("local/bonsai", {"type": "input_audio", "input_audio": {"data": "eA=="}}),
    ],
)
def test_unsupported_media_rejected_before_routing(gateway, model, part):
    client, calls, _ = gateway
    assert client.post(PATH, json=request(model, [part])).status_code == 400
    assert not calls
