"""Chat request validation and Responses API adaptation."""

import json
import re
import time
from uuid import uuid4

import anyio
import httpx

INLINE_IMAGE = re.compile(r"data:image/(?:png|jpeg|webp|gif);base64,[A-Za-z0-9+/]+=*\Z")
STREAM_ERROR = {
    "error": {"type": "gateway_error", "message": "Backend stream failed or ended early"}
}
# Prism's UI sends these fields even when using defaults. They are not Responses options.
UI_FIELDS = {
    "conversation_id",
    "conversation_idempotency_key",
    "cache_prompt",
    "return_progress",
    "sse_ping_interval",
    "reasoning_format",
    "reasoning_control",
    "chat_template_kwargs",
    "thinking_budget_tokens",
    "dynatemp_range",
    "dynatemp_exponent",
    "top_k",
    "min_p",
    "xtc_probability",
    "xtc_threshold",
    "typ_p",
    "repeat_last_n",
    "repeat_penalty",
    "presence_penalty",
    "frequency_penalty",
    "dry_multiplier",
    "dry_base",
    "dry_allowed_length",
    "dry_penalty_last_n",
    "samplers",
    "backend_sampling",
    "timings_per_token",
}


def validate_messages(messages, vision):
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in (
            "system",
            "developer",
            "user",
            "assistant",
            "tool",
            "function",
        ):
            raise ValueError("Invalid chat message role")
        content = message.get("content")
        if isinstance(content, str):
            continue
        if content is None and message["role"] == "assistant" and message.get("tool_calls"):
            continue
        if not isinstance(content, list):
            raise TypeError("Expected chat message text or content parts")
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text" and isinstance(part.get("text"), str):
                    continue
                if part.get("type") == "image_url":
                    if not vision:
                        raise ValueError("Selected model does not support images")
                    image = part.get("image_url")
                    if (
                        isinstance(image, dict)
                        and isinstance(image.get("url"), str)
                        and INLINE_IMAGE.fullmatch(image["url"])
                        and image.get("detail", "auto") in ("auto", "low", "high")
                    ):
                        continue
                    raise ValueError("Images must be inline base64 data URLs")
            raise ValueError("Unsupported chat content part")


def responses_request(body):
    supported = {
        "model",
        "messages",
        "stream",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "stream_options",
        "n",
    }
    if body.keys() - supported - UI_FIELDS or body.get("n", 1) != 1:
        raise ValueError("Responses adapter supports single-choice text and image chat only")
    result = {
        "model": body["model"],
        "input": [],
        "stream": body.get("stream", False),
        "store": False,
    }
    for message in body["messages"]:
        role, content = message["role"], message.get("content")
        if (
            role in ("tool", "function")
            or message.get("tool_calls")
            or message.get("function_call")
        ):
            raise ValueError("Responses adapter does not support tool calls")
        if isinstance(content, list):
            content = [
                {"type": "input_text", "text": part["text"]}
                if part["type"] == "text"
                else {
                    "type": "input_image",
                    "image_url": part["image_url"]["url"],
                    "detail": part["image_url"].get("detail", "auto"),
                }
                for part in content
            ]
        result["input"].append({"role": role, "content": content})
    for field in ("temperature", "top_p"):
        if field in body:
            result[field] = body[field]
    limit = body.get("max_completion_tokens", body.get("max_tokens"))
    if limit not in (None, -1, 0):
        if type(limit) is not int or limit < 0:
            raise ValueError("Expected a positive token limit")
        result["max_output_tokens"] = limit
    return result


def usage(payload):
    if not isinstance(payload, dict):
        return {}
    fields = {
        "input_tokens": "prompt_tokens",
        "output_tokens": "completion_tokens",
        "total_tokens": "total_tokens",
    }
    return {target: payload[source] for source, target in fields.items() if source in payload}


def terminal_reason(status, payload):
    if status == "completed" and payload.get("status", "completed") == "completed":
        return "stop"
    if (
        status == "incomplete"
        and (payload.get("incomplete_details") or {}).get("reason") == "max_output_tokens"
    ):
        return "length"
    raise ValueError("Backend did not complete generation")


def envelope(model, kind):
    return {
        "model": model,
        "id": f"chatcmpl-{uuid4().hex}",
        "created": int(time.time()),
        "object": f"chat.completion{kind}",
    }


def responses_completion(payload, model):
    finish = terminal_reason(payload.get("status"), payload)
    message = {"role": "assistant", "content": ""}
    for item in payload["output"]:
        if item["type"] == "reasoning":
            continue
        if item["type"] != "message":
            raise ValueError("Unsupported Responses output")
        for part in item["content"]:
            if part["type"] == "output_text":
                message["content"] += part["text"]
            elif part["type"] == "refusal":
                message["refusal"] = message.get("refusal", "") + part["refusal"]
            else:
                raise ValueError("Unsupported Responses content part")
    out = {
        **envelope(model, ""),
        "choices": [
            {"index": 0, "message": message, "finish_reason": finish},
        ],
    }
    if counts := usage(payload.get("usage")):
        out["usage"] = counts
    return out


async def sse_events(response):
    fields = []
    async for line in response.aiter_lines():
        if not line:
            if fields:
                yield "data", "\n".join(fields)
                fields.clear()
        elif line.startswith(":"):
            yield "comment", line
        elif line == "data" or line.startswith("data:"):
            fields.append(line[5:].removeprefix(" "))


def event(payload):
    return "data: " + json.dumps(payload, ensure_ascii=True, allow_nan=False) + "\n\n"


async def close_upstream(response):
    with anyio.CancelScope(shield=True):
        await response.aclose()


async def native_stream(response, model):
    try:
        async for field, value in sse_events(response):
            if field == "comment":
                yield f"{value}\n\n"
                continue
            if value == "[DONE]":
                yield "data: [DONE]\n\n"
                return
            payload = json.loads(value)
            if not isinstance(payload, dict) or "error" in payload:
                break
            yield event({**payload, "model": model})
    except (httpx.HTTPError, ValueError, RecursionError):
        pass
    yield event(STREAM_ERROR)


async def responses_stream(response, model, include_usage):
    base = envelope(model, ".chunk")

    def chunk(delta, finish=None):
        return event({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    started = False
    try:
        async for field, value in sse_events(response):
            if field == "comment":
                continue
            if value == "[DONE]":
                break  # Responses must send a terminal response event first.
            payload = json.loads(value)
            kind = payload["type"]
            if kind in ("error", "response.failed"):
                break
            if kind == "response.output_item.added" and payload["item"]["type"] not in (
                "message",
                "reasoning",
            ):
                break
            if kind in ("response.output_text.delta", "response.refusal.delta"):
                delta = payload["delta"]
                if not isinstance(delta, str):
                    break
                if not started:
                    yield chunk({"role": "assistant"})
                    started = True
                yield chunk(
                    {"content" if kind == "response.output_text.delta" else "refusal": delta}
                )
            if kind in ("response.completed", "response.incomplete"):
                details = payload["response"]
                finish = terminal_reason(kind.split(".")[1], details)
                if not started:
                    yield chunk({"role": "assistant"})
                yield chunk({}, finish)
                if include_usage and (counts := usage(details.get("usage"))):
                    yield event({**base, "choices": [], "usage": counts})
                yield "data: [DONE]\n\n"
                return
    except (httpx.HTTPError, KeyError, ValueError, TypeError, AttributeError, RecursionError):
        pass
    yield event(STREAM_ERROR)
