"""Transport: one OpenAI-compatible request path used by every provider.

The whole point of the registry is that this file never branches on the provider name.
Anything provider-specific arrives as data: extra headers, extra body fields, and flags
such as "must send max_tokens" or "honours stream_options".

Verified 2026-12-10: OpenRouter, OpenAI, Anthropic, Gemini, Hugging Face, DeepSeek, xAI,
Mistral, Groq and Together all answer on POST <base_url>/chat/completions; every one
returned 401/403/400 without credentials and none returned 404.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

# Status codes worth retrying: rate limiting and transient server faults.
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 3


class TransportError(Exception):
    """A request failed for a reason worth showing the user verbatim."""


# --------------------------------------------------------------------------- request
def headers(config) -> dict:
    out = {"Content-Type": "application/json", "Accept": "application/json"}
    if config.key:
        out["Authorization"] = f"Bearer {config.key}"
    # Headers only this provider wants (OpenRouter uses them for dashboard attribution).
    for name, value in config.provider.extra_headers:
        out[name] = value
    return out


def payload(config, messages: list, *, stream: bool) -> dict:
    body = {"model": config.model, "messages": messages, "stream": stream}
    if stream and config.provider.supports_stream_usage:
        # Without this a stream reports no token usage at all.
        body["stream_options"] = {"include_usage": True}
    if config.max_tokens is not None:
        body["max_tokens"] = config.max_tokens
    if config.temperature is not None:
        body["temperature"] = config.temperature
    for name, value in config.provider.extra_body:
        body[name] = value
    if not config.allow_logging:
        for name, value in config.provider.privacy_body:
            body[name] = value
    return body


def _open(config, body: dict, *, timeout: int | None = None, opener=None):
    opener = opener or urllib.request.urlopen
    request = urllib.request.Request(
        config.chat_url, data=json.dumps(body).encode("utf-8"), headers=headers(config)
    )
    return opener(request, timeout=timeout or config.timeout)


def readable_error(config, exc: urllib.error.HTTPError) -> str:
    """Translate a status code into something a person can act on."""
    raw = error_body(exc)
    detail = ""
    try:
        parsed = json.loads(raw)
        err = parsed.get("error") if isinstance(parsed, dict) else None
        if isinstance(err, dict):
            detail = err.get("message") or ""
        elif isinstance(err, str):
            detail = err
        if not detail and isinstance(parsed, dict):
            detail = parsed.get("message") or ""
    except Exception:
        detail = raw
    detail = (detail or raw).strip().replace("\n", " ")[:300]

    what = {
        400: "the request was rejected (400)",
        401: f"the key was rejected (401) - check {config.key_source}",
        403: "the provider refused the request (403) - wrong key type, unknown model, or region",
        404: f"the route or model was not found (404) - check the model id; some routers also "
             f"report 'no endpoints support tool use' here",
        429: "rate limited (429)",
    }.get(exc.code, f"HTTP {exc.code}")
    suffix = f"\n  provider said: {detail}" if detail else ""
    return f"{config.provider.name}: {what}{suffix}"


def chat(config, messages: list, *, stream: bool = True, show: bool = True,
         opener=None, sleep=time.sleep) -> tuple[str, dict]:
    """Send one turn. Returns (reply_text, usage). Prints deltas while show is true.

    Retries transient failures only. A 400/401/403/404 is a mistake in the request or the
    configuration, so retrying it would waste time and money.
    """
    body = payload(config, messages, stream=stream)
    dropped_stream_options = False
    last: Exception | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with _open(config, body, opener=opener) as resp:
                if stream:
                    return _read_stream(resp, show=show)
                return _read_once(resp)
        except urllib.error.HTTPError as exc:
            # A provider that does not understand stream_options often answers 400.
            # Retry once without it instead of failing the turn.
            if (exc.code == 400 and "stream_options" in error_body(exc) and not dropped_stream_options):
                dropped_stream_options = True
                body.pop("stream_options", None)
                continue
            last = exc
            if exc.code not in RETRY_STATUS or attempt == MAX_ATTEMPTS:
                raise TransportError(readable_error(config, exc)) from exc
        except urllib.error.URLError as exc:
            last = exc
            if attempt == MAX_ATTEMPTS:
                raise TransportError(
                    f"{config.provider.name}: cannot reach {config.chat_url} ({exc.reason}). "
                    f"For a local server, check that it is running."
                ) from exc
        # Back off before trying again.
        sleep(min(2 ** (attempt - 1), 8))
    raise TransportError(f"gave up after {MAX_ATTEMPTS} attempts: {last}")


def error_body(exc: urllib.error.HTTPError) -> str:
    """Read an error body once and cache it; a second read() would return nothing."""
    cached = getattr(exc, "_simplechat_body", None)
    if cached is not None:
        return cached
    try:
        text = exc.read().decode("utf-8", "replace")
    except Exception:                             # pragma: no cover - defensive
        text = ""
    try:
        exc._simplechat_body = text
    except Exception:                             # pragma: no cover - defensive
        pass
    return text


def _read_stream(resp, *, show: bool) -> tuple[str, dict]:
    """SSE delta loop: collect choices[0].delta.content until [DONE]."""
    parts: list[str] = []
    usage: dict = {}
    for raw in resp:
        line = (raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw).strip()
        if not line.startswith("data:"):
            continue
        chunk = line[5:].strip()
        if chunk == "[DONE]":
            break
        try:
            event = json.loads(chunk)
        except Exception:
            continue
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices") or []:
            piece = (choice.get("delta") or {}).get("content")
            if piece:
                parts.append(piece)
                if show:
                    print(piece, end="", flush=True)
    if show:
        print()
    return "".join(parts), usage


def _read_once(resp) -> tuple[str, dict]:
    data = json.loads(resp.read())
    message = (data.get("choices") or [{}])[0].get("message", {}) or {}
    text = message.get("content") or ""
    if isinstance(text, list):                     # some providers return content blocks
        text = "".join(block.get("text", "") for block in text if isinstance(block, dict))
    return text, data.get("usage") or {}


def list_models(config, *, limit: int = 60, keyword: str | None = None, opener=None) -> list:
    """Ask the provider which models the key can reach.

    Not every provider implements GET /models; the error is passed through so the user
    sees why, rather than a fabricated list.
    """
    opener = opener or urllib.request.urlopen
    request = urllib.request.Request(config.models_url, headers=headers(config))
    try:
        with opener(request, timeout=60) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        raise TransportError(readable_error(config, exc)) from exc
    except urllib.error.URLError as exc:
        raise TransportError(f"{config.provider.name}: cannot reach {config.models_url} ({exc.reason})") from exc

    rows = data.get("data") if isinstance(data, dict) else data
    ids = []
    for row in rows or []:
        if isinstance(row, dict):
            ids.append(row.get("id") or row.get("name") or "")
        elif isinstance(row, str):
            ids.append(row)
    ids = [i for i in ids if i]
    if keyword:
        ids = [i for i in ids if keyword.lower() in i.lower()]
    return sorted(ids)[:limit]
