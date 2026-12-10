"""Transport tests: request building, streaming, retries and error messages.

The network is never touched: a fake opener is injected. This is the point of the opener
parameter in transport.chat() - the path is exercised for real without a live key.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import unittest
import urllib.error
from email.message import Message
from unittest import mock

from simple_chat import config as cfg
from simple_chat import transport


# --------------------------------------------------------------------------- fakes
class FakeResponse:
    """Stands in for http.client.HTTPResponse: iterable for streams, read() for JSON."""

    def __init__(self, body: bytes, status: int = 200):
        self.body = body
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.body

    def __iter__(self):
        return iter(self.body.splitlines(keepends=True))


def http_error(status: int, payload: dict) -> urllib.error.HTTPError:
    body = json.dumps(payload).encode("utf-8")
    return urllib.error.HTTPError("http://example.test", status, "err", Message(),
                                  io.BytesIO(body))


def http_error_raw(status: int, body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://example.test", status, "err", Message(),
                                  io.BytesIO(body))


def sse(*deltas: str, usage: dict | None = None) -> bytes:
    frames = []
    for piece in deltas:
        frames.append("data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}) + "\n\n")
    if usage is not None:
        frames.append("data: " + json.dumps({"choices": [], "usage": usage}) + "\n\n")
    frames.append("data: [DONE]\n\n")
    return "".join(frames).encode("utf-8")


def completion(text: str, usage: dict | None = None) -> bytes:
    return json.dumps({"choices": [{"message": {"content": text}}],
                       "usage": usage or {}}).encode("utf-8")


def make_args(**overrides):
    base = dict(provider=None, model=None, base_url=None, key=None, session_dir=None,
                timeout=None, max_tokens=None, temperature=None, context_limit=None,
                allow_logging=False)
    base.update(overrides)
    return argparse.Namespace(**base)


# --------------------------------------------------------------------------- tests
class PayloadTest(unittest.TestCase):
    def setUp(self):
        self.patcher = mock.patch.dict(os.environ, {}, clear=True)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def config(self, provider="openrouter", **overrides):
        values = {"SIMPLE_CHAT_PROVIDER": provider, "SIMPLE_CHAT_MODEL": "test-model"}
        values.update(overrides.pop("env", {}))
        return cfg.resolve(make_args(**overrides), cfg.Env(values))

    def test_openrouter_gets_its_privacy_field_and_headers(self):
        config = self.config(env={"OPENROUTER_API_KEY": "k"})
        body = transport.payload(config, [{"role": "user", "content": "hi"}], stream=False)
        self.assertEqual(body["provider"], {"data_collection": "deny"})
        headers = transport.headers(config)
        self.assertIn("HTTP-Referer", headers)
        self.assertEqual(headers["Authorization"], "Bearer k")

    def test_another_provider_does_not_get_openrouters_fields(self):
        # Sending the `provider` field elsewhere is a classic way to get a 400.
        config = self.config("openai", env={"OPENAI_API_KEY": "k"})
        body = transport.payload(config, [{"role": "user", "content": "hi"}], stream=False)
        self.assertNotIn("provider", body)
        self.assertNotIn("HTTP-Referer", transport.headers(config))

    def test_allow_logging_drops_the_privacy_field_only(self):
        config = self.config(env={"OPENROUTER_API_KEY": "k"}, allow_logging=True)
        body = transport.payload(config, [{"role": "user", "content": "hi"}], stream=False)
        self.assertNotIn("provider", body)
        self.assertEqual(body["model"], "test-model")

    def test_stream_usage_is_requested_only_when_streaming(self):
        config = self.config(env={"OPENROUTER_API_KEY": "k"})
        self.assertIn("stream_options",
                      transport.payload(config, [], stream=True))
        self.assertNotIn("stream_options",
                         transport.payload(config, [], stream=False))

    def test_max_tokens_and_temperature_are_sent_only_when_set(self):
        plain = self.config(env={"OPENROUTER_API_KEY": "k"})
        self.assertNotIn("max_tokens", transport.payload(plain, [], stream=False))
        tuned = self.config(env={"OPENROUTER_API_KEY": "k"}, max_tokens=25, temperature=0.2)
        body = transport.payload(tuned, [], stream=False)
        self.assertEqual(body["max_tokens"], 25)
        self.assertEqual(body["temperature"], 0.2)

    def test_keyless_provider_sends_no_authorization_header(self):
        config = self.config("ollama", env={})
        self.assertNotIn("Authorization", transport.headers(config))

    def test_chat_url_is_built_from_the_base_url(self):
        config = self.config(env={"OPENROUTER_API_KEY": "k"})
        self.assertEqual(config.chat_url, "https://openrouter.ai/api/v1/chat/completions")


class StreamingTest(unittest.TestCase):
    def setUp(self):
        self.patcher = mock.patch.dict(os.environ, {}, clear=True)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.config = cfg.resolve(make_args(), cfg.Env({
            "SIMPLE_CHAT_PROVIDER": "openrouter", "SIMPLE_CHAT_MODEL": "m",
            "OPENROUTER_API_KEY": "k",
        }))

    def test_deltas_are_joined_and_usage_is_captured(self):
        body = sse("Hel", "lo", usage={"prompt_tokens": 5, "completion_tokens": 2,
                                       "cost": 0.0001})
        text, usage = transport.chat(self.config, [{"role": "user", "content": "hi"}],
                                     stream=True, show=False,
                                     opener=lambda request, timeout=None: FakeResponse(body))
        self.assertEqual(text, "Hello")
        self.assertEqual(usage["prompt_tokens"], 5)
        self.assertEqual(usage["cost"], 0.0001)

    def test_a_stream_without_usage_reports_none(self):
        body = sse("hi")
        _, usage = transport.chat(self.config, [], stream=True, show=False,
                                  opener=lambda request, timeout=None: FakeResponse(body))
        self.assertEqual(usage, {})

    def test_junk_between_frames_does_not_break_the_loop(self):
        body = b": keep-alive\n\ndata: not json\n\ndata: [DONE]\n\n"
        text, _ = transport.chat(self.config, [], stream=True, show=False,
                                 opener=lambda request, timeout=None: FakeResponse(body))
        self.assertEqual(text, "")

    def test_non_streaming_reply_is_read_from_the_message_field(self):
        body = completion("complete", {"prompt_tokens": 1, "completion_tokens": 1})
        text, usage = transport.chat(self.config, [], stream=False, show=False,
                                     opener=lambda request, timeout=None: FakeResponse(body))
        self.assertEqual(text, "complete")
        self.assertEqual(usage["prompt_tokens"], 1)

    def test_content_blocks_are_flattened(self):
        body = json.dumps({"choices": [{"message": {"content": [
            {"type": "text", "text": "part one "}, {"type": "text", "text": "part two"}]}}],
            "usage": {}}).encode("utf-8")
        text, _ = transport.chat(self.config, [], stream=False, show=False,
                                 opener=lambda request, timeout=None: FakeResponse(body))
        self.assertEqual(text, "part one part two")


class FailureTest(unittest.TestCase):
    def setUp(self):
        self.patcher = mock.patch.dict(os.environ, {}, clear=True)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.config = cfg.resolve(make_args(), cfg.Env({
            "SIMPLE_CHAT_PROVIDER": "openrouter", "SIMPLE_CHAT_MODEL": "m",
            "OPENROUTER_API_KEY": "k",
        }))
        self.slept = []

    def test_a_rejected_key_is_reported_and_not_retried(self):
        calls = []

        def opener(request, timeout=None):
            calls.append(request)
            raise http_error(401, {"error": {"message": "No auth credentials found"}})

        with self.assertRaises(transport.TransportError) as caught:
            transport.chat(self.config, [], stream=False, opener=opener,
                           sleep=self.slept.append)
        self.assertIn("key was rejected", str(caught.exception))
        self.assertIn("OPENROUTER_API_KEY", str(caught.exception))
        self.assertEqual(len(calls), 1)          # 401 is a mistake, retrying wastes time

    def test_rate_limiting_is_retried_then_succeeds(self):
        calls = []

        def opener(request, timeout=None):
            calls.append(request)
            if len(calls) == 1:
                raise http_error(429, {"error": {"message": "slow down"}})
            return FakeResponse(completion("eventually"))

        text, _ = transport.chat(self.config, [], stream=False, opener=opener,
                                 sleep=self.slept.append)
        self.assertEqual(text, "eventually")
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.slept, [1])

    def test_a_bad_gateway_is_retried_and_then_gives_up(self):
        def opener(request, timeout=None):
            raise http_error(502, {"error": {"message": "bad gateway"}})

        with self.assertRaises(transport.TransportError) as caught:
            transport.chat(self.config, [], stream=False, opener=opener,
                           sleep=self.slept.append)
        self.assertIn("502", str(caught.exception))
        self.assertEqual(len(self.slept), 2)

    def test_an_unsupported_stream_options_field_is_dropped_and_retried(self):
        bodies = []

        def opener(request, timeout=None):
            bodies.append(json.loads(request.data.decode("utf-8")))
            if len(bodies) == 1:
                raise http_error(400, {"error": {"message": "unknown field stream_options"}})
            return FakeResponse(sse("ok"))

        text, _ = transport.chat(self.config, [], stream=True, show=False, opener=opener,
                                 sleep=self.slept.append)
        self.assertEqual(text, "ok")
        self.assertIn("stream_options", bodies[0])
        self.assertNotIn("stream_options", bodies[1])

    def test_an_unreachable_server_says_so_plainly(self):
        def opener(request, timeout=None):
            raise urllib.error.URLError("connection refused")

        with self.assertRaises(transport.TransportError) as caught:
            transport.chat(self.config, [], stream=False, opener=opener,
                           sleep=self.slept.append)
        self.assertIn("cannot reach", str(caught.exception))

    def test_error_text_names_the_provider_and_the_status(self):
        for status, expected in ((403, "403"), (404, "not found"), (400, "rejected")):
            message = transport.readable_error(
                self.config, http_error(status, {"error": {"message": "detail here"}}))
            self.assertIn(expected, message)
            self.assertIn("openrouter", message)
            self.assertIn("detail here", message)

    def test_error_text_survives_a_body_that_is_not_json(self):
        exc = http_error_raw(500, b"<html>oops</html>")
        self.assertIn("oops", transport.readable_error(self.config, exc))


class ListModelsTest(unittest.TestCase):
    def setUp(self):
        self.patcher = mock.patch.dict(os.environ, {}, clear=True)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.config = cfg.resolve(make_args(), cfg.Env({
            "SIMPLE_CHAT_PROVIDER": "openrouter", "SIMPLE_CHAT_MODEL": "m",
            "OPENROUTER_API_KEY": "k",
        }))

    def test_ids_are_sorted_and_filtered(self):
        body = json.dumps({"data": [{"id": "z/z"}, {"id": "a/b"}, {"id": "a/c"}]}).encode()
        ids = transport.list_models(self.config, keyword="a/",
                                    opener=lambda request, timeout=None: FakeResponse(body))
        self.assertEqual(ids, ["a/b", "a/c"])

    def test_plain_string_entries_are_accepted(self):
        body = json.dumps({"data": ["one", "two"]}).encode()
        ids = transport.list_models(self.config,
                                    opener=lambda request, timeout=None: FakeResponse(body))
        self.assertEqual(ids, ["one", "two"])

    def test_a_failure_is_reported_rather_than_returning_an_empty_list(self):
        def opener(request, timeout=None):
            raise http_error(404, {"error": {"message": "no such route"}})

        with self.assertRaises(transport.TransportError):
            transport.list_models(self.config, opener=opener)


if __name__ == "__main__":
    unittest.main()
