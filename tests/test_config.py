"""Configuration tests: the .env parser, the lookup order, and error messages.

These run offline. Nothing here touches the network.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import tempfile
import unittest
from unittest import mock

from simple_chat import config as cfg
from simple_chat import providers


def make_args(**overrides):
    """Every attribute resolve() reads, with the flags left at their defaults."""
    base = dict(provider=None, model=None, base_url=None, key=None, session_dir=None,
                timeout=None, max_tokens=None, temperature=None, context_limit=None,
                allow_logging=False)
    base.update(overrides)
    return argparse.Namespace(**base)


class ParseEnvFileTest(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp())
        self.path = self.dir / ".env"

    def write(self, text):
        self.path.write_text(text, encoding="utf-8")
        return self.path

    def test_reads_plain_pairs(self):
        values = cfg.parse_env_file(self.write("A=1\nB=two\n"))
        self.assertEqual(values, {"A": "1", "B": "two"})

    def test_skips_comments_and_blank_lines(self):
        values = cfg.parse_env_file(self.write("# note\n\n   \nA=1\n#B=2\n"))
        self.assertEqual(values, {"A": "1"})

    def test_strips_surrounding_quotes_and_keeps_special_characters(self):
        values = cfg.parse_env_file(self.write('KEY="sk-abc#123"\nIDE=\'x y z\'\n'))
        self.assertEqual(values["KEY"], "sk-abc#123")
        self.assertEqual(values["IDE"], "x y z")

    def test_strips_inline_comment_only_when_unquoted(self):
        values = cfg.parse_env_file(self.write("A=1 # trailing\nB='2 # kept'\n"))
        self.assertEqual(values["A"], "1")
        self.assertEqual(values["B"], "2 # kept")

    def test_accepts_export_prefix_and_spaces(self):
        values = cfg.parse_env_file(self.write("export A = 1\n"))
        self.assertEqual(values["A"], "1")

    def test_missing_file_is_empty(self):
        self.assertEqual(cfg.parse_env_file(self.dir / "nope"), {})

    def test_line_without_equals_is_ignored(self):
        self.assertEqual(cfg.parse_env_file(self.write("just text\n")), {})


class EnvLookupTest(unittest.TestCase):
    def test_file_value_is_used_when_the_environment_has_none(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            env = cfg.Env({"A": "file"})
            self.assertEqual(env.get("A"), "file")

    def test_real_environment_beats_the_file(self):
        with mock.patch.dict(os.environ, {"A": "real"}, clear=True):
            env = cfg.Env({"A": "file"})
            self.assertEqual(env.get("A"), "real")

    def test_empty_environment_variable_falls_through_to_the_file(self):
        with mock.patch.dict(os.environ, {"A": ""}, clear=True):
            env = cfg.Env({"A": "file"})
            self.assertEqual(env.get("A"), "file")

    def test_find_returns_the_first_name_that_is_set(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            env = cfg.Env({"SECOND": "value"})
            self.assertEqual(env.find(("FIRST", "SECOND")), ("SECOND", "value"))

    def test_find_returns_none_when_nothing_is_set(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(cfg.Env({}).find(("A", "B")))


class ResolveTest(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp())
        # Ambient variables must not leak into a test that expects "no key".
        self.patcher = mock.patch.dict(os.environ, {}, clear=True)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def resolve(self, file_values=None, **overrides):
        return cfg.resolve(make_args(**overrides), cfg.Env(file_values or {}),
                           root=self.dir)

    # ---------------------------------------------------------------- provider
    def test_unknown_provider_names_the_supported_ones(self):
        with self.assertRaises(cfg.ConfigError) as caught:
            self.resolve({"SIMPLE_CHAT_PROVIDER": "nope", "SIMPLE_CHAT_MODEL": "m"})
        self.assertIn("unknown provider", str(caught.exception))
        for name in providers.NAMES:
            self.assertIn(name, str(caught.exception))

    def test_provider_falls_back_to_openrouter(self):
        config = self.resolve({"OPENROUTER_API_KEY": "k", "SIMPLE_CHAT_MODEL": "m"})
        self.assertEqual(config.provider.name, "openrouter")

    # ---------------------------------------------------------------- key
    def test_missing_key_says_the_provider_cannot_be_used(self):
        with self.assertRaises(cfg.ConfigError) as caught:
            self.resolve({"SIMPLE_CHAT_PROVIDER": "openai", "SIMPLE_CHAT_MODEL": "gpt"})
        message = str(caught.exception)
        self.assertIn("cannot be used", message)
        self.assertIn("OPENAI_API_KEY", message)

    def test_missing_key_lists_what_is_usable_instead(self):
        with self.assertRaises(cfg.ConfigError) as caught:
            self.resolve({"SIMPLE_CHAT_PROVIDER": "openai", "SIMPLE_CHAT_MODEL": "gpt",
                          "OPENROUTER_API_KEY": "k"})
        self.assertIn("openrouter", str(caught.exception))

    def test_key_is_taken_from_the_second_accepted_name(self):
        config = self.resolve({"SIMPLE_CHAT_PROVIDER": "gemini",
                               "SIMPLE_CHAT_MODEL": "gemini-x",
                               "GOOGLE_API_KEY": "g"})
        self.assertEqual(config.key, "g")
        self.assertEqual(config.key_source, "GOOGLE_API_KEY")

    def test_key_flag_beats_every_variable(self):
        config = self.resolve({"OPENROUTER_API_KEY": "from-file", "SIMPLE_CHAT_MODEL": "m"},
                              key="from-flag")
        self.assertEqual(config.key, "from-flag")
        self.assertEqual(config.key_source, "--key")

    def test_provider_that_needs_no_key_is_usable(self):
        config = self.resolve({"SIMPLE_CHAT_PROVIDER": "ollama",
                               "SIMPLE_CHAT_MODEL": "qwen"})
        self.assertIsNone(config.key)
        self.assertEqual(config.key_source, "not required")

    # ---------------------------------------------------------------- model
    def test_no_model_anywhere_asks_for_one_instead_of_guessing(self):
        with self.assertRaises(cfg.ConfigError) as caught:
            self.resolve({"SIMPLE_CHAT_PROVIDER": "openai", "OPENAI_API_KEY": "k"})
        self.assertIn("SIMPLE_CHAT_MODEL", str(caught.exception))

    def test_model_comes_from_the_file(self):
        config = self.resolve({"OPENROUTER_API_KEY": "k", "SIMPLE_CHAT_MODEL": "from-file"})
        self.assertEqual(config.model, "from-file")

    def test_model_flag_beats_the_file(self):
        config = self.resolve({"OPENROUTER_API_KEY": "k", "SIMPLE_CHAT_MODEL": "from-file"},
                              model="from-flag")
        self.assertEqual(config.model, "from-flag")

    def test_no_provider_ships_a_model_default(self):
        # A shipped default would silently choose a model the owner never picked.
        for provider in providers.PROVIDERS:
            self.assertEqual(provider.default_model, "",
                             f"{provider.name} ships a default model; none should exist")

    def test_an_empty_model_in_the_file_still_asks_rather_than_defaulting(self):
        with self.assertRaises(cfg.ConfigError) as caught:
            self.resolve({"SIMPLE_CHAT_PROVIDER": "openrouter",
                          "OPENROUTER_API_KEY": "k", "SIMPLE_CHAT_MODEL": ""})
        self.assertIn("no model selected", str(caught.exception))

    def test_the_no_model_error_explains_the_missing_default(self):
        with self.assertRaises(cfg.ConfigError) as caught:
            self.resolve({"SIMPLE_CHAT_PROVIDER": "ollama"})
        message = str(caught.exception)
        self.assertIn("SIMPLE_CHAT_MODEL", message)
        self.assertIn("--list-models", message)
        self.assertIn("No default is shipped on purpose", message)

    def test_listing_models_does_not_require_a_model(self):
        # The error tells the user to run --list-models; that must not need a model itself.
        config = cfg.resolve(make_args(provider="openrouter"),
                             cfg.Env({"OPENROUTER_API_KEY": "k"}), root=self.dir,
                             require_model=False)
        self.assertEqual(config.model, "")
        self.assertTrue(config.models_url.endswith("/models"))
        self.assertEqual(config.key, "k")

    # ---------------------------------------------------------------- url / limits
    def test_base_url_falls_back_to_the_provider(self):
        config = self.resolve({"OPENROUTER_API_KEY": "k", "SIMPLE_CHAT_MODEL": "m"})
        self.assertEqual(config.base_url, providers.get("openrouter").base_url)
        self.assertTrue(config.chat_url.endswith("/chat/completions"))
        self.assertTrue(config.models_url.endswith("/models"))

    def test_base_url_override_is_honoured(self):
        config = self.resolve({"OPENROUTER_API_KEY": "k", "SIMPLE_CHAT_MODEL": "m"},
                              base_url="http://localhost:1234/v1/")
        self.assertEqual(config.chat_url, "http://localhost:1234/v1/chat/completions")

    def test_anthropic_forces_max_tokens_and_flags_it(self):
        config = self.resolve({"SIMPLE_CHAT_PROVIDER": "anthropic",
                               "SIMPLE_CHAT_MODEL": "claude-x",
                               "ANTHROPIC_API_KEY": "k"})
        self.assertEqual(config.max_tokens, cfg.DEFAULT_MAX_TOKENS)
        self.assertTrue(config.max_tokens_forced)

    def test_explicit_max_tokens_is_not_flagged_as_forced(self):
        config = self.resolve({"SIMPLE_CHAT_PROVIDER": "anthropic",
                               "SIMPLE_CHAT_MODEL": "claude-x",
                               "ANTHROPIC_API_KEY": "k"}, max_tokens=99)
        self.assertEqual(config.max_tokens, 99)
        self.assertFalse(config.max_tokens_forced)

    def test_ollama_gets_its_own_small_context_limit(self):
        config = self.resolve({"SIMPLE_CHAT_PROVIDER": "ollama",
                               "SIMPLE_CHAT_MODEL": "qwen"})
        self.assertEqual(config.context_limit, 4096)

    def test_hosted_providers_use_the_global_context_limit(self):
        config = self.resolve({"SIMPLE_CHAT_MODEL": "x", "OPENROUTER_API_KEY": "k"})
        self.assertEqual(config.context_limit, cfg.DEFAULT_CONTEXT_LIMIT)

    def test_session_dir_is_resolved_against_the_project_root(self):
        config = self.resolve({"SIMPLE_CHAT_MODEL": "x", "OPENROUTER_API_KEY": "k"})
        self.assertEqual(config.session_dir, self.dir / "sessions")

    def test_absolute_session_dir_is_left_alone(self):
        target = self.dir / "elsewhere"
        config = self.resolve({"SIMPLE_CHAT_MODEL": "x", "OPENROUTER_API_KEY": "k"},
                              session_dir=str(target))
        self.assertEqual(config.session_dir, target)

    def test_bad_number_is_reported_with_its_variable_name(self):
        with self.assertRaises(cfg.ConfigError) as caught:
            self.resolve({"SIMPLE_CHAT_MODEL": "x", "OPENROUTER_API_KEY": "k",
                          "SIMPLE_CHAT_TIMEOUT": "soon"})
        self.assertIn("SIMPLE_CHAT_TIMEOUT", str(caught.exception))


class ReportingTest(unittest.TestCase):
    def setUp(self):
        self.patcher = mock.patch.dict(os.environ, {}, clear=True)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_usable_lists_keyless_and_keyed_providers_only(self):
        names = cfg.usable(cfg.Env({"OPENROUTER_API_KEY": "k"}))
        self.assertIn("openrouter", names)
        self.assertIn("ollama", names)
        self.assertNotIn("openai", names)

    def test_report_marks_a_provider_without_a_key(self):
        rows = {row[0]: row for row in cfg.provider_report(cfg.Env({}))}
        self.assertEqual(rows["openai"][1], "no key")
        self.assertEqual(rows["ollama"][1], "ready")
        self.assertIn("OPENAI_API_KEY", rows["openai"][2])

    def test_report_shows_the_configured_model(self):
        rows = {row[0]: row for row in
                cfg.provider_report(cfg.Env({"SIMPLE_CHAT_MODEL": "my-model"}))}
        self.assertEqual(rows["openai"][4], "my-model")

    def test_report_reminds_that_a_model_must_be_chosen(self):
        rows = {row[0]: row for row in cfg.provider_report(cfg.Env({}))}
        self.assertIn("SIMPLE_CHAT_MODEL", rows["openai"][4])

    def test_env_ignored_is_unknown_outside_a_repository(self):
        state, detail = cfg.env_ignored(pathlib.Path(tempfile.mkdtemp()))
        self.assertIsNone(state)
        self.assertTrue(detail)


if __name__ == "__main__":
    unittest.main()
