"""Session tests: storage, atomic writes, resuming, and the context guard.

These run offline.
"""
from __future__ import annotations

import json
import os
import pathlib
import tempfile
import unittest

from simple_chat import session as session_mod


class StorageTest(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp())
        self.path = self.dir / "default.json"

    def test_round_trip_keeps_everything(self):
        session = session_mod.Session(provider="openrouter", model="m", system="be brief",
                                      messages=[{"role": "user", "content": "hi"}])
        session.totals["turns"] = 3
        session.save(self.path)

        loaded = session_mod.Session.load(self.path)
        self.assertEqual(loaded.provider, "openrouter")
        self.assertEqual(loaded.model, "m")
        self.assertEqual(loaded.system, "be brief")
        self.assertEqual(loaded.messages, [{"role": "user", "content": "hi"}])
        self.assertEqual(loaded.totals["turns"], 3)

    def test_saved_file_is_valid_json_with_a_version(self):
        session_mod.Session(messages=[]).save(self.path)
        blob = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(blob["version"], session_mod.FORMAT_VERSION)
        self.assertIn("updated", blob)

    def test_save_leaves_no_temporary_files_behind(self):
        session_mod.Session(messages=[]).save(self.path)
        leftovers = [p.name for p in self.dir.iterdir() if p.name != "default.json"]
        self.assertEqual(leftovers, [])

    def test_save_replaces_the_previous_file_completely(self):
        first = session_mod.Session(messages=[{"role": "user", "content": "one"}])
        first.save(self.path)
        second = session_mod.Session(messages=[{"role": "user", "content": "two"}])
        second.save(self.path)
        self.assertEqual(session_mod.Session.load(self.path).messages[0]["content"], "two")

    def test_load_creates_missing_total_keys(self):
        self.path.write_text(json.dumps({"messages": []}), encoding="utf-8")
        loaded = session_mod.Session.load(self.path)
        for key in ("prompt_tokens", "completion_tokens", "cost", "turns"):
            self.assertIn(key, loaded.totals)

    def test_load_records_its_own_path(self):
        session_mod.Session(messages=[]).save(self.path)
        self.assertEqual(session_mod.Session.load(self.path).path, self.path)

    def test_non_ascii_survives_a_round_trip(self):
        session = session_mod.Session(messages=[{"role": "user", "content": "สวัสดี"}])
        session.save(self.path)
        self.assertEqual(session_mod.Session.load(self.path).messages[0]["content"], "สวัสดี")


class ThreadTest(unittest.TestCase):
    def test_with_system_prepends_only_when_set(self):
        self.assertEqual(len(session_mod.Session(messages=[{"role": "user",
                                                           "content": "x"}]).with_system()), 1)
        with_sys = session_mod.Session(system="s",
                                       messages=[{"role": "user", "content": "x"}])
        self.assertEqual(with_sys.with_system()[0]["role"], "system")

    def test_drop_last_removes_an_unfinished_turn(self):
        session = session_mod.Session(messages=[{"role": "user", "content": "x"}])
        session.drop_last()
        self.assertEqual(session.messages, [])
        session.drop_last()                       # must not raise on an empty thread

    def test_merge_view_keeps_the_stored_thread_in_step(self):
        session = session_mod.Session(system="s", messages=[
            {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"}])
        session.merge_view([{"role": "system", "content": "s"},
                            {"role": "user", "content": "c"}])
        self.assertNotIn("system", [m["role"] for m in session.messages])
        self.assertEqual(session.messages, [{"role": "user", "content": "c"}])

    def test_mismatch_warning_only_when_provider_differs_and_history_exists(self):
        session = session_mod.Session(provider="openrouter",
                                      messages=[{"role": "user", "content": "x"}])
        self.assertIn("openrouter", session.mismatch_warning("gemini"))
        self.assertIsNone(session.mismatch_warning("openrouter"))
        self.assertIsNone(session_mod.Session(provider="openrouter").mismatch_warning("gemini"))


class ContextGuardTest(unittest.TestCase):
    def test_short_thread_is_left_alone(self):
        messages = [{"role": "user", "content": "hello"}]
        trimmed, dropped = session_mod.trim_for_context(messages, 1000)
        self.assertEqual(trimmed, messages)
        self.assertEqual(dropped, 0)

    def test_oldest_exchange_is_dropped_first(self):
        messages = [{"role": "user", "content": "one"}, {"role": "assistant", "content": "two"},
                    {"role": "user", "content": "three"}]
        trimmed, dropped = session_mod.trim_for_context(messages, 10)
        self.assertEqual(dropped, 1)
        self.assertEqual(trimmed[0]["content"], "three")

    def test_system_message_is_never_dropped(self):
        messages = [{"role": "system", "content": "keep me"},
                    {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                    {"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}]
        trimmed, _ = session_mod.trim_for_context(messages, 40)
        self.assertEqual(trimmed[0], {"role": "system", "content": "keep me"})

    def test_it_stops_before_emptying_the_thread(self):
        messages = [{"role": "user", "content": "x" * 500},
                    {"role": "assistant", "content": "y" * 500}]
        trimmed, _ = session_mod.trim_for_context(messages, 1)
        self.assertEqual(len(trimmed), 2)

    def test_estimate_grows_with_the_content(self):
        small = session_mod.estimate_tokens([{"role": "user", "content": "hi"}])
        large = session_mod.estimate_tokens([{"role": "user", "content": "hi" * 1000}])
        self.assertLess(small, large)


class OverheadTest(unittest.TestCase):
    """The provider counts its template too, so the estimate alone under-reports badly."""

    def test_the_gap_against_the_reported_count_is_learned(self):
        session = session_mod.Session(messages=[{"role": "user", "content": "hi"}])
        session.note_turn(estimated=67, reported=1771)
        self.assertEqual(session.overhead, 1704)

    def test_only_the_largest_gap_is_kept(self):
        session = session_mod.Session()
        session.note_turn(100, 500)
        session.note_turn(100, 400)          # smaller: keep the larger
        self.assertEqual(session.overhead, 400)

    def test_a_negative_or_missing_gap_is_ignored(self):
        session = session_mod.Session()
        session.note_turn(500, 100)
        session.note_turn(500, None)
        session.note_turn(500, "not a number")
        self.assertEqual(session.overhead, 0)

    def test_learned_overhead_survives_a_round_trip(self):
        path = pathlib.Path(tempfile.mkdtemp()) / "s.json"
        session = session_mod.Session(messages=[])
        session.note_turn(10, 500)
        session.save(path)
        self.assertEqual(session_mod.Session.load(path).overhead, 490)

    def test_the_guard_counts_the_overhead(self):
        messages = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                    {"role": "user", "content": "c"}, {"role": "assistant", "content": "d"},
                    {"role": "user", "content": "e"}]
        without, _ = session_mod.trim_for_context(messages, 200)
        with_overhead, dropped = session_mod.trim_for_context(messages, 200, overhead=100000)
        self.assertEqual(len(without), 5)         # fits comfortably, nothing dropped
        self.assertEqual(len(with_overhead), 1)   # trims down but never empties the thread
        self.assertEqual(dropped, 2)

    def test_estimate_includes_the_overhead_it_is_given(self):
        messages = [{"role": "user", "content": "hi"}]
        self.assertEqual(session_mod.estimate_tokens(messages, 100),
                         session_mod.estimate_tokens(messages) + 100)


class DirectoryTest(unittest.TestCase):
    def test_writable_directory_is_used_as_is(self):
        target = pathlib.Path(tempfile.mkdtemp()) / "sessions"
        resolved, warning = session_mod.resolve_dir(target)
        self.assertEqual(resolved, target)
        self.assertIsNone(warning)

    @unittest.skipIf(os.geteuid() == 0, "root ignores permission bits")
    def test_unwritable_directory_falls_back_instead_of_failing(self):
        target = pathlib.Path(tempfile.mkdtemp()) / "readonly"
        target.mkdir()
        target.chmod(0o500)
        self.addCleanup(target.chmod, 0o700)
        resolved, warning = session_mod.resolve_dir(target)
        self.assertNotEqual(resolved, target)
        self.assertIn("cannot write to", warning)
        self.assertTrue(resolved.is_dir())

    def test_session_name_is_sanitised(self):
        directory = pathlib.Path("/tmp")
        self.assertEqual(session_mod.session_path(directory, "work").name, "work.json")
        self.assertEqual(session_mod.session_path(directory, "../../etc/passwd").name,
                         "....etcpasswd.json")
        self.assertEqual(session_mod.session_path(directory, "").name, "default.json")


if __name__ == "__main__":
    unittest.main()
