from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import chat_store
from chat_store import ChatStoreError
from csoulgpt import compaction, replies
from local_chat import (
    ChatError, DEFAULT_MODEL, ENGLISH_ONLY, ENGLISH_REMINDER, ENGLISH_RULE, MEMORY_HEADER, ReplyTruncated, SummaryCache,
    chat, chat_messages, system_prompt,
)
from terminal_input import PASTE_COMMAND, PASTE_END
from test_compaction import FakeSummarizer, tag, words


HISTORY = [{"role": "user", "content": "Say hi."}, {"role": "assistant", "content": "Hi there!"}]
KEY = "test-session-key-0123456789-abcdefghijklmno"  # the session key the handler tests' server was started with


class TempDirTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name) / "chats"  # not created yet, as on a first run
        patcher = patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop(chat_store.CHATS_ENV, None)
        os.environ.pop("OLLAMA_HOST", None)
        os.environ["CSOULGPT_RERANK_MODEL"] = "off"

    def make(self, *turns, **kwargs):
        """A chat in memory with the given (prompt, reply) turns."""
        saved = chat_store.new_chat(**{"model": "m", "source": "terminal", **kwargs})
        for prompt, reply in turns:
            chat_store.add_turn(saved, prompt, reply)
        return saved

    def files(self):
        """The files in the chats folder, without the lock file."""
        return sorted(p.name for p in self.dir.iterdir() if p.name != chat_store.LOCK_FILE) if self.dir.exists() else []


class IdAndPathTests(TempDirTests):
    def test_id_format(self):
        for _ in range(20):
            self.assertRegex(chat_store.new_chat(model="m", source="terminal")["id"], r"^\d{8}-\d{6}-[0-9a-f]{6}$")
        self.assertNotEqual(chat_store.new_id(), chat_store.new_id())

    def test_bad_ids_never_reach_a_path(self):
        outside = self.dir.parent / "x.json"
        outside.write_text("{}")
        for bad in [
            "../x", "..\\x", "..", "/etc/passwd", "C:\\Windows\\win", str(outside), "", None, 5,
            "20261213-100000-abcde", "20261213-100000-abcdeg", "20261213-100000-ABCDEF", "20261213-100000-abcdef.json",
            "20261213-100000-abcdef\n", "20261213-100000-abcdef/../x", "2026121-100000-abcdef",
        ]:
            with self.subTest(bad=bad):
                self.assertFalse(chat_store.is_valid_id(bad))
                with self.assertRaises(ChatStoreError):
                    chat_store.load_chat(self.dir, bad)
                with self.assertRaises(ChatStoreError):
                    chat_store.delete_chat(self.dir, bad)
                with self.assertRaises(ChatStoreError):
                    chat_store.save_chat(self.dir, {**self.make(), "id": bad})
        self.assertTrue(outside.exists())
        self.assertFalse(self.dir.exists())

    def test_chats_dir_order(self):
        self.assertEqual(chat_store.chats_dir(None, {}), chat_store.DEFAULT_CHATS_DIR)
        self.assertEqual(chat_store.DEFAULT_CHATS_DIR.name, "chats")
        self.assertEqual(chat_store.chats_dir(None, {chat_store.CHATS_ENV: "/from/env"}), Path("/from/env"))
        self.assertEqual(chat_store.chats_dir("/given", {chat_store.CHATS_ENV: "/from/env"}), Path("/given"))
        self.assertEqual(chat_store.chats_dir(None, {chat_store.CHATS_ENV: "  "}), chat_store.DEFAULT_CHATS_DIR)

    def test_timestamps_are_utc_iso_with_z(self):
        saved = self.make(("Hi", "Hello"))
        for stamp in (saved["created"], saved["updated"], saved["messages"][0]["time"]):
            self.assertRegex(stamp, r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")


class StoreTests(TempDirTests):
    def test_round_trip_with_non_ascii(self):
        saved = self.make(("你好，世界 🙂", "¿Qué tal? 😀 日本語"), settings={"temperature": 0.7, "max_tokens": 256, "think": True})
        chat_store.save_chat(self.dir, saved)
        self.assertEqual(chat_store.load_chat(self.dir, saved["id"]), saved)
        raw = (self.dir / f"{saved['id']}.json").read_text(encoding="utf-8")
        self.assertIn("你好，世界 🙂", raw)  # written as text, not \u escapes
        self.assertEqual(saved["format"], "csoulgpt-chat")
        self.assertEqual(saved["version"], 1)
        self.assertEqual(saved["messages"][0].keys(), {"role", "content", "time", "lookup"})
        self.assertEqual(saved["messages"][1].keys(), {"role", "content", "time", "truncated"})

    def test_write_is_atomic_and_leaves_no_temp_file(self):
        saved = self.make(("Hi", "Hello"))
        chat_store.save_chat(self.dir, saved)
        self.assertEqual(self.files(), [f"{saved['id']}.json"])
        before = (self.dir / f"{saved['id']}.json").read_bytes()
        chat_store.add_turn(saved, "More", "Reply")
        with patch("chat_store.json.dump", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                chat_store.save_chat(self.dir, saved)
        self.assertEqual(self.files(), [f"{saved['id']}.json"])
        self.assertEqual((self.dir / f"{saved['id']}.json").read_bytes(), before)
        self.assertEqual(len(chat_store.load_chat(self.dir, saved["id"])["messages"]), 2)

    def test_a_failure_while_writing_the_first_file_leaves_nothing(self):
        saved = self.make(("Hi", "Hello"))
        with patch("chat_store.os.replace", side_effect=PermissionError("no")) as replace, patch("chat_store.time.sleep"):
            with self.assertRaises(OSError):
                chat_store.save_chat(self.dir, saved)
        self.assertEqual(replace.call_count, chat_store.REPLACE_TRIES)
        self.assertEqual(self.files(), [])

    def test_a_save_reaches_the_disk_before_it_replaces_the_file(self):
        calls = []
        real_fsync, real_replace = os.fsync, os.replace

        def fsync(descriptor):
            calls.append("fsync")
            real_fsync(descriptor)

        def replace(*paths):
            calls.append("replace")
            real_replace(*paths)

        with patch("chat_store.os.fsync", side_effect=fsync), patch("chat_store.os.replace", side_effect=replace):
            chat_store.save_chat(self.dir, self.make(("Hi", "Hello")))
        self.assertEqual(calls[:2], ["fsync", "replace"])

    @unittest.skipIf(os.name == "nt", "folder sync is Linux and macOS only")
    def test_a_folder_sync_error_after_the_replace_still_counts_as_saved(self):
        recorder = chat_store.Recorder(self.dir, model="m", settings={})
        real_open = os.open

        def open_failing_on_folders(path, flags, *rest):
            if os.path.isdir(path):
                raise OSError(5, "Input/output error")
            return real_open(path, flags, *rest)

        with patch("chat_store.os.open", side_effect=open_failing_on_folders), redirect_stderr(io.StringIO()) as errors:
            recorder.record("Private", "ok")
        self.assertEqual(errors.getvalue(), "")
        self.assertTrue(recorder.written)
        self.assertTrue(chat_store.delete_chat(self.dir, recorder.chat["id"]))
        with redirect_stderr(io.StringIO()):
            recorder.record("Later", "ok")
        self.assertEqual(chat_store.list_chats(self.dir), [])

    def test_a_folder_sync_error_is_ignored(self):
        with patch("chat_store.os.name", "posix"), patch("chat_store.os.open", side_effect=OSError(5, "EIO")):
            chat_store._sync_folder(self.dir)  # does not raise

    def test_a_briefly_locked_file_is_replaced_on_a_later_try(self):
        saved = self.make(("Hi", "Hello"))
        real = os.replace
        calls = iter([PermissionError("in use"), PermissionError("in use")])

        def replace(*paths):
            error = next(calls, None)
            if error:
                raise error
            real(*paths)

        with patch("chat_store.os.replace", side_effect=replace), patch("chat_store.time.sleep"):
            chat_store.save_chat(self.dir, saved)
        self.assertEqual(self.files(), [f"{saved['id']}.json"])

    def test_a_new_chat_never_replaces_another_file_with_its_id(self):
        first = self.make(("First", "r"))
        chat_store.save_chat(self.dir, first)
        second = self.make(("Second", "r"))
        second["id"] = first["id"]
        chat_store.save_chat(self.dir, second, new=True)
        self.assertNotEqual(second["id"], first["id"])
        self.assertEqual(chat_store.load_chat(self.dir, first["id"])["title"], "First")
        self.assertEqual(len(self.files()), 2)

    @unittest.skipIf(os.name == "nt", "POSIX file modes")
    def test_files_are_private_on_posix(self):
        saved = self.make(("Hi", "Hello"))
        chat_store.save_chat(self.dir, saved)
        self.assertEqual(self.dir.stat().st_mode & 0o777, 0o700)
        self.assertEqual((self.dir / f"{saved['id']}.json").stat().st_mode & 0o777, 0o600)

    def test_text_that_cannot_be_encoded_is_a_value_error_and_leaves_no_file(self):
        saved = self.make(("Hi \ud800", "Hello"))
        with self.assertRaises(ValueError):
            chat_store.save_chat(self.dir, saved)
        self.assertEqual(self.files(), [])

    def test_list_is_newest_first_and_skips_bad_files(self):
        old, new = self.make(("Old one", "r")), self.make(("New one", "r"))
        old["updated"], new["updated"] = "2026-01-01T00:00:00Z", "2026-02-01T00:00:00Z"
        chat_store.save_chat(self.dir, old)
        chat_store.save_chat(self.dir, new)
        (self.dir / "20260101-000000-aaaaaa.json").write_text("{not json", encoding="utf-8")
        (self.dir / "20260101-000000-bbbbbb.json").write_bytes(b"\xff\xfe\x00")
        (self.dir / "20260101-000000-cccccc.json").write_text(json.dumps({"format": "other", "version": 1}), encoding="utf-8")
        (self.dir / "notes.json").write_text("{}", encoding="utf-8")
        (self.dir / "readme.txt").write_text("hi", encoding="utf-8")
        (self.dir / "20260101-000000-dddddd.json").write_text(
            json.dumps({**new, "id": "20260101-000000-dddddd", "updated": 5}), encoding="utf-8",
        )
        found = chat_store.list_chats(self.dir)
        self.assertEqual([item["id"] for item in found], [new["id"], old["id"]])
        self.assertEqual(found[0], {
            "id": new["id"], "title": "New one", "created": new["created"], "updated": "2026-02-01T00:00:00Z",
            "source": "terminal", "model": "m", "messages": 2,
        })

    def test_list_of_a_missing_folder_is_empty(self):
        self.assertEqual(chat_store.list_chats(self.dir), [])

    def test_list_status_of_a_missing_folder_is_empty_and_not_a_problem(self):
        self.assertEqual(chat_store.list_status(self.dir), ([], None, 0))
        self.assertFalse(self.dir.exists())  # looking never creates the folder

    def test_list_status_counts_damaged_files_but_not_tombstones_or_other_files(self):
        good = self.make(("Hi", "Hello"))
        chat_store.save_chat(self.dir, good)
        gone = self.make(("Bye", "Gone"))
        chat_store.save_chat(self.dir, gone)
        chat_store.delete_chat(self.dir, gone["id"])
        (self.dir / "20260101-000000-aaaaaa.json").write_text("{not json", encoding="utf-8")
        (self.dir / "20260101-000000-bbbbbb.json").write_bytes(b"\xff\xfe\x00")
        (self.dir / "20260101-000000-cccccc.json").write_text(json.dumps({**good, "id": "20260101-000000-cccccc", "source": 5}), encoding="utf-8")
        (self.dir / "notes.json").write_text("{}", encoding="utf-8")
        (self.dir / "readme.txt").write_text("hi", encoding="utf-8")
        listing = chat_store.list_status(self.dir)
        self.assertEqual([item["id"] for item in listing.chats], [good["id"]])
        self.assertEqual((listing.problem, listing.skipped), (None, 3))

    def test_a_file_without_a_valid_source_is_skipped_and_left_untouched(self):
        saved = self.make(("Hi", "Hello"))
        chat_store.save_chat(self.dir, saved)
        path = self.dir / f"{saved['id']}.json"
        without = {key: value for key, value in json.loads(path.read_text(encoding="utf-8")).items() if key != "source"}
        path.write_text(json.dumps(without), encoding="utf-8")
        before = path.read_bytes()
        self.assertEqual(chat_store.list_status(self.dir), ([], None, 1))
        self.assertEqual(path.read_bytes(), before)

    def test_list_status_reports_a_folder_that_cannot_be_listed(self):
        saved = self.make(("Hi", "Hello"))
        chat_store.save_chat(self.dir, saved)

        def failing_listing(error):
            def listing(path):
                yield path / f"{saved['id']}.json"
                raise error
            return listing

        for name, listing in {
            "denied": Mock(side_effect=PermissionError("denied")),
            "other": Mock(side_effect=OSError("input/output error")),
            "midway": failing_listing(OSError("network drive went away")),
        }.items():
            with self.subTest(name), patch.object(Path, "iterdir", listing):
                self.assertEqual(chat_store.list_status(self.dir), ([], "unreadable", 0))
                self.assertEqual(chat_store.list_chats(self.dir), [])
        with patch.object(Path, "glob", side_effect=AssertionError("glob hides listing errors")):
            self.assertEqual(len(chat_store.list_status(self.dir).chats), 1)

    def test_a_file_where_the_folder_should_be_is_unreadable_not_empty(self):
        self.dir.write_text("a file, not a folder", encoding="utf-8")
        self.assertEqual(chat_store.list_status(self.dir), ([], "unreadable", 0))

    def test_listing_a_folder_changes_nothing_in_it(self):
        saved = self.make(("Hi", "Hello"))
        chat_store.save_chat(self.dir, saved)
        (self.dir / "20260101-000000-aaaaaa.json").write_text("{not json", encoding="utf-8")
        snapshot = lambda: {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.dir.iterdir()}
        before = snapshot()
        chat_store.list_status(self.dir)
        chat_store.list_chats(self.dir)
        self.assertEqual(snapshot(), before)

    def test_delete(self):
        saved = self.make(("Hi", "Hello"))
        chat_store.save_chat(self.dir, saved)
        self.assertTrue(chat_store.delete_chat(self.dir, saved["id"]))
        self.assertFalse(chat_store.delete_chat(self.dir, saved["id"]))
        self.assertFalse(chat_store.delete_chat(self.dir.parent / "nowhere", saved["id"]))
        self.assertEqual(chat_store.list_chats(self.dir), [])

    def test_a_deleted_id_is_never_written_again(self):
        saved = self.make(("Hi", "Hello"))
        chat_store.save_chat(self.dir, saved)
        chat_store.delete_chat(self.dir, saved["id"])
        self.assertEqual(self.files(), [f"{saved['id']}.json"])
        left = (self.dir / f"{saved['id']}.json").read_text(encoding="utf-8")
        self.assertNotIn("Hi", left)  # no text from the chat
        self.assertNotIn("Hello", left)
        self.assertIs(json.loads(left)["deleted"], True)
        with self.assertRaises(chat_store.ChatDeleted):
            chat_store.load_chat(self.dir, saved["id"])
        self.assertFalse(chat_store.delete_chat(self.dir, saved["id"]))  # already deleted
        with self.assertRaises(chat_store.ChatDeleted):
            chat_store.save_chat(self.dir, saved)
        self.assertEqual(chat_store.list_chats(self.dir), [])
        again = self.make(("New", "r"))
        again["id"] = saved["id"]
        chat_store.save_chat(self.dir, again, new=True)  # a new chat with that id gets another one
        self.assertNotEqual(again["id"], saved["id"])

    def test_a_delete_from_another_program_waits_for_a_save_and_then_wins(self):
        saved = self.make(("Hi", "Hello"))
        chat_store.save_chat(self.dir, saved)
        chat_store.add_turn(saved, "More", "r")
        with chat_store.locked(self.dir):  # this program is in the middle of a save
            deleting = subprocess.Popen(
                [sys.executable, "-B", "main.py", "chats", "delete", saved["id"], "--chats", str(self.dir)],
                cwd=Path(chat_store.__file__).parent, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            time.sleep(0.5)
            self.assertIsNone(deleting.poll())  # it waits for the lock
            self.assertEqual(self.files(), [f"{saved['id']}.json"])
        out, err = deleting.communicate(timeout=30)
        self.assertEqual((deleting.returncode, out.strip(), err), (0, f"Deleted {saved['id']}.", ""))
        with self.assertRaises(chat_store.ChatDeleted):
            chat_store.save_chat(self.dir, saved)
        self.assertEqual(chat_store.list_chats(self.dir), [])

    def test_another_program_holding_the_folder_lock_makes_a_save_wait(self):
        saved = self.make(("Hi", "Hello"))
        ready = self.dir.parent / "locked"
        holder = subprocess.Popen([
            sys.executable, "-B", "-c",
            "import sys, time, chat_store\n"
            "from pathlib import Path\n"
            "with chat_store.locked(Path(sys.argv[1])):\n"
            "    Path(sys.argv[2]).touch()\n"
            "    time.sleep(1.0)\n",
            str(self.dir), str(ready),
        ], cwd=Path(chat_store.__file__).parent)
        self.addCleanup(holder.wait)
        deadline = time.monotonic() + 20
        while not ready.exists():
            self.assertLess(time.monotonic(), deadline, "the other program never took the lock")
            time.sleep(0.02)
        started = time.monotonic()
        chat_store.save_chat(self.dir, saved)
        self.assertGreater(time.monotonic() - started, 0.5)
        self.assertEqual(holder.wait(timeout=20), 0)
        self.assertEqual(self.files(), [f"{saved['id']}.json"])

    def test_the_lock_can_be_held_around_a_save(self):
        saved = self.make(("Hi", "Hello"))
        with chat_store.locked(self.dir):
            chat_store.save_chat(self.dir, saved)  # takes it again without waiting
            with chat_store.locked(self.dir):
                chat_store.save_chat(self.dir, saved)
        self.assertEqual(self.files(), [f"{saved['id']}.json"])

    def test_a_stop_flag_ends_the_wait_for_a_lock_this_program_holds(self):
        taken, release = threading.Event(), threading.Event()

        def hold():
            with chat_store.locked(self.dir):
                taken.set()
                release.wait(10)

        holder = threading.Thread(target=hold)
        holder.start()
        self.addCleanup(holder.join)
        self.addCleanup(release.set)
        self.assertTrue(taken.wait(10))
        stop = threading.Event()
        threading.Timer(0.3, stop.set).start()
        started = time.monotonic()
        with self.assertRaises(chat_store.LockCancelled):
            with chat_store.locked(self.dir, cancelled=stop.is_set):
                self.fail("the lock was taken although another thread holds it")
        self.assertLess(time.monotonic() - started, 3)
        release.set()
        holder.join(timeout=10)
        with chat_store.locked(self.dir, cancelled=lambda: False):  # free again, and nothing was left held
            self.assertEqual(chat_store._lock_depth, 1)
        self.assertEqual(chat_store._lock_depth, 0)

    def test_a_stop_flag_ends_the_wait_for_a_lock_another_program_holds(self):
        ready, release = self.dir.parent / "ready", self.dir.parent / "release"
        holder = subprocess.Popen([
            sys.executable, "-B", "-c",
            "import sys, time, chat_store\n"
            "from pathlib import Path\n"
            "with chat_store.locked(Path(sys.argv[1])):\n"
            "    Path(sys.argv[2]).touch()\n"
            "    end = time.monotonic() + 15\n"
            "    while time.monotonic() < end and not Path(sys.argv[3]).exists():\n"
            "        time.sleep(0.02)\n",
            str(self.dir), str(ready), str(release),
        ], cwd=Path(chat_store.__file__).parent)
        self.addCleanup(holder.wait)
        self.addCleanup(release.touch)
        deadline = time.monotonic() + 20
        while not ready.exists():
            self.assertLess(time.monotonic(), deadline, "the other program never took the lock")
            time.sleep(0.02)
        stop = threading.Event()
        threading.Timer(0.3, stop.set).start()
        started = time.monotonic()
        with self.assertRaises(chat_store.LockCancelled):
            with chat_store.locked(self.dir, cancelled=stop.is_set):
                self.fail("the lock was taken although another program holds it")
        self.assertLess(time.monotonic() - started, 3)
        self.assertEqual(chat_store._lock_depth, 0)
        release.touch()
        self.assertEqual(holder.wait(timeout=20), 0)
        with chat_store.locked(self.dir, cancelled=lambda: False):  # the lock is taken once it is free
            pass

    def test_a_delete_removes_what_a_killed_save_left_behind(self):
        saved = self.make(("Private words", "r"))
        chat_store.save_chat(self.dir, saved)
        leftover = self.dir / f"{saved['id']}.0badf00d.tmp"
        leftover.write_text(json.dumps(saved), encoding="utf-8")  # a save killed before its replace
        self.assertTrue(chat_store.delete_chat(self.dir, saved["id"]))
        self.assertFalse(leftover.exists())
        self.assertNotIn("Private words", "".join(p.read_text(encoding="utf-8") for p in self.dir.iterdir()))

    def test_a_killed_first_save_leaves_no_text_after_the_next_save_or_delete(self):
        self.dir.mkdir()
        never_saved = "20260101-000000-aaaaaa"
        leftover = self.dir / f"{never_saved}.0badf00d.tmp"
        for clean_up in ("delete", "save"):
            with self.subTest(clean_up=clean_up):
                leftover.write_text('{"messages": "Private words"}', encoding="utf-8")
                if clean_up == "delete":
                    self.assertFalse(chat_store.delete_chat(self.dir, never_saved))  # there is no chat to delete
                else:
                    chat_store.save_chat(self.dir, self.make(("Other", "r")))
                self.assertFalse(leftover.exists())
        (self.dir / "notes.tmp").write_text("not ours", encoding="utf-8")
        chat_store.save_chat(self.dir, self.make(("Other", "r")))
        self.assertTrue((self.dir / "notes.tmp").exists())  # only files named like the app's own are removed

    def test_a_leftover_another_program_has_open_never_blocks_a_save_or_delete(self):
        self.dir.mkdir()
        leftover = self.dir / "20260101-000000-aaaaaa.0badf00d.tmp"
        leftover.write_text("{}", encoding="utf-8")
        real_unlink = Path.unlink

        def unlink_unless_open(path, *args, **kwargs):
            if path == leftover:
                raise PermissionError("in use")
            return real_unlink(path, *args, **kwargs)

        saved = self.make(("Hi", "Hello"))
        with patch.object(Path, "unlink", autospec=True, side_effect=unlink_unless_open):
            chat_store.save_chat(self.dir, saved)
            self.assertTrue(chat_store.delete_chat(self.dir, saved["id"]))
        self.assertTrue(leftover.exists())
        chat_store.save_chat(self.dir, self.make(("Later", "r")))
        self.assertFalse(leftover.exists())  # removed once it is free

    def test_a_delete_fails_while_its_own_leftover_is_open(self):
        saved = self.make(("Private words", "r"))
        chat_store.save_chat(self.dir, saved)
        leftover = self.dir / f"{saved['id']}.0badf00d.tmp"
        leftover.write_text("Private words", encoding="utf-8")
        real_unlink = Path.unlink

        def unlink_unless_open(path, *args, **kwargs):
            if path == leftover:
                raise PermissionError("in use")
            return real_unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", autospec=True, side_effect=unlink_unless_open), patch("chat_store.time.sleep"):
            with self.assertRaises(PermissionError):
                chat_store.delete_chat(self.dir, saved["id"])
        self.assertEqual(chat_store.load_chat(self.dir, saved["id"])["title"], "Private words")  # not reported deleted
        self.assertTrue(chat_store.delete_chat(self.dir, saved["id"]))  # once it is free
        self.assertFalse(leftover.exists())

    def test_a_save_that_cannot_read_the_file_fails_instead_of_guessing(self):
        saved = self.make(("Hi", "Hello"))
        chat_store.save_chat(self.dir, saved)
        chat_store.delete_chat(self.dir, saved["id"])
        with patch.object(Path, "read_text", side_effect=PermissionError("locked by another program")),                 patch("chat_store.time.sleep"):
            with self.assertRaises(PermissionError):
                chat_store.save_chat(self.dir, saved)
        with self.assertRaises(chat_store.ChatDeleted):
            chat_store.load_chat(self.dir, saved["id"])  # still deleted

    def test_a_failed_delete_keeps_the_chat_savable(self):
        saved = self.make(("Hi", "Hello"))
        chat_store.save_chat(self.dir, saved)
        with patch("chat_store.os.replace", side_effect=PermissionError("in use")), patch("chat_store.time.sleep"):
            with self.assertRaises(PermissionError):
                chat_store.delete_chat(self.dir, saved["id"])
        self.assertEqual(self.files(), [f"{saved['id']}.json"])
        chat_store.save_chat(self.dir, saved)

    def test_delete_never_removes_a_file_that_is_not_a_saved_chat(self):
        self.dir.mkdir()
        other = self.dir / "20260101-000000-aaaaaa.json"
        for content in ('{"some": "other data"}', "{broken"):
            with self.subTest(content=content):
                other.write_text(content, encoding="utf-8")
                with self.assertRaises(ChatStoreError):
                    chat_store.delete_chat(self.dir, "20260101-000000-aaaaaa")
                self.assertTrue(other.exists())

    def test_load_errors(self):
        saved = self.make(("Hi", "Hello"))
        with self.assertRaises(ChatStoreError):  # missing
            chat_store.load_chat(self.dir, saved["id"])
        self.dir.mkdir()
        path = self.dir / f"{saved['id']}.json"
        for content, why in [
            ("{broken", "bad JSON"), (json.dumps([1]), "not an object"),
            (json.dumps({**saved, "version": 2}), "newer version"), (json.dumps({**saved, "version": "1"}), "string version"),
            (json.dumps({**saved, "format": "other"}), "other format"),
            (json.dumps({**saved, "id": "20260101-000000-aaaaaa"}), "id does not match the file"),
            (json.dumps({**saved, "messages": "x"}), "messages not a list"),
            (json.dumps({**saved, "updated": 5}), "number for a time"),
            (json.dumps({**saved, "model": 5}), "number for the model"),
            (json.dumps({**saved, "title": None}), "no title"),
            (json.dumps({**saved, "replay_of": 5}), "number for replay_of"),
            (json.dumps({**saved, "settings": []}), "settings not an object"),
            (json.dumps({**saved, "messages": saved["messages"][:1]}), "odd number of messages"),
            (json.dumps({**saved, "messages": saved["messages"][::-1]}), "roles out of order"),
            (json.dumps({**saved, "messages": [saved["messages"][0], {"role": "assistant", "content": 5}]}), "content not text"),
            (json.dumps({**saved, "messages": [1, 2]}), "messages not objects"),
            (json.dumps({**saved, "messages": [{**saved["messages"][0], "lookup": "false"}, saved["messages"][1]]}), "lookup as text"),
            (json.dumps({**saved, "messages": [{**saved["messages"][0], "language": 1}, saved["messages"][1]]}), "language as a number"),
            (json.dumps({**saved, "language": 5}), "a saved language that is not text"),
            (json.dumps({**saved, "messages": [saved["messages"][0], {**saved["messages"][1], "truncated": 1}]}), "truncated as a number"),
            ("[" * 100000 + "]" * 100000, "nested too deep"),
        ]:
            with self.subTest(why=why):
                path.write_text(content, encoding="utf-8")
                with self.assertRaises(ChatStoreError):
                    chat_store.load_chat(self.dir, saved["id"])
        path.write_bytes(b"\xff\xfe")
        with self.assertRaises(ChatStoreError):
            chat_store.load_chat(self.dir, saved["id"])

    def test_folder_is_created_on_first_save(self):
        self.assertFalse(self.dir.exists())
        chat_store.save_chat(self.dir, self.make(("Hi", "Hello")))
        self.assertTrue(self.dir.is_dir())


class DeleteSourceTests(TempDirTests):
    def save(self, **kwargs):
        saved = self.make(("Hi", "Hello"), **kwargs)
        chat_store.save_chat(self.dir, saved, new=True)
        return saved, self.dir / f"{saved['id']}.json"

    def test_delete_with_a_source_leaves_a_chat_made_elsewhere_untouched(self):
        saved, path = self.save(source="terminal")
        before = (path.read_bytes(), path.stat().st_mtime_ns)
        with self.assertRaises(ChatStoreError):
            chat_store.delete_chat(self.dir, saved["id"], source="browser")
        self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)

    def test_delete_with_a_source_deletes_a_chat_made_there_and_without_one_deletes_any(self):
        browser, _ = self.save(source="browser")
        terminal, _ = self.save(source="terminal")
        self.assertTrue(chat_store.delete_chat(self.dir, browser["id"], source="browser"))
        self.assertFalse(chat_store.delete_chat(self.dir, browser["id"], source="browser"))  # already deleted
        self.assertTrue(chat_store.delete_chat(self.dir, terminal["id"]))
        self.assertEqual(chat_store.list_chats(self.dir), [])

    def test_a_refused_delete_leaves_a_killed_saves_leftover_alone(self):
        saved, path = self.save(source="terminal")
        leftover = self.dir / f"{saved['id']}.0123abcd.tmp"
        leftover.write_text("terminal text", encoding="utf-8")
        with self.assertRaises(ChatStoreError):
            chat_store.delete_chat(self.dir, saved["id"], source="browser")
        self.assertTrue(leftover.exists())
        self.assertTrue(chat_store.delete_chat(self.dir, saved["id"]))  # the command line still cleans it up
        self.assertFalse(leftover.exists())

    def test_the_source_is_checked_while_the_folder_lock_is_held(self):
        saved, _ = self.save(source="terminal")
        depths = []
        real = chat_store.load_chat

        def spying(*args, **kwargs):
            depths.append(chat_store._lock_depth)
            return real(*args, **kwargs)

        with patch("chat_store.load_chat", spying), self.assertRaises(ChatStoreError):
            chat_store.delete_chat(self.dir, saved["id"], source="browser")
        self.assertEqual(depths, [1])


def icacls(path):
    """The access list of a folder as icacls prints it, without the folder's own path."""
    result = subprocess.run(["icacls", str(path)], capture_output=True, text=True, check=True)
    return result.stdout.replace(str(path), "")


@unittest.skipUnless(os.name == "nt", "Windows access lists")
class PrivateFolderTests(TempDirTests):
    OPEN_TO_OTHERS = re.compile(r"BUILTIN\\Users|Everyone|Authenticated Users")

    def test_a_new_chats_folder_and_its_new_parents_are_private(self):
        nested = self.dir / "a" / "b" / "chats"
        with chat_store.locked(nested):
            pass
        for folder in (nested,):
            access = icacls(folder)
            self.assertIsNone(self.OPEN_TO_OTHERS.search(access), access)
            self.assertIn(r"NT AUTHORITY\SYSTEM:(OI)(CI)(F)", access)
            self.assertIn(r"BUILTIN\Administrators:(OI)(CI)(F)", access)
            self.assertIn("OWNER RIGHTS:(OI)(CI)(F)", access)
            self.assertNotIn("(I)", access)  # nothing is inherited from the parent folder
        self.assertTrue(nested.parent.is_dir())  # the parents are made as before

    def test_files_in_the_new_folder_work_and_are_private_too(self):
        saved = self.make(("Hi", "Hello"))
        chat_store.save_chat(self.dir, saved, new=True)
        self.assertEqual(chat_store.load_chat(self.dir, saved["id"])["messages"][0]["content"], "Hi")
        access = icacls(self.dir / f"{saved['id']}.json")
        self.assertIsNone(self.OPEN_TO_OTHERS.search(access), access)
        self.assertEqual(chat_store.delete_chat(self.dir, saved["id"]), True)

    def test_an_existing_folder_is_left_exactly_as_it_was(self):
        self.dir.mkdir(parents=True)
        subprocess.run(["icacls", str(self.dir), "/grant", "*S-1-5-32-545:(OI)(CI)R"], capture_output=True, check=True)
        before = icacls(self.dir)
        self.assertIn(r"BUILTIN\Users", before)
        errors = io.StringIO()
        with redirect_stderr(errors), chat_store.locked(self.dir):
            pass
        self.assertEqual(icacls(self.dir), before)
        self.assertEqual(errors.getvalue(), "")
        self.assertFalse(chat_store._create_private_directory(self.dir))  # also when the folder appears just before it is made
        self.assertEqual(icacls(self.dir), before)

    def test_a_path_that_is_a_file_still_fails_as_before(self):
        self.dir.parent.mkdir(parents=True, exist_ok=True)
        self.dir.write_text("not a folder", encoding="utf-8")
        with self.assertRaises(OSError), chat_store.locked(self.dir):
            pass
        self.assertEqual(self.dir.read_text(encoding="utf-8"), "not a folder")

    def test_a_refused_private_folder_is_made_the_usual_way_and_warned_once(self):
        errors = io.StringIO()
        with patch.object(chat_store, "_private_folder_warned", False), redirect_stderr(errors), \
                patch.object(chat_store, "_create_private_directory", side_effect=OSError("access denied")) as create:
            for name in ("first", "second"):
                with chat_store.locked(self.dir / name):
                    pass
        self.assertEqual(create.call_count, 2)
        self.assertTrue((self.dir / "first").is_dir() and (self.dir / "second").is_dir())
        warning = "Could not make the chats folder private to this user: access denied"
        self.assertEqual(errors.getvalue(), warning + "\n")

    def test_the_security_descriptor_is_the_planned_one(self):
        self.assertEqual(chat_store.PRIVATE_FOLDER_SDDL, "D:P(A;OICI;FA;;;OW)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)")


@unittest.skipIf(os.name == "nt", "Windows makes private folders")
class OtherSystemsFolderTests(TempDirTests):
    def test_the_folder_is_made_with_mkdir_and_no_private_call(self):
        with patch.object(chat_store, "_create_private_directory") as create, chat_store.locked(self.dir / "a" / "chats"):
            pass
        create.assert_not_called()
        self.assertTrue((self.dir / "a" / "chats").is_dir())


class TurnTests(TempDirTests):
    def test_turn_id_cannot_replace_an_unrelated_reply(self):
        saved = self.make()
        chat_store.add_turn(saved, "First", "Original", turn_id="t1")
        chat_store.add_turn(saved, "Second", "Latest", turn_id="t2")
        before = json.dumps(saved)
        with self.assertRaises(chat_store.ChatStoreError):
            chat_store.add_turn(saved, "First", "Replacement", turn_id="t1")
        with self.assertRaises(chat_store.ChatStoreError):
            chat_store.add_turn(saved, "Different prompt", "Replacement", turn_id="t2")
        self.assertEqual(json.dumps(saved), before)

    def test_title_is_the_first_line_cut_at_sixty(self):
        for prompt, title in [
            ("  Hello there\nsecond line  ", "Hello there"),
            ("\n\n  Later line\nmore", "Later line"),
            ("x" * 60, "x" * 60),
            ("x" * 61, "x" * 59 + "…"),
            ("你" * 70, "你" * 59 + "…"),
        ]:
            with self.subTest(prompt=prompt[:10]):
                saved = self.make((prompt, "r"))
                self.assertEqual(saved["title"], title)
                self.assertLessEqual(len(saved["title"]), 60)
        self.assertEqual(chat_store.new_chat(model="m", source="browser")["title"], "")

    def test_the_title_comes_from_the_first_turn_only(self):
        self.assertEqual(self.make(("First", "r"), ("Second", "r"))["title"], "First")

    def test_the_latest_truncated_turn_can_be_extended(self):
        saved = self.make()
        chat_store.add_turn(saved, "Tell a story", "Once upon", truncated=True, turn_id="t1")
        self.assertEqual((saved["messages"][0]["turn"], saved["messages"][1]["truncated"]), ("t1", True))
        # Continued and cut off again: still one reply, still marked.
        chat_store.add_turn(saved, "Tell a story", "Once upon\na time, far", truncated=True, turn_id="t1", partial="Once upon")
        self.assertEqual(len(saved["messages"]), 2)
        self.assertTrue(saved["messages"][1]["truncated"])
        chat_store.add_turn(saved, "Tell a story", "Once upon\na time, far\naway.", turn_id="t1", partial="Once upon\na time, far")
        self.assertEqual(len(saved["messages"]), 2)
        self.assertEqual(saved["messages"][1]["content"], "Once upon\na time, far\naway.")
        self.assertFalse(saved["messages"][1]["truncated"])
        self.assertNotIn("language", saved["messages"][0])

    def test_a_continuation_cannot_shorten_the_saved_reply(self):
        saved = self.make()
        chat_store.add_turn(saved, "6 times 7?", "42. Here is why:", truncated=True, turn_id="t1")
        with self.assertRaises(chat_store.TurnConflict):
            chat_store.add_turn(saved, "6 times 7?", "42", turn_id="t1", partial="42. Here is why:")
        self.assertEqual((saved["messages"][1]["content"], saved["messages"][1]["truncated"]), ("42. Here is why:", True))

    def test_a_restart_with_the_same_text_cannot_clear_the_cut_off_mark(self):
        saved = self.make()
        chat_store.add_turn(saved, "6 times 7?", "42", truncated=True, turn_id="t1")
        with self.assertRaises(chat_store.TurnConflict):
            chat_store.add_turn(saved, "6 times 7?", "42", turn_id="t1")
        self.assertTrue(saved["messages"][1]["truncated"])

    def test_the_same_prompt_in_another_turn_is_a_new_exchange(self):
        saved = self.make()
        chat_store.add_turn(saved, "Story", "Cut", truncated=True, turn_id="t1")
        chat_store.add_turn(saved, "Story", "Whole", turn_id="t2")
        chat_store.add_turn(saved, "Story", "Again")  # the terminal has no turn ids
        self.assertEqual([m["content"] for m in saved["messages"]], ["Story", "Cut", "Story", "Whole", "Story", "Again"])
        self.assertNotIn("turn", saved["messages"][4])

    def test_updated_moves_forward(self):
        saved = self.make(("Hi", "Hello"))
        saved["updated"] = "2000-01-01T00:00:00Z"
        chat_store.add_turn(saved, "More", "r")
        self.assertGreater(saved["updated"], "2000-01-01T00:00:00Z")


VALID_ENTRY = {"key": "a" * 64, "model": "m", "start": 0, "end": 3, "text": "They discussed alpha.", "version": 1}


class SummaryStoreTests(TempDirTests):
    def test_well_formed_entries_are_read_and_the_rest_ignored(self):
        saved = self.make(("Hi", "Hello"))
        saved["summaries"] = [
            VALID_ENTRY, "junk", None, 5, {}, {**VALID_ENTRY, "key": "short"}, {**VALID_ENTRY, "key": "A" * 64},
            {**VALID_ENTRY, "model": 3}, {**VALID_ENTRY, "text": "  "}, {**VALID_ENTRY, "text": 7},
            {**VALID_ENTRY, "start": -1}, {**VALID_ENTRY, "start": 3}, {**VALID_ENTRY, "end": 2.5}, {**VALID_ENTRY, "start": True},
        ]
        self.assertEqual(chat_store.valid_summaries(saved), [VALID_ENTRY])

    def test_a_damaged_summaries_field_never_makes_a_chat_unreadable(self):
        for damaged in ("junk", 5, None, {"key": "x"}, ["junk"], [[]], [{"key": 1, "start": "a"}]):
            with self.subTest(damaged=damaged):
                saved = self.make(("Hi", "Hello"))
                saved["summaries"] = damaged
                chat_store.save_chat(self.dir, saved, new=True)
                loaded = chat_store.load_chat(self.dir, saved["id"])
                self.assertEqual(loaded["messages"], saved["messages"])
                self.assertEqual(chat_store.valid_summaries(loaded), [])
                self.assertEqual([item["id"] for item in chat_store.list_chats(self.dir)].count(saved["id"]), 1)
                chat_store.delete_chat(self.dir, saved["id"])

    def test_a_chat_without_the_field_has_none_and_the_field_is_optional(self):
        saved = self.make(("Hi", "Hello"))
        self.assertNotIn("summaries", saved)
        self.assertEqual(chat_store.valid_summaries(saved), [])
        self.assertEqual(chat_store.valid_summaries("not a chat"), [])

    def test_add_summaries_dedupes_by_key_and_never_touches_the_messages(self):
        saved = self.make(("Hi", "Hello"), ("More", "Sure"))
        before = json.dumps(saved["messages"], sort_keys=True)
        other = {**VALID_ENTRY, "key": "b" * 64, "start": 3, "end": 5}
        self.assertEqual(chat_store.add_summaries(saved, [VALID_ENTRY, other, VALID_ENTRY, "junk", {**VALID_ENTRY, "key": "x"}]), 2)
        self.assertEqual(chat_store.add_summaries(saved, [VALID_ENTRY, other]), 0)
        self.assertEqual(saved["summaries"], [VALID_ENTRY, other])
        self.assertEqual(json.dumps(saved["messages"], sort_keys=True), before)
        saved["summaries"] = "damaged"
        self.assertEqual(chat_store.add_summaries(saved, [VALID_ENTRY]), 1)
        self.assertEqual(saved["summaries"], [VALID_ENTRY])

    def test_the_entries_are_copied(self):
        saved = self.make(("Hi", "Hello"))
        chat_store.add_summaries(saved, [VALID_ENTRY])
        saved["summaries"][0]["text"] = "changed"
        self.assertEqual(VALID_ENTRY["text"], "They discussed alpha.")

    def test_summaries_are_saved_with_the_chat_and_a_later_save_keeps_them(self):
        saved = self.make(("Hi", "Hello"))
        chat_store.add_summaries(saved, [VALID_ENTRY])
        chat_store.save_chat(self.dir, saved, new=True)
        loaded = chat_store.load_chat(self.dir, saved["id"])
        chat_store.add_turn(loaded, "Next", "Sure")
        chat_store.save_chat(self.dir, loaded)
        self.assertEqual(chat_store.load_chat(self.dir, saved["id"])["summaries"], [VALID_ENTRY])

    def test_the_recorder_saves_summaries_beside_the_messages(self):
        recorder = chat_store.Recorder(self.dir, model="m", settings={})
        recorder.record("Hi", "Hello")
        recorder.record("More", "Sure", summaries=[VALID_ENTRY, "junk"])
        recorder.record("Again", "Yes", summaries=[VALID_ENTRY])
        loaded = chat_store.load_chat(self.dir, recorder.chat["id"])
        self.assertEqual(loaded["summaries"], [VALID_ENTRY])
        self.assertEqual([m["content"] for m in loaded["messages"]], ["Hi", "Hello", "More", "Sure", "Again", "Yes"])


class ReplayInputsTests(TempDirTests):
    def inputs(self, *turns):
        saved = self.make()
        for prompt, lookup in turns:
            chat_store.add_turn(saved, prompt, "reply", lookup=lookup)
        return chat_store.replay_inputs(saved)

    def test_plain_prompts_are_sent_as_they_are(self):
        self.assertEqual(self.inputs(("Hi", False), ("How are you?", False)), ["Hi", "How are you?"])

    def test_a_language_an_old_chat_was_saved_with_is_ignored(self):
        saved = self.make()
        saved["language"] = "es"  # as an older version wrote it
        for prompt, language in (("Hola", "es"), ("Otra", "es"), ("Back", "en"), ("你好", "zh")):
            chat_store.add_turn(saved, prompt, "reply")
            saved["messages"][-2]["language"] = language
        self.assertEqual(chat_store.replay_inputs(saved), ["Hola", "Otra", "Back", "你好"])

    def test_lookups(self):
        self.assertEqual(self.inputs(("What is a\n  bike?", True)), ["/lookup What is a\n  bike?"])

    def test_multi_line_and_slash_prompts_are_one_paste_item(self):
        text = "line one\n  line two\n\n/end\nline five"
        self.assertEqual(self.inputs((text, False)), [PASTE_COMMAND, text, PASTE_END])
        self.assertEqual(self.inputs(("/exit", False)), [PASTE_COMMAND, "/exit", PASTE_END])
        self.assertEqual(self.inputs(("/lookup tricky", False)), [PASTE_COMMAND, "/lookup tricky", PASTE_END])
        self.assertEqual(self.inputs(("  /reset", False)), [PASTE_COMMAND, "  /reset", PASTE_END])
        self.assertEqual(self.inputs((PASTE_END, False)), [PASTE_END])  # the chat sends /end as text
        self.assertEqual(self.inputs((" /end", False)), [PASTE_COMMAND, " /end", PASTE_END])
        self.assertEqual(self.inputs(("  keep spaces ", False)), [PASTE_COMMAND, "  keep spaces ", PASTE_END])

    def test_assistant_messages_are_not_replayed(self):
        saved = self.make(("A", "answer one"), ("B", "answer two"))
        self.assertEqual(chat_store.replay_inputs(saved), ["A", "B"])
        self.assertEqual(chat_store.replay_inputs(self.make()), [])


class RecorderTests(TempDirTests):
    def recorder(self, **kwargs):
        return chat_store.Recorder(self.dir, **{
            "model": "m", "settings": {"temperature": 0.7, "max_tokens": 256, "think": True}, **kwargs,
        })

    def test_nothing_is_written_before_the_first_turn(self):
        recorder = self.recorder()
        recorder.start_over()
        self.assertIsNone(recorder.chat)
        self.assertFalse(self.dir.exists())

    def test_turns_go_to_one_file(self):
        recorder = self.recorder(replay_of="20260101-000000-aaaaaa")
        recorder.record("Say hi.", "Hi there!")
        first_id = recorder.chat["id"]
        recorder.record("Next", "Sure", lookup=True)
        recorder.record("Cut", "Par", truncated=True)
        self.assertEqual(recorder.chat["id"], first_id)
        self.assertEqual(self.files(), [f"{first_id}.json"])
        saved = chat_store.load_chat(self.dir, first_id)
        self.assertEqual([m["content"] for m in saved["messages"]], ["Say hi.", "Hi there!", "Next", "Sure", "Cut", "Par"])
        self.assertEqual([m["lookup"] for m in saved["messages"][::2]], [False, True, False])
        self.assertEqual([m["truncated"] for m in saved["messages"][1::2]], [False, False, True])
        self.assertEqual((saved["source"], saved["model"], saved["replay_of"]), ("terminal", "m", "20260101-000000-aaaaaa"))
        self.assertEqual(saved["settings"], {"temperature": 0.7, "max_tokens": 256, "think": True})

    def test_start_over_begins_a_new_file(self):
        recorder = self.recorder()
        recorder.record("A", "a")
        first_id = recorder.chat["id"]
        recorder.start_over()
        recorder.record("A", "a")  # the same exchange again still gets its own file
        self.assertNotEqual(recorder.chat["id"], first_id)
        self.assertEqual(len(self.files()), 2)

    def test_a_chat_deleted_while_open_is_not_saved_again_until_reset(self):
        recorder = self.recorder()
        recorder.record("Private", "ok")
        first_id = recorder.chat["id"]
        self.assertTrue(chat_store.delete_chat(self.dir, first_id))
        errors = io.StringIO()
        with redirect_stderr(errors):
            recorder.record("Later", "ok")
            recorder.record("Even later", "ok")
        self.assertEqual(errors.getvalue().count("This chat was deleted"), 1)
        self.assertEqual(chat_store.list_chats(self.dir), [])
        recorder.start_over()
        recorder.record("Fresh", "ok")
        (saved,) = [chat_store.load_chat(self.dir, item["id"]) for item in chat_store.list_chats(self.dir)]
        self.assertEqual([m["content"] for m in saved["messages"]], ["Fresh", "ok"])
        self.assertNotEqual(saved["id"], first_id)

    def test_a_file_removed_by_hand_while_a_save_waits_for_the_lock_is_not_written_again(self):
        recorder = self.recorder()
        recorder.record("Private", "ok")
        path = self.dir / f"{recorder.chat['id']}.json"
        ready = self.dir.parent / "locked"
        holder = subprocess.Popen([
            sys.executable, "-B", "-c",
            "import sys, time, chat_store; from pathlib import Path; "
            "lock = chat_store.locked(Path(sys.argv[1])); lock.__enter__(); Path(sys.argv[2]).touch(); "
            "time.sleep(1.0); Path(sys.argv[3]).unlink(); lock.__exit__(None, None, None)",
            str(self.dir), str(ready), str(path),
        ], cwd=Path(chat_store.__file__).parent)
        self.addCleanup(holder.wait)
        deadline = time.monotonic() + 20
        while not ready.exists():
            self.assertLess(time.monotonic(), deadline, "the other program never took the lock")
            time.sleep(0.02)
        with redirect_stderr(io.StringIO()):
            recorder.record("Later", "ok")  # waits, then finds the file gone
        self.assertEqual(holder.wait(timeout=20), 0)
        self.assertFalse(path.exists())

    def test_a_file_removed_by_hand_while_open_is_not_written_again(self):
        recorder = self.recorder()
        recorder.record("Private", "ok")
        (self.dir / f"{recorder.chat['id']}.json").unlink()
        with redirect_stderr(io.StringIO()):
            recorder.record("Later", "ok")
        self.assertEqual(chat_store.list_chats(self.dir), [])

    def test_a_save_failure_warns_once_keeps_the_turns_and_never_raises(self):
        self.dir.write_text("a file, not a folder")
        recorder = self.recorder()
        errors = io.StringIO()
        with redirect_stderr(errors):
            recorder.record("One", "1")
            recorder.record("Two", "2")
        self.assertEqual(errors.getvalue().count("Could not save this chat:"), 1)
        self.assertEqual(len(recorder.chat["messages"]), 4)  # kept in memory
        # Once the folder works, the next turn writes everything.
        self.dir.unlink()
        recorder.record("Three", "3")
        self.assertEqual(len(chat_store.load_chat(self.dir, recorder.chat["id"])["messages"]), 6)

    def test_a_new_chat_is_marked_english_and_its_messages_carry_no_language(self):
        recorder = self.recorder()
        recorder.record("Hola", "Hello")
        recorder.record("你好", "Hello again", lookup=True)
        saved = chat_store.load_chat(self.dir, recorder.chat["id"])
        # Always "en", so an older app that requires the field still reads the chat after a rollback.
        self.assertEqual(saved["language"], "en")
        self.assertTrue(all("language" not in message for message in saved["messages"]))
        self.assertEqual(chat_store.replay_inputs(saved), ["Hola", "/lookup 你好"])

    def test_recorder_for(self):
        self.assertIsNone(chat_store.recorder_for(SimpleNamespace()))
        self.assertIsNone(chat_store.recorder_for(SimpleNamespace(chats=None)))
        args = SimpleNamespace(chats=self.dir, model="x", temperature=0.2, max_tokens=9, think=False, replay_of="r")
        recorder = chat_store.recorder_for(args)
        self.assertEqual((recorder.model, recorder.replay_of), ("x", "r"))
        self.assertEqual(recorder.settings, {"temperature": 0.2, "max_tokens": 9, "think": False})
        bare = chat_store.recorder_for(SimpleNamespace(chats=self.dir, model="x"))
        self.assertEqual(bare.settings, {"temperature": None, "max_tokens": None, "think": None})
        self.assertIsNone(bare.replay_of)


def terminal_args(**extra):
    return SimpleNamespace(prompt=None, model=DEFAULT_MODEL, max_tokens=256, temperature=0.7, think=True, **extra)


class TerminalChatTests(TempDirTests):
    def setUp(self):
        super().setUp()
        self.errors = io.StringIO()
        self.messages = []  # every request run_chat sent

    def run_chat(self, inputs, args, replies=()):
        sent = []
        replies = iter(replies)

        def stream(args, messages, **_):
            sent.append(messages[-1]["content"])
            self.messages.append(messages)
            text = next(replies, "Reply")
            yield text or "Part"
            if text is None:
                raise ReplyTruncated()

        output = io.StringIO()
        with patch("builtins.input", side_effect=inputs) as read, patch("local_chat.stream_reply", side_effect=stream), \
                redirect_stdout(output), redirect_stderr(self.errors):
            self.assertEqual(chat(args), 0)
        return sent, output.getvalue(), read

    def saved(self):
        return [chat_store.load_chat(self.dir, item["id"]) for item in chat_store.list_chats(self.dir)]

    def test_a_conversation_is_saved(self):
        self.run_chat(["Hello there", "Hola", "/exit"], terminal_args(chats=self.dir), ["First", "Second"])
        (saved,) = self.saved()
        self.assertEqual([m["content"] for m in saved["messages"]], ["Hello there", "First", "Hola", "Second"])
        self.assertEqual(saved["language"], "en")
        self.assertTrue(all("language" not in message for message in saved["messages"]))
        self.assertEqual((saved["title"], saved["source"], saved["model"]), ("Hello there", "terminal", DEFAULT_MODEL))
        self.assertEqual(saved["settings"], {"temperature": 0.7, "max_tokens": 256, "think": True})

    def test_the_old_language_command_prints_a_note_and_the_chat_goes_on(self):
        sent, output, _ = self.run_chat(
            ["/language", "/language es", "/language zh please", "Hola", "/exit"], terminal_args(chats=self.dir), ["Hello"],
        )
        self.assertEqual(sent, ["Hola"])
        self.assertEqual(output.count(ENGLISH_ONLY.format("/language") + "\n"), 3)
        self.assertEqual(ENGLISH_ONLY.format("/language"), "CsoulGPT replies in English only; /language was removed.")
        self.assertNotIn("Reply language", output)
        (saved,) = self.saved()
        self.assertEqual([m["content"] for m in saved["messages"]], ["Hola", "Hello"])

    def test_nothing_is_saved_without_a_chats_folder(self):
        self.run_chat(["Hello", "/exit"], terminal_args())
        self.run_chat(["Hello", "/exit"], terminal_args(chats=None))
        self.assertFalse(self.dir.exists())

    def test_a_one_shot_prompt_is_never_saved(self):
        args = SimpleNamespace(**{**vars(terminal_args(chats=self.dir)), "prompt": "Hi"})
        with patch("local_chat.stream_reply", return_value=iter(["Hello"])), redirect_stdout(io.StringIO()):
            self.assertEqual(chat(args), 0)
        self.assertFalse(self.dir.exists())

    def test_a_chat_with_no_exchange_leaves_no_file(self):
        self.run_chat(["/exit"], terminal_args(chats=self.dir))
        self.run_chat(["/language es", "/reset", "/exit"], terminal_args(chats=self.dir))
        self.assertFalse(self.dir.exists())

    def test_reset_starts_a_new_chat_file(self):
        self.run_chat(["Alpha", "/reset", "Beta", "/exit"], terminal_args(chats=self.dir))
        found = sorted(self.saved(), key=lambda item: item["title"])
        self.assertEqual([item["title"] for item in found], ["Alpha", "Beta"])
        self.assertEqual([len(item["messages"]) for item in found], [2, 2])

    def test_a_shortcut_reply_is_saved(self):
        self.run_chat(["Say hi", "How many letters?", "/exit"], terminal_args(chats=self.dir), ["Hi there!"])
        (saved,) = self.saved()
        self.assertEqual([m["content"] for m in saved["messages"]], ["Say hi", "Hi there!", "How many letters?", "7 letters."])

    def test_a_continued_reply_is_saved_whole(self):
        self.run_chat(["Story", "/continue", "/exit"], terminal_args(chats=self.dir), [None, "end"])
        (saved,) = self.saved()
        self.assertEqual([m["content"] for m in saved["messages"]], ["Story", "Part\nend"])

    def test_a_long_chat_stays_in_one_file_when_old_turns_no_longer_fit(self):
        long_reply = "word " * 600
        prompts = [f"Question {n}" for n in range(6)]
        args = SimpleNamespace(**{**vars(terminal_args(chats=self.dir)), "max_tokens": 4096})  # leaves room for only a few turns of context
        sent, _, _ = self.run_chat([*prompts, "/exit"], args, [long_reply] * 6)
        self.assertEqual(sent, prompts)
        (saved,) = self.saved()
        self.assertEqual([m["content"] for m in saved["messages"][::2]], prompts)

    def test_a_cut_off_lookup_counted_in_another_language_keeps_its_own_details(self):
        with patch("local_chat.knowledge.lookup", return_value=[]):
            self.run_chat(
                ["/lookup bicycles", "¿Cuántas letras tiene tu última respuesta?", "/exit"], terminal_args(chats=self.dir),
                [None],
            )
        (saved,) = self.saved()
        first, cut, second, counted = saved["messages"]
        self.assertEqual((first["content"], first["lookup"]), ("bicycles", True))
        self.assertEqual((cut["content"], cut["truncated"]), ("Part", True))
        self.assertEqual((second["lookup"], counted["content"], counted["truncated"]), (False, "4 letters.", False))
        self.assertTrue(all("language" not in message for message in saved["messages"]))

    def test_awkward_prompts_replay_unchanged(self):
        saved = chat_store.new_chat(model="m", source="browser")
        prompts = [
            ("line one\n/end\nline three", False), ("  /reset", False), ("/end", False),
            ("what is a\n  bicycle?", True), ("/language es", False),
        ]
        for prompt, lookup in prompts:
            chat_store.add_turn(saved, prompt, "r", lookup=lookup)
        with patch("local_chat.knowledge.lookup", return_value=[]) as lookup:
            sent, _, _ = self.run_chat(["/exit"], terminal_args(replay_lines=chat_store.replay_inputs(saved)))
        self.assertEqual(sent, ["line one\n/end\nline three", "  /reset", "/end", "what is a\n  bicycle?", "/language es"])
        typed = ["/paste", "  keep spaces", "/end", "/paste", " /end", "/end", "/exit"]
        self.run_chat(typed, terminal_args(chats=self.dir))
        (original,) = self.saved()
        sent, _, _ = self.run_chat(["/exit"], terminal_args(replay_lines=chat_store.replay_inputs(original)))
        self.assertEqual(sent, ["  keep spaces", " /end"])
        self.assertEqual(lookup.call_args.args[1], "what is a\n  bicycle?")

    def test_a_lookup_is_marked(self):
        passages = []
        with patch("local_chat.knowledge.lookup", return_value=passages):
            self.run_chat(["/lookup bicycles", "/exit"], terminal_args(chats=self.dir))
        (saved,) = self.saved()
        self.assertEqual([m["content"] for m in saved["messages"]][:1], ["bicycles"])
        self.assertTrue(saved["messages"][0]["lookup"])

    def test_a_save_failure_does_not_stop_the_chat(self):
        self.dir.write_text("a file, not a folder")
        sent, _, _ = self.run_chat(["One", "Two", "/exit"], terminal_args(chats=self.dir))
        self.assertEqual(sent, ["One", "Two"])
        self.assertEqual(self.errors.getvalue().count("Could not save this chat"), 1)

    def test_replay_lines_come_before_the_keyboard(self):
        replay = ["First", "Segundo", PASTE_COMMAND, "a", "b", PASTE_END]
        sent, output, read = self.run_chat(
            ["Mine", "/exit"], terminal_args(chats=self.dir, replay_lines=replay, replay_of="20260101-000000-aaaaaa"),
        )
        self.assertEqual(sent, ["First", "Segundo", "a\nb", "Mine"])
        self.assertEqual(read.call_count, 2)  # only "Mine" and "/exit" were typed
        self.assertIn("You> First\n", output)
        self.assertIn("... a\n", output)
        (saved,) = self.saved()
        self.assertEqual(saved["replay_of"], "20260101-000000-aaaaaa")
        self.assertEqual([m["content"] for m in saved["messages"][::2]], ["First", "Segundo", "a\nb", "Mine"])
        self.assertTrue(all("language" not in message for message in saved["messages"]))

    def test_a_saved_chat_replays_to_the_same_messages(self):
        self.run_chat(
            ["What is 2+2?", PASTE_COMMAND, "line one", "/line two", PASTE_END, "/exit"],
            terminal_args(chats=self.dir),
        )
        (original,) = self.saved()
        lines = chat_store.replay_inputs(original)
        sent, _, _ = self.run_chat(["/exit"], terminal_args(chats=self.dir, replay_lines=lines))
        self.assertEqual(sent, ["What is 2+2?", "line one\n/line two"])

    def test_replay_without_saving(self):
        sent, _, _ = self.run_chat(["/exit"], terminal_args(chats=None, replay_lines=["Hi"]))
        self.assertEqual(sent, ["Hi"])
        self.assertFalse(self.dir.exists())


    def long_chat(self, turns=30, **extra):
        """Prompts and replies long enough that the whole chat no longer fits, and arguments for them."""
        prompts = [f"Question about {tag(100 + n)}" for n in range(turns)]
        replies = [words(tag(n), 1400) for n in range(turns)]
        return prompts, replies, terminal_args(chats=self.dir, **extra)

    def compacting(self, **extra):
        return {"compact": True, "summarizer": FakeSummarizer(), "compaction_cache": SummaryCache(), **extra}

    def test_a_long_chat_is_summarized_with_a_notice_and_the_summaries_are_saved(self):
        prompts, replies, args = self.long_chat(**self.compacting())
        sent, output, _ = self.run_chat([*prompts, "/exit"], args, replies)
        self.assertEqual(sent, prompts)
        self.assertGreaterEqual(output.count("Summarizing earlier messages…"), 1)
        notice = output.index("Summarizing earlier messages…")
        self.assertLess(notice, output.index("Bot> ", notice))
        self.assertNotIn("Bot> ", output[output.rindex("\n", 0, notice) + 1:notice])  # printed before that turn's reply
        (saved,) = self.saved()
        # The saved messages are the whole conversation, untouched.
        self.assertEqual([m["content"] for m in saved["messages"]], [text for pair in zip(prompts, replies) for text in pair])
        self.assertTrue(chat_store.valid_summaries(saved))
        self.assertEqual(len(compaction.stored_summaries(saved, DEFAULT_MODEL, chat_store.valid_summaries)), len(saved["summaries"]))
        # The last request carries the record of the older messages and fewer exchanges word for word.
        last = self.messages[-1]
        self.assertTrue(last[1]["content"].startswith(MEMORY_HEADER))
        self.assertLess(len(last), len(saved["messages"]))

    def test_no_compact_keeps_todays_trimmed_history_and_saves_no_summaries(self):
        prompts, replies, args = self.long_chat(compact=False, summarizer=FakeSummarizer())
        sent, output, _ = self.run_chat([*prompts, "/exit"], args, replies)
        self.assertNotIn("Summarizing", output)
        self.assertEqual(args.summarizer.calls, [])
        (saved,) = self.saved()
        self.assertNotIn("summaries", saved)
        self.assertEqual(len(saved["messages"]), 2 * len(prompts))
        for messages in self.messages:
            self.assertEqual([m["role"] for m in messages if m["role"] == "system"], ["system"])
        self.assertLess(len(self.messages[-1]), len(saved["messages"]))  # old exchanges were dropped, as before
        self.assertNotIn(prompts[0], [message["content"] for message in self.messages[-1]])

    def test_the_whole_history_is_kept_with_compaction_and_trimmed_without(self):
        kept = {}
        for compact in (True, False):
            lengths = []

            def spy(history, *rest, **keywords):
                lengths.append(len(history))
                return real(history, *rest, **keywords)

            real = chat_messages
            prompts, replies, args = self.long_chat(**(self.compacting() if compact else {"compact": False}))
            with patch("csoulgpt.terminal.chat_messages", side_effect=spy):
                self.run_chat([*prompts, "/exit"], args, replies)
            kept[compact] = lengths
            for saved in self.saved():
                chat_store.delete_chat(self.dir, saved["id"])
        self.assertEqual(kept[True], list(range(0, 2 * len(kept[True]), 2)))
        self.assertLess(max(kept[False]), 2 * (len(kept[False]) - 1))  # the trimmed history stopped growing

    def test_a_chat_that_fits_is_not_summarized(self):
        args = terminal_args(chats=self.dir, **self.compacting())
        sent, output, _ = self.run_chat(["One", "Two", "Three", "/exit"], args)
        self.assertEqual(args.summarizer.calls, [])
        self.assertNotIn("Summarizing", output)
        self.assertEqual(self.saved()[0].get("summaries"), None)
        self.assertTrue(all(len(messages) <= 6 and messages[1]["role"] != "system" for messages in self.messages))

    def test_stop_during_summarizing_cancels_the_turn_and_saves_nothing_of_it(self):
        calls = []

        def interrupted(args, messages, **_):
            calls.append(1)
            if len(calls) == 1:
                raise KeyboardInterrupt
            return "They discussed alpha."

        prompts, replies, args = self.long_chat(**self.compacting(summarizer=interrupted))
        self.run_chat([*prompts, "/exit"], args, replies)
        self.assertIn("Reply cancelled.", self.errors.getvalue())
        (saved,) = self.saved()
        self.assertEqual(len(saved["messages"]), 2 * (len(prompts) - 1))  # the cancelled prompt is not in the chat
        self.assertTrue(chat_store.valid_summaries(saved))  # the next turn tried again and succeeded

    def test_summaries_that_no_longer_match_the_saved_messages_are_not_written(self):
        prompts, replies, args = self.long_chat(**self.compacting())
        wrong = {**VALID_ENTRY, "end": 3}
        with patch.object(compaction.Compaction, "unsaved", return_value=[wrong]):
            self.run_chat([*prompts, "/exit"], args, replies)
        (saved,) = self.saved()
        self.assertNotIn("summaries", saved)

    def test_saved_summaries_are_reused_when_a_chat_continues(self):
        prompts, replies, args = self.long_chat(**self.compacting())
        self.run_chat([*prompts[:20], "/exit"], args, replies)
        (saved,) = self.saved()
        calls = len(args.summarizer.calls)
        self.assertGreater(calls, 0)
        # A second session for the same chat: a fresh cache, but the saved summaries cover the start.
        (first_id,) = [item["id"] for item in chat_store.list_chats(self.dir)]
        self.assertEqual(first_id, saved["id"])
        fresh = SimpleNamespace(**{**vars(args), "compaction_cache": SummaryCache(), "summarizer": FakeSummarizer()})
        view = compaction.prepare(
            [{"role": m["role"], "content": m["content"]} for m in saved["messages"]], 0, args=fresh,
            store_summaries=compaction.stored_summaries(saved, DEFAULT_MODEL, chat_store.valid_summaries),
        )
        self.assertEqual(fresh.summarizer.calls, [])
        self.assertTrue(view.summaries)

    def marking(self, **extra):
        """Compacting arguments whose every summary holds a marker no other summary has.

        Returns (args, owner): owner maps each marker to how many requests had been sent when it was made,
        so a test can tell which part of a run a marker belongs to.
        """
        owner = {}

        def summarize(messages, unsupported):
            marker = tag(5000 + len(owner))
            owner[marker] = len(self.messages)
            return f"They discussed {marker}."

        return terminal_args(**self.compacting(summarizer=FakeSummarizer(summarize), **extra)), owner

    def marked_in(self, messages, owner):
        """The markers that appear anywhere in these requests."""
        text = "\n".join(message["content"] for request in messages for message in request)
        return {marker for marker in owner if marker in text}

    def summary_markers(self, chat, owner):
        return {marker for entry in chat_store.valid_summaries(chat) for marker in owner if marker in entry["text"]}

    def test_two_terminal_sessions_with_one_cache_do_not_share_summaries(self):
        prompts, replies, _ = self.long_chat()
        args, owner = self.marking(chats=self.dir)
        self.run_chat([*prompts, "/exit"], args, replies)
        first_requests = len(self.messages)
        (first,) = self.saved()
        lines = chat_store.replay_inputs(first)
        # A replay of the same chat, in a new session that holds the same cache, asks for its own summaries.
        self.run_chat(["/exit"], SimpleNamespace(**{**vars(args), "replay_lines": lines, "replay_of": first["id"]}), replies)
        first_markers = {marker for marker, made in owner.items() if made < first_requests}
        second_markers = set(owner) - first_markers
        self.assertTrue(first_markers and second_markers)
        seen = self.marked_in(self.messages[first_requests:], owner)
        self.assertTrue(seen and seen <= second_markers)
        saved = {chat["id"]: chat for chat in self.saved()}
        self.assertEqual(len(saved), 2)
        own = [self.summary_markers(chat, owner) for chat in saved.values()]
        self.assertTrue(all(own))
        self.assertFalse(own[0] & own[1])
        self.assertEqual(len(args.summarizer.calls), len(owner))

    def test_reset_starts_with_a_summary_cache_of_its_own(self):
        prompts, replies, _ = self.long_chat()
        args, owner = self.marking(chats=self.dir)
        self.run_chat([*prompts, "/reset", *prompts, "/exit"], args, replies * 2)
        self.assertEqual(len(self.messages), 2 * len(prompts))
        before = {marker for marker, made in owner.items() if made < len(prompts)}
        after = set(owner) - before
        self.assertTrue(before and after)
        seen = self.marked_in(self.messages[len(prompts):], owner)
        self.assertTrue(seen and seen <= after)
        first, second = self.saved()
        own = [self.summary_markers(chat, owner) for chat in (first, second)]
        self.assertTrue(all(own))
        self.assertFalse(own[0] & own[1])

    def test_unsaved_terminal_sessions_do_not_share_summaries_either(self):
        prompts, replies, _ = self.long_chat()
        args, owner = self.marking(chats=None)
        self.run_chat([*prompts, "/reset", *prompts, "/exit"], args, replies * 2)
        self.run_chat([*prompts, "/exit"], args, replies)
        self.assertFalse(self.dir.exists())
        first = {marker for marker, made in owner.items() if made < len(prompts)}
        second = {marker for marker, made in owner.items() if len(prompts) <= made < 2 * len(prompts)}
        third = {marker for marker, made in owner.items() if made >= 2 * len(prompts)}
        self.assertTrue(first and second and third)
        for start, own in ((0, first), (len(prompts), second), (2 * len(prompts), third)):
            seen = self.marked_in(self.messages[start:start + len(prompts)], owner)
            self.assertTrue(seen and seen <= own)

    def test_a_name_question_is_answered_without_the_model_even_on_the_first_turn(self):
        sent, output, _ = self.run_chat(["what's my name?", "/exit"], terminal_args(chats=self.dir))
        self.assertEqual(sent, [])
        self.assertIn("Bot> I don't know your name yet.\n", output)
        (saved,) = self.saved()
        self.assertEqual([m["content"] for m in saved["messages"]], ["what's my name?", "I don't know your name yet."])
        self.assertEqual([m["truncated"] for m in saved["messages"][1:]], [False])

    def test_the_name_given_in_this_chat_is_answered_without_the_model(self):
        sent, output, _ = self.run_chat(
            ["im kelvin", "write an essay", "whats my name?", "what's your name?", "/exit"], terminal_args(chats=self.dir),
            ["Nice to meet you!", "An essay."],
        )
        self.assertEqual(sent, ["im kelvin", "write an essay"])
        self.assertIn("Bot> Your name is Kelvin.\n", output)
        self.assertIn("Bot> I'm CsoulGPT.\n", output)
        (saved,) = self.saved()
        self.assertEqual(
            [m["content"] for m in saved["messages"]],
            ["im kelvin", "Nice to meet you!", "write an essay", "An essay.", "whats my name?", "Your name is Kelvin.",
             "what's your name?", "I'm CsoulGPT."],
        )

    def test_a_fixed_name_reply_is_saved_once_and_kept_for_the_next_request(self):
        sent, _, _ = self.run_chat(["hi im ana", "what's my name?", "thanks", "/exit"], terminal_args(chats=self.dir), ["Hi Ana!", "Welcome."])
        self.assertEqual(sent, ["hi im ana", "thanks"])
        self.assertEqual(
            [(m["role"], m["content"]) for m in self.messages[-1] if m["role"] != "system"],
            [("user", "hi im ana"), ("assistant", "Hi Ana!"), ("user", "what's my name?"), ("assistant", "Your name is Ana."),
             ("user", "thanks")],
        )
        (saved,) = self.saved()
        self.assertEqual(len(saved["messages"]), 6)

    def test_a_fixed_name_reply_is_not_saved_without_saving(self):
        sent, output, _ = self.run_chat(["im kelvin", "whats my name?", "/exit"], terminal_args(), ["Hi!"])
        self.assertIn("Bot> Your name is Kelvin.", output)
        self.assertFalse(self.dir.exists())

    def test_a_correction_changes_the_fixed_reply_and_a_withdrawal_clears_it(self):
        _, output, _ = self.run_chat(
            ["im kelvin", "actually call me Kel", "what's my name?", "my name isn't Kel", "what's my name?", "/exit"],
            terminal_args(chats=self.dir), ["Hi!", "Okay.", "Noted."],
        )
        self.assertIn("Bot> Your name is Kel.\n", output)
        self.assertIn("Bot> I don't know your name yet.\n", output)
        self.assertNotIn("Kelvin.\n", output.replace("Hi!", ""))

    def test_reset_forgets_the_name(self):
        sent, output, _ = self.run_chat(
            ["im kelvin", "/reset", "what's my name?", "/exit"], terminal_args(chats=self.dir), ["Hi!"],
        )
        self.assertEqual(sent, ["im kelvin"])
        self.assertIn("Bot> I don't know your name yet.", output)
        self.assertEqual(sorted(len(chat["messages"]) for chat in self.saved()), [2, 2])

    def test_a_wider_question_still_goes_to_the_model(self):
        sent, _, _ = self.run_chat(
            ["I'm Dana and I have two cats", "my name and how many cats?", "who am I?", "/exit"], terminal_args(chats=self.dir),
            ["Hi", "Dana, two", "Dana"],
        )
        self.assertEqual(sent, ["I'm Dana and I have two cats", "my name and how many cats?", "who am I?"])

    def test_the_name_in_a_cut_off_message_counts_before_it_is_continued(self):
        sent, output, _ = self.run_chat(
            ["im kelvin, write a long story", "what's my name?", "/exit"], terminal_args(chats=self.dir), [None],
        )
        self.assertEqual(sent, ["im kelvin, write a long story"])
        self.assertIn("Bot> Your name is Kelvin.\n", output)
        (saved,) = self.saved()
        self.assertEqual(
            [m["content"] for m in saved["messages"]], ["im kelvin, write a long story", "Part", "what's my name?", "Your name is Kelvin."],
        )
        self.assertEqual([m["truncated"] for m in saved["messages"] if m["role"] == "assistant"], [True, False])

    def test_a_continued_reply_is_not_taken_for_a_name_question(self):
        sent, _, _ = self.run_chat(["what's my name please, in a long story", "/continue", "/exit"], terminal_args(), [None, "end"])
        self.assertEqual(len(sent), 2)

    def test_a_lookup_is_not_answered_by_a_fixed_reply(self):
        with patch("local_chat.knowledge.lookup", return_value=[]):
            sent, _, _ = self.run_chat(["/lookup what's my name?", "/exit"], terminal_args(chats=self.dir, pack=None), ["No idea"])
        self.assertEqual(len(sent), 1)

    def test_an_unknown_name_is_not_claimed_when_older_messages_were_trimmed(self):
        long_reply = "word " * 40000
        _, output, _ = self.run_chat(
            ["im kelvin", "write a very long essay", "tell me more", "what's my name?", "/exit"], terminal_args(),
            ["Hi", long_reply, "More", "Kelvin, I think"],
        )
        self.assertNotIn("I don't know your name yet.", output)

    def test_an_unknown_name_is_claimed_in_a_compacting_chat_with_the_whole_history(self):
        _, output, _ = self.run_chat(
            ["tell me a fact", "what's my name?", "/exit"], terminal_args(chats=self.dir, compact=True, compaction_cache=SummaryCache()),
            ["A fact."],
        )
        self.assertIn("Bot> I don't know your name yet.", output)


class BrowserTests(TempDirTests):
    HOST = "127.0.0.1:8000"

    def test_existing_chat_validates_history_before_a_shortcut(self):
        chat_id = chat_store.new_id()
        self.post({"prompt": "My name is Ana.", "chat": chat_id, "turn": "t1", "revision": None})
        _, _, body = self.request("GET", f"/api/chats/{chat_id}")
        revision = json.loads(body).get("revision")
        events = self.post({
            "chat": chat_id, "turn": "t2", "revision": revision, "prompt": "What's my name?",
            "history": [{"role": "user", "content": "My name is Riley."}, {"role": "assistant", "content": "ok"}],
        })
        self.assertEqual(len(events), 1)
        self.assertIn("error", events[0])
        self.assertEqual(len(chat_store.load_chat(self.dir, chat_id)["messages"]), 2)

    def test_revision_changes_during_generation_block_the_save(self):
        chat_id = chat_store.new_id()
        self.post({"prompt": "First", "chat": chat_id, "turn": "t1", "revision": None})
        _, _, body = self.request("GET", f"/api/chats/{chat_id}")
        revision = json.loads(body).get("revision")
        history = [{"role": "user", "content": "First"}, {"role": "assistant", "content": "ok"}]

        def stream(*args, **kwargs):
            saved = chat_store.load_chat(self.dir, chat_id)
            chat_store.add_turn(saved, "Other change", "Other reply", turn_id="other")
            chat_store.save_chat(self.dir, saved)
            yield "Stale reply"

        with patch("browser_chat.stream_reply", side_effect=stream):
            _, _, body = self.request("POST", "/api/chat", {
                "chat": chat_id, "turn": "t2", "revision": revision, "prompt": "Second", "history": history,
            })
        self.assertIn("error", json.loads(body.splitlines()[-1]))
        self.assertEqual(chat_store.load_chat(self.dir, chat_id)["messages"][-1]["content"], "Other reply")

    def args(self, **extra):
        return SimpleNamespace(
            prompt=None, model="m", max_tokens=256, temperature=0.7, think=True,
            **{"api_key": KEY, "reply_slots": threading.BoundedSemaphore(2), "chats": self.dir, **extra},
        )

    def request(self, method, path, payload=None, args=None, headers=None, gone=False, send=None):
        from browser_chat import ChatHandler

        body = json.dumps(payload).encode() if payload is not None else b""
        sent = {"Host": self.HOST, "Origin": f"http://{self.HOST}", "X-CsoulGPT-Key": KEY, **(headers or {})}
        if payload is not None:
            sent.update({"Content-Type": "application/json", "Content-Length": str(len(body))})
        # A header given as a list is sent once per value; None leaves the header out.
        lines = "".join(
            f"{k}: {value}\r\n" for k, v in sent.items() if v is not None for value in (v if isinstance(v, list) else [v])
        )
        text = f"{method} {path} HTTP/1.1\r\n{lines}\r\n"
        client = Mock()
        client.makefile.return_value = io.BytesIO(text.encode() + body)
        output = io.BytesIO()
        client.sendall.side_effect = send or output.write
        if not hasattr(self, "server"):
            self.server = SimpleNamespace(server_port=8000)
        with patch.object(ChatHandler, "client_gone", Mock(return_value=gone)):
            ChatHandler(client, ("127.0.0.1", 1234), self.server, args=args or self.args())
        head, _, content = output.getvalue().partition(b"\r\n\r\n")
        started = re.match(rb"HTTP/1\.\d (\d+)", head)
        status = int(started.group(1)) if started else None  # None: the connection failed before any answer
        return status, head.decode("latin-1"), content

    def post(self, payload, chunks=("ok",), error=None, args=None):
        def stream(*_, **__):
            yield from chunks
            if error:
                raise error

        with patch("browser_chat.stream_reply", side_effect=stream):
            status, _, content = self.request("POST", "/api/chat", self.page_payload(payload), args)
        self.assertEqual(status, 200)
        return [json.loads(line) for line in content.splitlines()]

    def page_payload(self, payload):
        """Construct a page request from a synthetic fixture, unless the test already provides its revision."""
        if "revision" in payload:
            return {"history": [], **payload}
        if "chat" not in payload and ("history" in payload or "history_offset" in payload):
            return {"history": [], **payload}  # anonymous, page-only history
        chat_id = payload.get("chat", chat_store.new_id())
        saved = None
        if chat_store.is_valid_id(chat_id):
            try:
                saved = chat_store.load_chat(self.dir, chat_id)
            except chat_store.ChatStoreError:
                pass
        history = self.page_history(saved) if saved else []
        if saved and payload.get("partial") and payload.get("turn") and saved["messages"][-2].get("turn") == payload["turn"]:
            history = history[:-2]
        return {"history": history, "chat": chat_id, "turn": chat_store.new_id(),
                "revision": chat_store.revision(saved) if saved else None, **payload}

    def test_the_first_turn_creates_a_chat_and_the_done_event_names_it(self):
        events = self.post({"prompt": " Hello ", "language": "es", "lookup": False})  # the language is ignored
        self.assertEqual(events[0], {"text": "ok"})
        chat_id = events[-1]["chat"]
        self.assertTrue(chat_store.is_valid_id(chat_id))
        saved = chat_store.load_chat(self.dir, chat_id)
        self.assertEqual(events[-1], {"done": True, "chat": chat_id, "revision": chat_store.revision(saved)})
        self.assertEqual((saved["source"], saved["model"], saved["title"]), ("browser", "m", "Hello"))
        self.assertEqual(saved["language"], "en")
        self.assertEqual(saved["settings"], {"temperature": 0.7, "max_tokens": 256, "think": True})
        self.assertEqual([(m["role"], m["content"]) for m in saved["messages"]], [("user", "Hello"), ("assistant", "ok")])
        self.assertNotIn("language", saved["messages"][0])
        self.assertFalse(saved["messages"][1]["truncated"])

    def test_a_later_turn_with_the_chat_id_is_appended(self):
        chat_id = self.post({"prompt": "First"})[-1]["chat"]
        history = [{"role": "user", "content": "First"}, {"role": "assistant", "content": "ok"}]
        again = self.post({"prompt": "Second", "history": history, "chat": chat_id}, chunks=("two",))
        self.assertEqual(again[-1]["chat"], chat_id)
        saved = chat_store.load_chat(self.dir, chat_id)
        self.assertEqual([m["content"] for m in saved["messages"]], ["First", "ok", "Second", "two"])
        self.assertEqual(len(self.files()), 1)

    def test_a_lookup_turn_is_marked(self):
        with patch("browser_chat.lookup", return_value=[]):
            chat_id = self.post({"prompt": "bicycles", "lookup": True})[-1]["chat"]
        self.assertTrue(chat_store.load_chat(self.dir, chat_id)["messages"][0]["lookup"])

    def test_the_page_chooses_the_id_of_a_new_chat(self):
        chosen = "20260101-000000-aaaaaa"
        events = self.post({"prompt": "Hi", "chat": chosen, "turn": "t1"}, chunks=("Hel",), error=ReplyTruncated("limit"))
        self.assertEqual(events[-1]["chat"], chosen)
        payload = {"prompt": "Hi", "partial": "Hel", "chat": chosen, "turn": "t1"}
        # A lost done event leaves the page with its old precondition. A fresh revision allows continuation.
        self.assertTrue(self.post({**payload, "revision": None}, chunks=("lo",))[-1]["conflict"])
        self.post({**payload, "revision": events[-1]["revision"]}, chunks=("lo",))
        self.assertEqual(self.files(), [f"{chosen}.json"])
        self.assertEqual([m["content"] for m in chat_store.load_chat(self.dir, chosen)["messages"]], ["Hi", "Hel\nlo"])

    def test_a_damaged_chat_is_left_alone(self):
        damaged = "20260101-000000-aaaaaa"
        self.dir.mkdir()
        (self.dir / f"{damaged}.json").write_text("{broken", encoding="utf-8")
        self.assertTrue(self.post({"prompt": "Hi", "chat": damaged})[-1]["conflict"])
        self.assertEqual(self.files(), [f"{damaged}.json"])
        self.assertEqual((self.dir / f"{damaged}.json").read_text(encoding="utf-8"), "{broken")

    def test_a_briefly_unreadable_chat_is_read_again(self):
        chat_id = self.post({"prompt": "First"})[-1]["chat"]
        payload = self.page_payload({"prompt": "Second", "chat": chat_id})
        real_open = open
        failures = iter([PermissionError("in use")])

        def flaky_open(path, *rest, **options):
            if str(path).endswith(f"{chat_id}.json") and "w" not in (rest[:1] or ("r",))[0]:
                error = next(failures, None)
                if error:
                    raise error
            return real_open(path, *rest, **options)

        with patch("builtins.open", side_effect=flaky_open), patch("chat_store.time.sleep"):
            self.post(payload)
        self.assertIsNone(next(failures, None))  # the read did fail once
        self.assertEqual(self.files(), [f"{chat_id}.json"])
        self.assertEqual([m["content"] for m in chat_store.load_chat(self.dir, chat_id)["messages"][::2]], ["First", "Second"])

    def test_continuing_a_lookup_without_its_excerpts_keeps_it_a_lookup(self):
        with patch("browser_chat.lookup", return_value=[]):
            chat_id = self.post({"prompt": "bikes", "lookup": True, "turn": "t1"}, error=ReplyTruncated("limit"))[-1]["chat"]
        events = self.post({"prompt": "bikes", "partial": "ok", "chat": chat_id, "turn": "t1", "was_lookup": True})
        self.assertTrue(events[-1]["done"])
        self.assertTrue(chat_store.load_chat(self.dir, chat_id)["messages"][0]["lookup"])

    def test_a_malformed_chat_field_is_a_bad_request(self):
        for bad in ["../x", "x", 5, ["a"], {"id": 1}, "", True]:
            with self.subTest(bad=bad):
                events = self.post({"prompt": "Hi", "chat": bad})
                self.assertEqual(len(events), 1)
                self.assertIn("error", events[0])
        self.assertFalse(self.dir.exists())
        self.assertEqual(self.post({"prompt": "Hi", "chat": None})[-1].keys(), {"done"})

    def test_a_truncated_reply_is_saved_and_its_continuation_replaces_it(self):
        cut = self.post({"prompt": "Story", "turn": "t1"}, chunks=("Once upon",), error=ReplyTruncated("limit"))
        chat_id = cut[-1]["chat"]
        saved = chat_store.load_chat(self.dir, chat_id)
        self.assertEqual(cut[-1], {"done": True, "truncated": True, "chat": chat_id, "revision": chat_store.revision(saved)})
        self.assertEqual([(m["content"], m.get("truncated")) for m in saved["messages"]], [("Story", None), ("Once upon", True)])
        done = self.post({"prompt": "Story", "partial": "Once upon", "chat": chat_id, "turn": "t1"}, chunks=(" a time", ".\n"))
        saved = chat_store.load_chat(self.dir, chat_id)
        self.assertEqual(done[-1], {"done": True, "chat": chat_id, "revision": chat_store.revision(saved)})
        self.assertEqual([(m["content"], m.get("truncated")) for m in saved["messages"]], [("Story", None), ("Once upon\na time.", False)])

    def test_continuing_a_repeated_question_never_overwrites_the_first_reply(self):
        chat_id = self.post({"prompt": "Story", "turn": "t1"}, chunks=("First",), error=ReplyTruncated("limit"))[-1]["chat"]
        # The same question again in a new turn, stopped (so not saved), then continued.
        self.post({"prompt": "Story", "partial": "Sec", "chat": chat_id, "turn": "t2"}, chunks=("ond",))
        saved = chat_store.load_chat(self.dir, chat_id)
        self.assertEqual([m["content"] for m in saved["messages"]], ["Story", "First", "Story", "Sec\nond"])

    def test_a_restarted_reply_cannot_replace_a_completed_turn(self):
        chat_id = self.post({"prompt": "Hello", "turn": "t1"}, chunks=("Hi",))[-1]["chat"]
        self.assertTrue(self.post({"prompt": "Hello", "chat": chat_id, "turn": "t1"})[-1]["conflict"])
        saved = chat_store.load_chat(self.dir, chat_id)
        self.assertEqual([m["content"] for m in saved["messages"]], ["Hello", "Hi"])
        self.assertNotIn("language", saved["messages"][0])

    def test_a_malformed_turn_field_is_a_bad_request(self):
        for bad in ["", "a b", "../x", "x" * 65, 5, ["t"]]:
            with self.subTest(bad=bad):
                events = self.post({"prompt": "Hi", "turn": bad})
                self.assertEqual(len(events), 1)
                self.assertIn("error", events[0])

    def test_a_reply_with_no_text_saves_nothing(self):
        events = self.post({"prompt": "Hi"}, chunks=(), error=ReplyTruncated("limit"))
        self.assertEqual([list(event) for event in events], [["error"]])
        self.assertFalse(self.dir.exists())

    def test_a_shortcut_answer_is_saved(self):
        chat_id = self.post({"prompt": HISTORY[0]["content"]}, chunks=(HISTORY[1]["content"],))[-1]["chat"]
        events = self.post({"prompt": "How many letters?", "chat": chat_id, "history": HISTORY})
        self.assertEqual(events[0], {"text": "7 letters."})
        self.assertEqual(events[-1]["chat"], chat_id)
        self.assertEqual(
            [m["content"] for m in chat_store.load_chat(self.dir, chat_id)["messages"][-2:]], ["How many letters?", "7 letters."],
        )

    def test_saving_off_adds_no_chat_field_and_no_file(self):
        without_chats = self.args()
        del without_chats.chats  # saving was never set up
        for args in (self.args(chats=None), without_chats):
            self.assertEqual(self.post({"prompt": "Hi"}, args=args), [{"text": "ok"}, {"done": True}])
        self.assertFalse(self.dir.exists())

    def test_a_save_failure_warns_once_and_the_reply_can_be_retried(self):
        chat_id = "20260101-000000-aaaaaa"
        args = self.args()
        errors = io.StringIO()
        payload = {"prompt": "Hi", "chat": chat_id, "turn": "t1", "revision": None}
        with redirect_stderr(errors), patch("chat_store.os.replace", side_effect=OSError("disk full")):
            first = self.post(payload, args=args)
            second = self.post(payload, args=args)
        for events in (first, second):
            self.assertEqual(events[0], {"text": "ok"})
            self.assertIn("error", events[-1])
            self.assertNotIn("done", events[-1])
        self.assertEqual(errors.getvalue().count("Could not save this chat:"), 1)
        self.post(payload, args=args)
        saved = chat_store.load_chat(self.dir, chat_id)
        self.assertEqual([m["content"] for m in saved["messages"][::2]], ["Hi"])

    def test_a_failed_save_never_rolls_back_a_newer_reply(self):
        chat_id = self.post({"prompt": "Hello", "turn": "t1"}, chunks=("Hi",), error=ReplyTruncated("limit"))[-1]["chat"]
        with patch("chat_store.os.replace", side_effect=OSError("disk full")), redirect_stderr(io.StringIO()):
            self.post({"prompt": "Hello", "chat": chat_id, "turn": "t1", "partial": "Hi"}, chunks=("again",))
        self.post({"prompt": "Hello", "chat": chat_id, "turn": "t1", "partial": "Hi"}, chunks=("there",))
        self.post({"prompt": "Next", "chat": chat_id, "turn": "t2"})
        saved = chat_store.load_chat(self.dir, chat_id)
        self.assertEqual([m["content"] for m in saved["messages"]], ["Hello", "Hi\nthere", "Next", "ok"])

    def test_a_chat_deleted_after_a_failed_save_stays_deleted(self):
        for how in ("browser", "command line"):
            with self.subTest(how=how):
                args = self.args()
                chat_id = self.post({"prompt": "One"}, args=args)[-1]["chat"]
                with patch("chat_store.os.replace", side_effect=OSError("disk full")), redirect_stderr(io.StringIO()):
                    self.post({"prompt": "Two", "chat": chat_id}, args=args)  # kept in memory only
                if how == "browser":
                    status, _, content = self.request("DELETE", f"/api/chats/{chat_id}", args=args)
                    self.assertEqual((status, json.loads(content)), (200, {"deleted": True}))
                else:
                    self.assertTrue(chat_store.delete_chat(self.dir, chat_id))
                events = self.post({"prompt": "Three", "chat": chat_id}, args=args)
                self.assertTrue(events[-1]["conflict"])
                self.assertEqual(chat_store.list_chats(self.dir), [])

    def test_continuing_a_deleted_chat_does_not_save_it_again(self):
        chat_id = self.post({"prompt": "Story", "turn": "t1"}, error=ReplyTruncated("limit"))[-1]["chat"]
        self.request("DELETE", f"/api/chats/{chat_id}")
        self.post({"prompt": "Story", "partial": "ok", "chat": chat_id, "turn": "t1"})
        self.assertEqual(chat_store.list_chats(self.dir), [])

    def test_a_failed_delete_leaves_the_chat_saving(self):
        chat_id = self.post({"prompt": "One"})[-1]["chat"]
        with patch("chat_store.os.replace", side_effect=OSError("disk full")), redirect_stderr(io.StringIO()):
            self.post({"prompt": "Two", "chat": chat_id})
        with patch("chat_store.os.replace", side_effect=PermissionError("in use")), patch("chat_store.time.sleep"):
            self.assertEqual(self.request("DELETE", f"/api/chats/{chat_id}")[0], 500)
        self.post({"prompt": "Three", "chat": chat_id})
        self.assertEqual([m["content"] for m in chat_store.load_chat(self.dir, chat_id)["messages"][::2]], ["One", "Three"])

    def test_a_page_id_that_names_a_terminal_chat_conflicts(self):
        terminal = chat_store.new_chat(model="m", source="terminal")
        chat_store.add_turn(terminal, "Mine", "r")
        chat_store.save_chat(self.dir, terminal)
        self.assertTrue(self.post({"prompt": "Browser", "chat": terminal["id"]})[-1]["conflict"])
        self.assertEqual(len(chat_store.load_chat(self.dir, terminal["id"])["messages"]), 2)

    def test_retrying_a_failed_first_save_never_replaces_another_chat(self):
        args = self.args()
        chosen = "20260101-000000-aaaaaa"
        with patch("chat_store.os.replace", side_effect=OSError("disk full")), redirect_stderr(io.StringIO()):
            self.post({"prompt": "Mine", "chat": chosen}, args=args)  # never written
        other = chat_store.new_chat(model="m", source="terminal", chat_id=chosen)
        chat_store.add_turn(other, "Someone else's", "r")
        chat_store.save_chat(self.dir, other)
        result = self.post({"prompt": "Next", "chat": chosen, "turn": "t1", "revision": None}, args=args)
        self.assertTrue(result[-1]["conflict"])
        self.assertEqual(chat_store.load_chat(self.dir, chosen)["title"], "Someone else's")
        self.assertEqual(self.files(), [f"{chosen}.json"])

    def test_a_browser_save_waits_while_another_program_holds_the_folder(self):
        ready = self.dir.parent / "locked"
        holder = subprocess.Popen([
            sys.executable, "-B", "-c",
            "import sys, time, chat_store; from pathlib import Path; "
            "lock = chat_store.locked(Path(sys.argv[1])); lock.__enter__(); Path(sys.argv[2]).touch(); "
            "time.sleep(1.0); lock.__exit__(None, None, None)",
            str(self.dir), str(ready),
        ], cwd=Path(chat_store.__file__).parent)
        self.addCleanup(holder.wait)
        deadline = time.monotonic() + 20
        while not ready.exists():
            self.assertLess(time.monotonic(), deadline, "the other program never took the lock")
            time.sleep(0.02)
        started = time.monotonic()
        self.post({"prompt": "Hi"})
        self.assertGreater(time.monotonic() - started, 0.5)
        self.assertEqual(holder.wait(timeout=20), 0)

    def test_a_turn_that_could_not_be_locked_leaves_the_chat_one_file(self):
        chat_id = self.post({"prompt": "One"})[-1]["chat"]
        with patch("chat_store.locked", side_effect=OSError("folder busy")), redirect_stderr(io.StringIO()):
            self.assertIn("error", self.post({"prompt": "Two", "chat": chat_id})[-1])
        self.post({"prompt": "Three", "chat": chat_id})
        self.assertEqual(self.files(), [f"{chat_id}.json"])
        self.assertEqual([m["content"] for m in chat_store.load_chat(self.dir, chat_id)["messages"][::2]], ["One", "Three"])

    def test_turns_held_after_a_lock_failure_are_dropped_when_the_chat_is_deleted(self):
        chat_id = self.post({"prompt": "One"})[-1]["chat"]
        with patch("chat_store.locked", side_effect=OSError("folder busy")), redirect_stderr(io.StringIO()):
            self.post({"prompt": "Two", "chat": chat_id})
        self.assertTrue(chat_store.delete_chat(self.dir, chat_id))  # from the command line
        self.assertTrue(self.post({"prompt": "Three", "chat": chat_id})[-1]["conflict"])
        self.assertEqual(chat_store.list_chats(self.dir), [])
        self.assertEqual(self.files(), [f"{chat_id}.json"])  # only the deleted note

    def test_a_failed_save_never_drops_a_turn_another_server_saved(self):
        chat_id = self.post({"prompt": "One"})[-1]["chat"]
        first_server = self.server
        old_page = self.page_payload({"prompt": "Four", "chat": chat_id})
        with patch("chat_store.os.replace", side_effect=OSError("disk full")), redirect_stderr(io.StringIO()):
            self.post({"prompt": "Two", "chat": chat_id})  # held in this server's memory
        self.server = SimpleNamespace(server_port=8000)  # another web server on the same folder
        self.post({"prompt": "Three", "chat": chat_id})
        self.server = first_server
        self.assertTrue(self.post(old_page)[-1]["conflict"])
        saved = [m["content"] for m in chat_store.load_chat(self.dir, chat_id)["messages"][::2]]
        self.assertEqual(saved, ["One", "Three"])

    def test_two_failed_saves_at_once_leave_the_saved_turns_alone(self):
        chat_id = self.post({"prompt": "One"})[-1]["chat"]
        real_save = chat_store.save_chat

        def save_while_another_request_fails(directory, chat, **options):
            if chat["messages"][-2]["content"] == "Two":
                # Another request for this chat finishes now, and cannot even lock the folder.
                with patch("chat_store.locked", side_effect=OSError("folder busy")):
                    self.post({"prompt": "Three", "chat": chat_id})
                raise OSError("disk full")
            return real_save(directory, chat, **options)

        with patch("chat_store.save_chat", side_effect=save_while_another_request_fails), redirect_stderr(io.StringIO()):
            self.post({"prompt": "Two", "chat": chat_id})
        self.post({"prompt": "Four", "chat": chat_id})
        saved = [m["content"] for m in chat_store.load_chat(self.dir, chat_id)["messages"][::2]]
        self.assertEqual(sorted(saved), ["Four", "One"])

    def test_a_stopped_lookup_continued_without_excerpts_is_saved_as_a_lookup(self):
        chat_id = self.post({"prompt": "bikes", "partial": "Bikes have", "was_lookup": True, "turn": "t1"})[-1]["chat"]
        self.assertTrue(chat_store.load_chat(self.dir, chat_id)["messages"][0]["lookup"])
        events = self.post({"prompt": "Hi", "was_lookup": "yes"})
        self.assertEqual(list(events[0]), ["error"])

    def handler(self, gone):
        from browser_chat import ChatHandler

        answers = iter(gone)
        return SimpleNamespace(
            saving_to=lambda: self.dir, client_gone=lambda: next(answers), args=self.args(), server=SimpleNamespace(),
        ), ChatHandler

    def test_a_reply_the_page_stopped_is_not_saved(self):
        from browser_chat import Turn

        turn = Turn("20260101-000000-aaaaaa", "t1", "Story", False, None, None)
        for gone in ([True], [False, True]):  # stopped before saving, or while waiting for the folder
            with self.subTest(gone=gone):
                handler, ChatHandler = self.handler(gone)
                self.assertEqual(ChatHandler.save_turn(handler, turn, "Opening more", True), {})
        self.assertEqual(chat_store.list_chats(self.dir), [])

    def test_a_chat_that_cannot_be_read_is_not_copied_into_a_new_one(self):
        unreadable = chat_store.ChatUnreadable("held by another program")
        with patch("chat_store.load_chat", side_effect=unreadable):
            events = self.post({"chat": "20260101-000000-aaaaaa", "turn": "t1", "prompt": "Story", "revision": None})
        self.assertEqual(len(events), 1)
        self.assertIn("error", events[0])
        self.assertEqual(chat_store.list_chats(self.dir), [])

    def test_list_endpoint(self):
        status, head, content = self.request("GET", "/api/chats")
        self.assertEqual((status, json.loads(content)), (200, {"saving": True, "chats": [], "problem": None, "skipped": 0}))
        self.assertIn("Cache-Control: no-store", head)
        self.assertIn("application/json", head)
        chat_id = self.post({"prompt": "Hello"})[-1]["chat"]
        _, _, content = self.request("GET", "/api/chats")
        (found,) = json.loads(content)["chats"]
        self.assertEqual((found["id"], found["title"], found["messages"], found["source"]), (chat_id, "Hello", 2, "browser"))
        off = self.args(chats=None)
        _, _, content = self.request("GET", "/api/chats", args=off)
        self.assertEqual(json.loads(content), {"saving": False, "chats": [], "problem": None, "skipped": 0})

    def test_list_endpoint_lists_only_browser_chats_and_counts_skipped_files(self):
        mine = self.post({"prompt": "Hello"})[-1]["chat"]
        terminal = self.make(("From the terminal", "Hi"))
        chat_store.save_chat(self.dir, terminal)
        (self.dir / "20260101-000000-aaaaaa.json").write_text("{not json", encoding="utf-8")
        deleted = self.make(("Gone", "Gone"))
        chat_store.save_chat(self.dir, deleted)
        chat_store.delete_chat(self.dir, deleted["id"])
        _, _, content = self.request("GET", "/api/chats")
        listing = json.loads(content)
        self.assertEqual([(item["id"], item["source"]) for item in listing["chats"]], [(mine, "browser")])
        self.assertEqual(set(listing["chats"][0]), {"id", "title", "created", "updated", "source", "model", "messages"})
        self.assertEqual((listing["saving"], listing["problem"], listing["skipped"]), (True, None, 1))

    def test_list_endpoint_says_when_the_folder_cannot_be_listed(self):
        self.post({"prompt": "Hello"})
        with patch.object(Path, "iterdir", side_effect=PermissionError("denied")):
            status, _, content = self.request("GET", "/api/chats")
        self.assertEqual((status, json.loads(content)), (200, {"saving": True, "chats": [], "problem": "unreadable", "skipped": 0}))
        self.assertEqual(self.request("GET", "/api/chats")[0], 200)  # and recovers when the folder can be read again
        self.assertEqual(len(json.loads(self.request("GET", "/api/chats")[2])["chats"]), 1)

    def test_reads_change_no_file(self):
        saved = self.long_saved_chat(turns=3)
        browser = self.post({"prompt": "Hello"})[-1]["chat"]
        (self.dir / "20260101-000000-aaaaaa.json").write_text("{not json", encoding="utf-8")
        gone = self.make(("Gone", "Gone"))
        chat_store.save_chat(self.dir, gone)
        chat_store.delete_chat(self.dir, gone["id"])
        snapshot = lambda: {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.dir.iterdir()}
        before = snapshot()
        for path in ("/api/chats", f"/api/chats/{saved['id']}", f"/api/chats/{browser}", f"/api/chats/{gone['id']}",
                     "/api/chats/20260101-000000-aaaaaa", "/api/chats/20260101-000000-bbbbbb"):
            self.request("GET", path)
        self.assertEqual(snapshot(), before)
        # Reading a folder that does not exist yet does not create it either.
        elsewhere = self.dir.parent / "never-made"
        for path in ("/api/chats", f"/api/chats/{saved['id']}"):
            self.request("GET", path, args=self.args(chats=elsewhere))
        self.assertFalse(elsewhere.exists())

    def test_detail_is_404_for_deleted_damaged_or_missing_chats(self):
        gone = self.make(("Gone", "Gone"))
        chat_store.save_chat(self.dir, gone)
        chat_store.delete_chat(self.dir, gone["id"])
        (self.dir / "20260101-000000-aaaaaa.json").write_text("{not json", encoding="utf-8")
        for chat_id in (gone["id"], "20260101-000000-aaaaaa", "20260101-000000-bbbbbb"):
            with self.subTest(chat_id=chat_id):
                status, _, content = self.request("GET", f"/api/chats/{chat_id}")
                self.assertEqual(status, 404)
                self.assertNotIn(b"Gone", content)

    def test_detail_is_503_when_the_file_cannot_be_read_and_says_nothing_from_the_chat(self):
        chat_id = self.post({"prompt": "Private words"})[-1]["chat"]
        unreadable = chat_store.ChatUnreadable("Saved chat could not be read: Private words")
        with patch("chat_store.load_chat", side_effect=unreadable):
            status, _, content = self.request("GET", f"/api/chats/{chat_id}")
        self.assertEqual(status, 503)
        self.assertNotIn(b"Private", content)
        self.assertEqual(self.request("GET", f"/api/chats/{chat_id}")[0], 200)  # Retry works once the file can be read
        # The real failure path: the file is held open by another program for longer than the retries.
        with patch("chat_store.REPLACE_TRIES", 1), patch("builtins.open", side_effect=PermissionError("in use")):
            self.assertEqual(self.request("GET", f"/api/chats/{chat_id}")[0], 503)

    def test_detail_keeps_its_shape_plus_the_revision(self):
        chat_id = self.post({"prompt": "Hello"})[-1]["chat"]
        saved = chat_store.load_chat(self.dir, chat_id)
        with patch("browser_chat.lookup", side_effect=AssertionError("a read looked something up")), \
                patch("browser_chat.stream_reply", side_effect=AssertionError("a read called the model")):
            _, _, content = self.request("GET", f"/api/chats/{chat_id}")
        self.assertEqual(json.loads(content), {**saved, "revision": chat_store.revision(saved)})

    def test_get_one_chat(self):
        chat_id = self.post({"prompt": "Hello"})[-1]["chat"]
        status, head, content = self.request("GET", f"/api/chats/{chat_id}")
        self.assertEqual(status, 200)
        self.assertIn("Cache-Control: no-store", head)
        saved = chat_store.load_chat(self.dir, chat_id)
        self.assertEqual(json.loads(content), {**saved, "revision": chat_store.revision(saved)})
        for path in [
            "/api/chats/20260101-000000-aaaaaa", "/api/chats/..%2Fx", "/api/chats/../x", "/api/chats/x", "/api/chats/",
            f"/api/chats/{chat_id}/more", f"/api/chats/{chat_id}?x=1",
        ]:
            with self.subTest(path=path):
                self.assertEqual(self.request("GET", path)[0], 404)
        self.assertEqual(self.request("GET", f"/api/chats/{chat_id}", args=self.args(chats=None))[0], 404)

    def test_get_endpoints_check_the_host(self):
        chat_id = self.post({"prompt": "Hello"})[-1]["chat"]
        for path in ("/api/chats", f"/api/chats/{chat_id}"):
            self.assertEqual(self.request("GET", path, headers={"Host": "evil.example"})[0], 403)

    def test_delete_endpoint(self):
        chat_id = self.post({"prompt": "Hello"})[-1]["chat"]
        status, _, content = self.request("DELETE", f"/api/chats/{chat_id}")
        self.assertEqual((status, json.loads(content)), (200, {"deleted": True}))
        self.assertEqual(chat_store.list_chats(self.dir), [])
        status, _, content = self.request("DELETE", f"/api/chats/{chat_id}")
        self.assertEqual((status, json.loads(content)), (200, {"deleted": False}))

    def test_delete_needs_host_and_origin_and_a_valid_id(self):
        chat_id = self.post({"prompt": "Hello"})[-1]["chat"]
        for headers in ({"Origin": None}, {"Origin": "http://evil.example"}, {"Origin": f"http://localhost:8000"}, {"Host": "evil.example"}):
            with self.subTest(headers=headers):
                self.assertEqual(self.request("DELETE", f"/api/chats/{chat_id}", headers=headers)[0], 403)
        for path in ["/api/chats/x", "/api/chats/../x", "/api/chats", "/api/chats/", "/api/chat", "/"]:
            with self.subTest(path=path):
                self.assertEqual(self.request("DELETE", path)[0], 404)
        self.assertEqual(self.request("DELETE", f"/api/chats/{chat_id}", args=self.args(chats=None))[0], 404)
        self.assertEqual(self.files(), [f"{chat_id}.json"])
        (self.dir / "20260101-000000-aaaaaa.json").write_text('{"not": "a chat"}', encoding="utf-8")
        self.assertEqual(self.request("DELETE", "/api/chats/20260101-000000-aaaaaa")[0], 404)
        self.assertTrue((self.dir / "20260101-000000-aaaaaa.json").exists())


    # The session key, browser-only chats, the reply slots and the page policy.

    BAD_KEYS = [
        ("missing", None), ("empty", ""), ("wrong", "not-the-key"), ("one character off", KEY[:-1] + "x"),
        ("a prefix", KEY[:6]), ("the key and more", KEY + "x"), ("duplicate", [KEY, KEY]),
        ("duplicate with a wrong one", ["not-the-key", KEY]), ("non-ASCII", "clé-" + KEY), ("not a key's shape", "a b" + KEY), ("too long", KEY * 3),
    ]

    def routes(self, chat_id):
        return [
            ("GET", "/api/chats", None), ("GET", f"/api/chats/{chat_id}", None), ("GET", "/api/knowledge", None),
            ("POST", "/api/chat", {"prompt": "Hello", "history": []}), ("DELETE", f"/api/chats/{chat_id}", None),
        ]

    def folder_state(self):
        return {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in self.dir.iterdir()}

    def test_every_api_route_refuses_a_missing_wrong_duplicate_or_non_ascii_key(self):
        from browser_chat import ChatHandler

        chat_id = self.post({"prompt": "Hello"})[-1]["chat"]
        terminal = self.make(("From the terminal", "Hi"))
        chat_store.save_chat(self.dir, terminal)
        before = self.folder_state()
        with patch("browser_chat.lookup") as lookup, patch("browser_chat.stream_reply") as stream, \
                patch("browser_chat.pack_status") as pack, patch("chat_store.load_chat") as load, \
                patch("chat_store.list_status") as listing, patch("chat_store.delete_chat") as delete, \
                patch("chat_store.save_chat") as save, patch.object(ChatHandler, "read_request") as read:
            for method, path, payload in self.routes(chat_id):
                for name, value in self.BAD_KEYS:
                    with self.subTest(method=method, path=path, key=name):
                        status, _, content = self.request(method, path, payload, headers={"X-CsoulGPT-Key": value})
                        self.assertEqual(status, 403)
                        self.assertNotIn(b"Hello", content)
            for refused in (lookup, stream, pack, load, listing, delete, save, read):
                refused.assert_not_called()
        self.assertEqual(self.folder_state(), before)  # no byte or modified time changed, no file made or removed

    def test_a_key_of_the_wrong_shape_is_refused_before_the_compare(self):
        with patch("browser_chat.hmac.compare_digest", return_value=True) as compare:
            for value in ("not-the-key", KEY[:-1], KEY + "x", "a b" + KEY[3:], "=" * 43):
                with self.subTest(value=value):
                    self.assertEqual(self.request("GET", "/api/chats", headers={"X-CsoulGPT-Key": value})[0], 403)
            compare.assert_not_called()
            self.assertEqual(self.request("GET", "/api/chats", headers={"X-CsoulGPT-Key": "z" * 43})[0], 200)
            compare.assert_called_once()  # only a key of the right shape is compared

    def test_the_right_key_opens_every_api_route(self):
        chat_id = self.post({"prompt": "Hello"})[-1]["chat"]
        for method, path, payload in self.routes(chat_id)[:3]:
            with self.subTest(method=method, path=path):
                self.assertEqual(self.request(method, path, payload)[0], 200)
        self.assertEqual(self.post({"prompt": "Again"})[-1].get("done"), True)
        self.assertEqual(self.request("DELETE", f"/api/chats/{chat_id}")[0], 200)

    def test_a_server_without_a_key_refuses_everything(self):
        chat_id = self.post({"prompt": "Hello"})[-1]["chat"]
        for key in (None, ""):
            args = self.args(api_key=key)
            for method, path, payload in self.routes(chat_id):
                with self.subTest(key=key, method=method, path=path):
                    self.assertEqual(self.request(method, path, payload, args, headers={"X-CsoulGPT-Key": key or ""})[0], 403)
        args = self.args()
        del args.api_key  # never set up
        self.assertEqual(self.request("GET", "/api/chats", args=args)[0], 403)

    def test_the_key_is_compared_in_constant_time_as_bytes(self):
        import hmac

        import browser_chat

        with patch.object(browser_chat.hmac, "compare_digest", wraps=hmac.compare_digest) as compare:
            self.assertEqual(self.request("GET", "/api/chats")[0], 200)
        compare.assert_called_once_with(KEY.encode(), KEY.encode())

    def test_the_host_and_origin_are_checked_before_the_key(self):
        chat_id = self.post({"prompt": "Hello"})[-1]["chat"]
        for headers in ({"Host": "evil.example"}, {"Origin": "http://evil.example"}, {"Origin": None}):
            for method, path, payload in self.routes(chat_id)[3:]:
                with self.subTest(method=method, headers=headers):
                    self.assertEqual(self.request(method, path, payload, headers={**headers, "X-CsoulGPT-Key": KEY})[0], 403)

    def test_static_assets_stay_public_and_every_response_carries_the_page_policy(self):
        policy = "Content-Security-Policy: default-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        for path in ("/", "/chat.css", "/chat.js", "/markdown.js"):
            with self.subTest(path=path):
                status, head, _ = self.request("GET", path, headers={"X-CsoulGPT-Key": None})
                self.assertEqual(status, 200)
                self.assertIn(policy + "\r\n", head + "\r\n")
        self.assertEqual(self.request("GET", "/other", headers={"X-CsoulGPT-Key": None})[0], 404)
        self.assertIn(policy, self.request("GET", "/api/chats")[1])
        with patch("browser_chat.stream_reply", side_effect=lambda *_, **__: (chunk for chunk in ["ok"])):
            self.assertIn(policy, self.request("POST", "/api/chat", {"prompt": "Hi", "history": []})[1])

    def test_terminal_chats_are_not_listed_opened_or_deleted_through_the_browser(self):
        mine = self.post({"prompt": "Hello"})[-1]["chat"]
        others = [self.make(("Private terminal words", "Hi")), self.make(("Private other words", "Hi"), source="import")]
        for other in others:
            chat_store.save_chat(self.dir, other)
        _, _, content = self.request("GET", "/api/chats")
        self.assertEqual([item["id"] for item in json.loads(content)["chats"]], [mine])
        self.assertNotIn(b"Private", content)
        for other in others:
            path = self.dir / f"{other['id']}.json"
            before = (path.read_bytes(), path.stat().st_mtime_ns)
            for method in ("GET", "DELETE"):
                with self.subTest(method=method, source=other["source"]):
                    status, _, content = self.request(method, f"/api/chats/{other['id']}")
                    self.assertEqual(status, 404)
                    self.assertNotIn(b"Private", content)
            self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)
        self.assertEqual(self.request("GET", f"/api/chats/{mine}")[0], 200)

    def test_the_command_line_still_deletes_a_terminal_chat(self):
        from main import show_saved_chats

        terminal = self.make(("From the terminal", "Hi"))
        chat_store.save_chat(self.dir, terminal)
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(show_saved_chats(SimpleNamespace(action="delete", id=terminal["id"], chats=str(self.dir))), 0)
        self.assertIn(f"Deleted {terminal['id']}.", output.getvalue())
        self.assertEqual(chat_store.list_chats(self.dir), [])

    def assert_both_slots_free(self, slots):
        taken = [slots.acquire(blocking=False) for _ in range(3)]
        self.assertEqual(taken, [True, True, False])
        slots.release()
        slots.release()

    def test_a_reply_slot_is_given_back_on_every_way_out(self):
        from local_chat import ChatError, ReplyCancelled

        def reply(*_, **__):
            return (chunk for chunk in ["ok"])

        def failing(error):
            def stream(*_, **__):
                raise error
            return stream

        anonymous = {"prompt": "Hi", "history": []}
        stale = {"prompt": "Hi", "history": [], "chat": chat_store.new_id(), "turn": "t9", "revision": "0" * 64}
        cases = [
            ("an ordinary reply", anonymous, reply, {}),
            ("a shortcut reply", {"prompt": "How many letters?", "history": HISTORY}, failing(AssertionError), {}),
            ("a reply the page stopped", anonymous, failing(ReplyCancelled("stopped")), {}),
            ("a page that is gone", anonymous, reply, {"gone": True}),
            ("a model error", anonymous, failing(ChatError("down")), {}),
            ("a conflict", stale, failing(AssertionError), {}),
            ("a bad request", {"prompt": " ", "history": []}, failing(AssertionError), {}),
            ("a lost connection", anonymous, reply, {"send": Mock(side_effect=BrokenPipeError)}),
        ]
        for name, payload, stream, options in cases:
            with self.subTest(name):
                args = self.args()
                with patch("browser_chat.stream_reply", side_effect=stream):
                    self.request("POST", "/api/chat", payload, args, **options)
                self.assert_both_slots_free(args.reply_slots)

    def test_a_third_reply_is_refused_without_reading_it_while_two_hold_the_slots(self):
        from browser_chat import ChatHandler

        args = self.args()
        slots = args.reply_slots
        self.assertTrue(slots.acquire(blocking=False) and slots.acquire(blocking=False))
        busy = "CsoulGPT is already answering in two other tabs. Wait for one to finish, then try again."
        chat = {"prompt": "Hi", "history": [], "chat": chat_store.new_id(), "turn": "t1", "revision": None}
        with patch("browser_chat.stream_reply") as stream, patch("browser_chat.lookup") as lookup, \
                patch.object(ChatHandler, "read_request") as read:
            status, _, content = self.request("POST", "/api/chat", chat, args)
            self.assertEqual(self.request("POST", "/api/chat", chat, args, headers={"X-CsoulGPT-Key": "wrong"})[0], 403)
        self.assertEqual((status, [json.loads(line) for line in content.splitlines()]), (200, [{"error": busy}]))
        for refused in (stream, lookup, read):
            refused.assert_not_called()
        self.assertFalse(self.dir.exists())  # nothing was saved
        self.assertFalse(slots.acquire(blocking=False))  # the refusal gave nothing back and took nothing
        slots.release()
        self.assertEqual(self.post({"prompt": "Hi"}, args=args)[-1].get("done"), True)  # a slot is free again

    # Compaction in the browser.

    def long_saved_chat(self, turns=22):
        saved = chat_store.new_chat(model="m", source="browser")
        for n in range(turns):
            chat_store.add_turn(saved, f"Question about {tag(100 + n)}", words(tag(n), 1400))
        chat_store.save_chat(self.dir, saved, new=True)
        return saved

    def compacting_args(self, summarizer=None, **extra):
        summarizer = summarizer or FakeSummarizer(lambda messages, unsupported: f"They discussed {messages[1]['content'].split()[0]}.")
        return self.args(compact=True, summarizer=summarizer, compaction_cache=SummaryCache(), **extra)

    @staticmethod
    def page_history(saved, offset=0):
        return [{"role": m["role"], "content": m["content"]} for m in saved["messages"]][offset:]

    def post_seen(self, payload, args, gone=False):
        """Post a chat request and return (events, the messages that went to the model, or None)."""
        seen = []

        def stream(_args, messages, **__):
            seen.append(messages)
            yield "ok"

        with patch("browser_chat.stream_reply", side_effect=stream):
            status, _, content = self.request("POST", "/api/chat", self.page_payload(payload), args, gone=gone)
        self.assertEqual(status, 200)
        return [json.loads(line) for line in content.splitlines()], (seen[0] if seen else None)

    def test_compacting_is_announced_before_the_reply_and_the_summaries_are_saved_beside_untouched_messages(self):
        saved = self.long_saved_chat()
        before = json.dumps(saved["messages"], sort_keys=True)
        args = self.compacting_args()
        events, messages = self.post_seen({"prompt": "Next", "history": self.page_history(saved), "chat": saved["id"]}, args)
        self.assertEqual(events[0], {"status": "compacting"})
        self.assertEqual([next(iter(event)) for event in events], ["status", "text", "done"])
        self.assertEqual(events[-1]["chat"], saved["id"])
        self.assertTrue(messages[1]["content"].startswith(MEMORY_HEADER))
        reloaded = chat_store.load_chat(self.dir, saved["id"])
        self.assertEqual(json.dumps(reloaded["messages"][:-2], sort_keys=True), before)
        self.assertEqual([m["content"] for m in reloaded["messages"][-2:]], ["Next", "ok"])
        entries = chat_store.valid_summaries(reloaded)
        self.assertEqual(len(entries), len(args.summarizer.calls))
        self.assertEqual(len(compaction.stored_summaries(reloaded, "m", chat_store.valid_summaries)), len(entries))

    def test_nothing_is_announced_or_saved_when_the_chat_fits_or_compaction_is_off(self):
        saved = self.long_saved_chat(turns=3)
        events, messages = self.post_seen(
            {"prompt": "Next", "history": self.page_history(saved), "chat": saved["id"]}, self.compacting_args(),
        )
        self.assertEqual([next(iter(event)) for event in events], ["text", "done"])
        self.assertEqual(len(messages), 1 + 6 + 1)
        long = self.long_saved_chat()
        off = self.args(summarizer=FakeSummarizer())
        events, messages = self.post_seen({"prompt": "Next", "history": self.page_history(long), "chat": long["id"]}, off)
        self.assertEqual([next(iter(event)) for event in events], ["text", "done"])
        self.assertEqual(off.summarizer.calls, [])
        self.assertNotIn("summaries", chat_store.load_chat(self.dir, long["id"]))
        self.assertFalse(any(m["content"].startswith(MEMORY_HEADER) for m in messages))

    def test_a_chat_that_is_not_saved_is_still_compacted(self):
        saved = self.long_saved_chat()
        args = self.compacting_args(chats=None)
        events, messages = self.post_seen({"prompt": "Next", "history": self.page_history(saved)}, args)
        self.assertEqual(events[0], {"status": "compacting"})
        self.assertEqual(events[-1], {"done": True})
        self.assertTrue(messages[1]["content"].startswith(MEMORY_HEADER))

    def test_identical_history_in_two_chats_does_not_share_cached_summaries(self):
        first = self.long_saved_chat()
        second = self.long_saved_chat()
        args = self.compacting_args()
        for saved in (first, second):
            events, _ = self.post_seen({"prompt": "Next", "chat": saved["id"]}, args)
            self.assertEqual(events[0], {"status": "compacting"})

    def marking_args(self, **extra):
        """Compacting arguments whose every summary holds a marker no other summary has."""
        made = []

        def summarize(messages, unsupported):
            made.append(tag(5000 + len(made)))
            return f"They discussed {made[-1]}."

        return self.compacting_args(summarizer=FakeSummarizer(summarize), **extra), made

    @staticmethod
    def markers_in(messages, made):
        text = "\n".join(message["content"] for message in messages)
        return {marker for marker in made if marker in text}

    def test_two_simultaneous_chats_with_identical_chunks_never_see_each_others_summaries(self):
        first, second = self.long_saved_chat(), self.long_saved_chat()  # the same messages, two ids
        args, made = self.marking_args()
        _, one = self.post_seen({"prompt": "Next", "history": self.page_history(first), "chat": first["id"]}, args)
        made_one = set(made)
        _, two = self.post_seen({"prompt": "Next", "history": self.page_history(second), "chat": second["id"]}, args)
        made_two = set(made) - made_one
        self.assertTrue(made_one and made_two)
        self.assertEqual(self.markers_in(one, made) - made_one, set())
        self.assertTrue(self.markers_in(two, made) and self.markers_in(two, made) <= made_two)
        # Back to the first chat while the second is open: it keeps its own summaries and none of the second's.
        reloaded = chat_store.load_chat(self.dir, first["id"])
        calls = len(made)
        _, again = self.post_seen({"prompt": "Next again", "history": self.page_history(reloaded), "chat": first["id"]}, args)
        self.assertEqual(len(made), calls)  # its own summaries were reused
        self.assertTrue(self.markers_in(again, made) and self.markers_in(again, made) <= made_one)
        for saved, own in ((first, made_one), (second, made_two)):
            found = chat_store.load_chat(self.dir, saved["id"])
            markers = {marker for entry in chat_store.valid_summaries(found) for marker in made if marker in entry["text"]}
            self.assertTrue(markers and markers <= own)
            self.assertEqual([m["content"] for m in found["messages"][:len(saved["messages"])]], [m["content"] for m in saved["messages"]])

    def test_unsaved_chats_with_identical_chunks_never_see_each_others_summaries(self):
        saved = self.long_saved_chat()
        args, made = self.marking_args(chats=None)
        seen = []
        for _ in range(2):
            before = set(made)
            _, messages = self.post_seen({"prompt": "Next", "history": self.page_history(saved)}, args)
            new = set(made) - before
            self.assertTrue(new and self.markers_in(messages, made) <= new)
            seen.append(new)
        self.assertFalse(seen[0] & seen[1])
        # The page may send the same chat id with saving off; the scope is still its own chat.
        other = self.long_saved_chat()
        args.chats = None
        for chat_id in (saved["id"], other["id"]):
            before = set(made)
            _, messages = self.post_seen({"prompt": "Next", "history": self.page_history(saved), "chat": chat_id, "turn": "t1", "revision": None}, args)
            self.assertTrue(self.markers_in(messages, made) <= set(made) - before)

    def test_history_offset_is_validated(self):
        error = [{"error": "The message could not be read or was too large. Try a shorter message."}]
        with patch("browser_chat.stream_reply") as stream:
            for offset in (1, 3, -2, 2.0, "2", True, None, [2]):
                with self.subTest(offset=offset):
                    status, _, content = self.request("POST", "/api/chat", {"prompt": "Hi", "history": [], "history_offset": offset})
                    self.assertEqual([json.loads(line) for line in content.splitlines()], error)
            stream.assert_not_called()
        for offset in (0, 2, 10, 1000):
            with self.subTest(offset=offset):
                events = self.post({"prompt": "Hi", "history_offset": offset})
                self.assertEqual(events[0], {"text": "ok"})

    def test_a_page_that_left_out_old_messages_still_gets_the_saved_summaries(self):
        saved = self.long_saved_chat()
        args = self.compacting_args()
        self.post_seen({"prompt": "Next", "history": self.page_history(saved), "chat": saved["id"]}, args)
        reloaded = chat_store.load_chat(self.dir, saved["id"])
        entries = chat_store.valid_summaries(reloaded)
        first = min(entries, key=lambda entry: entry["start"])
        offset = 2 * first["end"]
        later = self.compacting_args()
        events, messages = self.post_seen(
            {"prompt": "Again", "history": self.page_history(reloaded, offset), "history_offset": offset, "chat": saved["id"]}, later,
        )
        self.assertIn(first["text"], messages[1]["content"])
        asked = [call[0]["content"] for call, _ in later.summarizer.calls]
        self.assertNotIn(reloaded["messages"][0]["content"], asked)
        # Only the page's own part was summarized again, and what was saved is still all there.
        self.assertGreaterEqual(len(chat_store.valid_summaries(chat_store.load_chat(self.dir, saved["id"]))), len(entries))

    def test_mismatched_history_is_rejected_before_summarizing(self):
        saved = self.long_saved_chat()
        history = self.page_history(saved)
        history[0] = {**history[0], "content": "A question that was edited"}
        args = self.compacting_args()
        events, messages = self.post_seen({"prompt": "Next", "history": history, "chat": saved["id"]}, args)
        self.assertTrue(events[-1]["conflict"])
        self.assertIsNone(messages)
        self.assertEqual(args.summarizer.calls, [])
        self.assertEqual(chat_store.load_chat(self.dir, saved["id"]), saved)

    def test_malformed_summaries_in_a_saved_chat_are_ignored(self):
        saved = self.long_saved_chat()
        saved["summaries"] = ["junk", {"key": 5}, {**VALID_ENTRY, "text": None}, None]
        chat_store.save_chat(self.dir, saved)
        status, _, content = self.request("GET", f"/api/chats/{saved['id']}")
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(content)["messages"]), len(saved["messages"]))
        events, messages = self.post_seen(
            {"prompt": "Next", "history": self.page_history(saved), "chat": saved["id"]}, self.compacting_args(),
        )
        self.assertEqual(events[-1]["chat"], saved["id"])
        entries = chat_store.valid_summaries(chat_store.load_chat(self.dir, saved["id"]))
        self.assertTrue(entries)

    def test_stopping_during_summarizing_sends_nothing_and_saves_nothing(self):
        saved = self.long_saved_chat()
        args = self.compacting_args()
        events, messages = self.post_seen(
            {"prompt": "Next", "history": self.page_history(saved), "chat": saved["id"]}, args, gone=True,
        )
        self.assertEqual(events, [])
        self.assertIsNone(messages)
        self.assertEqual(args.summarizer.calls, [])
        self.assertEqual(len(args.compaction_cache), 0)
        self.assertEqual(chat_store.load_chat(self.dir, saved["id"]), saved)

    def post_fixed(self, payload, args=None):
        """Post a request that must not reach the model; return its events."""
        with patch("browser_chat.stream_reply", side_effect=AssertionError("the model was called")):
            status, _, content = self.request("POST", "/api/chat", self.page_payload(payload), args)
        self.assertEqual(status, 200)
        return [json.loads(line) for line in content.splitlines()]

    NAMED = [
        {"role": "user", "content": "hi im kelvin"}, {"role": "assistant", "content": "Hi Kelvin!"},
        {"role": "user", "content": "write an essay"}, {"role": "assistant", "content": "An essay."},
    ]

    def test_a_name_question_is_answered_without_the_model_even_on_the_first_turn(self):
        events = self.post_fixed({"prompt": "what's my name?"})
        self.assertEqual(events[0], {"text": "I don't know your name yet."})
        saved = chat_store.load_chat(self.dir, events[-1]["chat"])
        self.assertEqual([m["content"] for m in saved["messages"]], ["what's my name?", "I don't know your name yet."])

    def test_the_name_in_the_pages_history_is_answered_without_the_model(self):
        chat_id = self.seed_named_chat()
        events = self.post_fixed({"prompt": "whats my name?", "history": self.NAMED, "chat": chat_id})
        self.assertEqual(events[0], {"text": "Your name is Kelvin."})
        saved = chat_store.load_chat(self.dir, events[-1]["chat"])
        self.assertEqual([m["content"] for m in saved["messages"][-2:]], ["whats my name?", "Your name is Kelvin."])
        events = self.post_fixed({"prompt": "what's your name?", "history": self.NAMED})
        self.assertEqual(events[0], {"text": "I'm CsoulGPT."})

    def test_a_corrected_or_withdrawn_name_is_read_in_order(self):
        history = [*self.NAMED, {"role": "user", "content": "actually call me Kel"}, {"role": "assistant", "content": "Okay."}]
        self.assertEqual(self.post_fixed({"prompt": "what's my name?", "history": history})[0], {"text": "Your name is Kel."})
        history += [{"role": "user", "content": "my name isn't Kel"}, {"role": "assistant", "content": "Okay."}]
        self.assertEqual(self.post_fixed({"prompt": "what's my name?", "history": history})[0], {"text": "I don't know your name yet."})

    def seed_named_chat(self):
        saved = chat_store.new_chat(model="m", source="browser", chat_id="20260101-000000-aaaaaa")
        for user, reply in zip(self.NAMED[::2], self.NAMED[1::2]):
            chat_store.add_turn(saved, user["content"], reply["content"])  # legacy turns have no ID
        chat_store.save_chat(self.dir, saved, new=True)
        return saved["id"]

    def test_a_different_chat_starts_with_no_name(self):
        first = self.post_fixed({"prompt": "what's my name?", "history": self.NAMED, "chat": self.seed_named_chat()})
        self.assertEqual(first[0], {"text": "Your name is Kelvin."})
        second = self.post_fixed({"prompt": "what's my name?", "chat": "20260101-000000-bbbbbb"})
        self.assertEqual(second[0], {"text": "I don't know your name yet."})
        self.assertEqual(sorted(self.files()), ["20260101-000000-aaaaaa.json", "20260101-000000-bbbbbb.json"])

    def test_a_retried_name_question_cannot_replace_its_saved_reply(self):
        payload = {"prompt": "what's my name?", "chat": "20260101-000000-aaaaaa", "turn": "t1", "revision": None}
        self.post_fixed(payload)
        self.assertTrue(self.post_fixed(payload)[-1]["conflict"])
        saved = chat_store.load_chat(self.dir, "20260101-000000-aaaaaa")
        self.assertEqual([m["content"] for m in saved["messages"]], ["what's my name?", "I don't know your name yet."])

    def test_a_fixed_name_reply_is_not_saved_without_saving(self):
        events = self.post_fixed({"prompt": "what's my name?"}, args=self.args(chats=None))
        self.assertEqual(events, [{"text": "I don't know your name yet."}, {"done": True}])
        self.assertFalse(self.dir.exists())

    def test_an_unknown_name_is_not_claimed_when_the_page_left_out_older_messages(self):
        def stream(*_, **__):
            yield "Model reply"

        with patch("browser_chat.stream_reply", side_effect=stream) as sent:
            status, _, content = self.request(
                "POST", "/api/chat", {"prompt": "what's my name?", "history": self.NAMED[2:], "history_offset": 2},
            )
        self.assertEqual(sent.call_count, 1)
        self.assertEqual(json.loads(content.splitlines()[0]), {"text": "Model reply"})
        # The name is still answered when the page does hold it.
        events = self.post_fixed({"prompt": "what's my name?", "history": self.NAMED, "history_offset": 0})
        self.assertEqual(events[0], {"text": "Your name is Kelvin."})

    def test_wider_questions_a_continuation_and_a_lookup_go_to_the_model(self):
        for payload in (
            {"prompt": "my name and how many cats?", "history": self.NAMED},
            {"prompt": "who am I?", "history": self.NAMED},
            {"prompt": "what's my name?", "history": self.NAMED, "partial": "Your na"},
        ):
            with self.subTest(payload=payload):
                events = self.post(payload, chunks=("Model reply",))
                self.assertEqual(events[0], {"text": "Model reply"})
        with patch("browser_chat.lookup", return_value=[]):
            events = self.post({"prompt": "what's my name?", "history": self.NAMED, "lookup": True}, chunks=("Model reply",))
        self.assertIn({"text": "Model reply"}, events)


class BrowserRecallTests(TempDirTests):
    """Exact recall in the browser: what the page left out of a very large chat comes back from the saved copy.

    Every test runs the real handler with a fake model; the saved chat, the request the model received and the
    file on disk afterwards are what is checked.
    """

    HOST = BrowserTests.HOST
    FACT = "My sister lives in Lisbon."
    ASKED = "Where does my sister live?"
    TRANSPORT = 900 * 1024  # what web/chat.js sends of the history at most

    args = BrowserTests.args
    request = BrowserTests.request
    page_history = staticmethod(BrowserTests.page_history)

    def path(self, chat_id):
        return self.dir / f"{chat_id}.json"

    def filler(self, number, size=6000):
        """Two messages about nothing a question could match: one long word each, unlike any other."""
        return ["x" * (size + number), "y" * (size + number)]

    def seed(self, *first, exchanges=100, size=6000, before=None):
        """A saved browser chat: `first` are its opening messages, then filler exchanges. Returns the saved chat."""
        saved = chat_store.new_chat(model="m", source="browser")
        for index in range(0, len(first), 2):
            chat_store.add_turn(saved, first[index], first[index + 1])
        for number in range(exchanges):
            chat_store.add_turn(saved, *self.filler(number, size))
        chat_store.save_chat(self.dir, saved, new=True)
        return chat_store.load_chat(self.dir, saved["id"])

    def clipped(self, saved, limit=None):
        """The offset the page would send: the newest whole exchanges that fit the transport limit."""
        limit = self.TRANSPORT if limit is None else limit
        messages = self.page_history(saved)
        used, offset = 0, len(messages)
        while offset >= 2:
            cost = sum(len(json.dumps(message).encode()) for message in messages[offset - 2:offset])
            if used + cost > limit:
                break
            used += cost
            offset -= 2
        return offset

    def payload(self, saved, prompt, turn="t1", offset=None, **extra):
        offset = self.clipped(saved) if offset is None else offset
        return {
            "prompt": prompt, "chat": saved["id"], "turn": turn, "revision": chat_store.revision(saved),
            "history": self.page_history(saved, offset), "history_offset": offset, **extra,
        }

    def send(self, payload, args=None, chunks=("ok",), hook=None, gone=False, error=None):
        """Post a chat request. Returns (events, the messages sent to the model, one list per call, the stream kwargs)."""
        calls, options = [], []

        def stream(_args, messages, **keywords):
            calls.append(messages)
            options.append(keywords)
            if hook:
                hook()
            yield from chunks
            if error:
                raise error

        with patch("browser_chat.stream_reply", side_effect=stream):
            status, _, content = self.request("POST", "/api/chat", payload, args or self.recalling(), gone=gone)
        self.assertEqual(status, 200)
        return [json.loads(line) for line in content.splitlines()], calls, options

    def recalling(self, **extra):
        summarizer = FakeSummarizer(lambda messages, unsupported: "They discussed x and y.")
        return self.args(compact=True, summarizer=summarizer, compaction_cache=SummaryCache(), **extra)

    @staticmethod
    def quote(messages):
        found = [m for m in messages if m["role"] == "system" and m["content"].startswith("Exact earlier messages")]
        return found[0] if found else None

    def quoted(self, messages):
        """The (index in the saved chat, text) pairs of the quote in a request; empty when there is none."""
        quote = self.quote(messages)
        if quote is None:
            return []
        entries = [json.loads(line) for line in quote["content"].splitlines()[1:]]
        return [(entry["message"] - 1, entry["text"]) for entry in entries]  # the quote counts messages from 1

    def bytes_of(self, saved):
        return self.path(saved["id"]).read_bytes()

    # What the browser left out comes back.

    def test_a_saved_chat_over_the_transport_limit_quotes_what_the_page_left_out(self):
        saved = self.seed(self.FACT, "Noted.")
        self.assertGreater(self.path(saved["id"]).stat().st_size, self.TRANSPORT)
        offset = self.clipped(saved)
        self.assertGreater(offset, 2)  # the page omitted the opening exchange
        events, calls, _ = self.send(self.payload(saved, self.ASKED))
        self.assertTrue(events[-1].get("done"), events[-1])
        (request,) = calls
        self.assertEqual(self.quoted(request), [(0, self.FACT)])
        self.assertEqual(request[-1], {"role": "user", "content": self.ASKED})
        self.assertNotIn(self.FACT, json.dumps([m for m in request if m is not self.quote(request)]))  # only in the quote
        reloaded = chat_store.load_chat(self.dir, saved["id"])
        self.assertEqual(reloaded["messages"][:len(saved["messages"])], saved["messages"])  # recall saved nothing of its own
        self.assertEqual([m["content"] for m in reloaded["messages"][-2:]], [self.ASKED, "ok"])
        self.assertLessEqual({*reloaded} - {*saved}, {"summaries"})

    def test_a_small_page_view_with_nothing_summarized_still_recalls_from_the_saved_prefix(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=6, size=200)
        args = self.recalling()
        events, calls, _ = self.send(self.payload(saved, self.ASKED, offset=2), args)
        self.assertTrue(events[-1].get("done"))
        self.assertEqual(args.summarizer.calls, [])  # nothing needed summarizing
        (request,) = calls
        self.assertEqual(self.quoted(request), [(0, self.FACT)])
        self.assertFalse(any(m["content"].startswith("Record of earlier messages") for m in request))

    def test_a_page_that_sent_nothing_of_its_last_exchange_still_recalls(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=4)
        offset = len(saved["messages"])  # even the newest exchange was too large to send
        events, calls, _ = self.send(self.payload(saved, self.ASKED, offset=offset))
        self.assertTrue(events[-1].get("done"), events[-1])
        self.assertEqual(self.quoted(calls[0]), [(0, self.FACT)])
        reloaded = chat_store.load_chat(self.dir, saved["id"])
        self.assertEqual([m["content"] for m in reloaded["messages"][-2:]], [self.ASKED, "ok"])

    def test_prepare_accepts_an_empty_history_and_recall_reads_only_the_prefix(self):
        args = self.recalling()
        prefix = [{"role": "user", "content": self.FACT}, {"role": "assistant", "content": "Noted."}]
        view = compaction.prepare([], 2, args=args, prefix=prefix, prefix_start=0, recall=True)
        self.assertTrue(view.recallable)
        self.assertEqual([span.text for span in view.recall([], self.ASKED).spans], [self.FACT])
        plain = compaction.prepare([], 2, args=args, prefix=prefix)  # recall stays off unless asked for
        self.assertEqual(plain.recall([], self.ASKED).spans, ())
        self.assertEqual(args.summarizer.calls, [])
        self.assertEqual(compaction.prepare([], 0, args=args, recall=True).recall([], self.ASKED).spans, ())

    def test_the_prefix_the_handler_passes_is_the_saved_messages_the_page_left_out_and_only_those(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=6)
        real = compaction.prepare
        seen = []

        def spy(*arguments, **keywords):
            seen.append((arguments, keywords))
            return real(*arguments, **keywords)

        with patch("browser_chat.compaction.prepare", side_effect=spy):
            self.send(self.payload(saved, self.ASKED, offset=4))
        (arguments, keywords), = seen
        expected = [{"role": m["role"], "content": m["content"]} for m in saved["messages"][:4]]
        self.assertEqual(list(keywords["prefix"]), expected)
        self.assertEqual(keywords["prefix_start"], 0)
        self.assertIs(keywords["recall"], True)
        self.assertEqual(arguments[1], 4)

    # Corrections, across the offset.

    def test_a_correction_beside_the_assertion_in_the_prefix_is_quoted_after_it(self):
        saved = self.seed(self.FACT, "Noted.", "Actually, my sister lives in Porto.", "Noted.", exchanges=100)
        events, calls, _ = self.send(self.payload(saved, self.ASKED, offset=self.clipped(saved)))
        self.assertTrue(events[-1].get("done"))
        self.assertEqual([text for _, text in self.quoted(calls[0])], [self.FACT, "Actually, my sister lives in Porto."])

    def test_a_correction_inserted_second_in_the_prefix_is_quoted_after_the_claim_too(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=100)
        # The page holds the newest exchanges; an opening correction sits in the saved prefix beside the fact.
        chat = chat_store.load_chat(self.dir, saved["id"])
        chat["messages"][2:2] = [
            {"role": "user", "content": "Actually, my sister lives in Porto."},
            {"role": "assistant", "content": "Noted."},
        ]
        chat_store.save_chat(self.dir, chat)
        saved = chat_store.load_chat(self.dir, saved["id"])
        events, calls, _ = self.send(self.payload(saved, self.ASKED))
        self.assertTrue(events[-1].get("done"))
        self.assertEqual([text for _, text in self.quoted(calls[0])], [self.FACT, "Actually, my sister lives in Porto."])

    def test_an_assertion_in_the_prefix_and_its_correction_in_the_summarized_part_of_the_page_are_quoted_together(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=100)
        chat = chat_store.load_chat(self.dir, saved["id"])
        offset = self.clipped(saved)
        # The correction is the first exchange the page holds; compaction summarizes it, and recall still reads it.
        chat["messages"][offset:offset] = [
            {"role": "user", "content": "Actually, my sister lives in Porto."},
            {"role": "assistant", "content": "Noted."},
        ]
        chat_store.save_chat(self.dir, chat)
        saved = chat_store.load_chat(self.dir, saved["id"])
        events, calls, _ = self.send(self.payload(saved, self.ASKED, offset=offset))
        self.assertTrue(events[-1].get("done"), events[-1])
        self.assertEqual([text for _, text in self.quoted(calls[0])], [self.FACT, "Actually, my sister lives in Porto."])
        self.assertEqual(self.quoted(calls[0])[1][0], offset)

    def test_a_correction_the_page_sends_word_for_word_is_seen_beside_the_prefix_assertion(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=100)
        chat = chat_store.load_chat(self.dir, saved["id"])
        chat_store.add_turn(chat, "Actually, my sister lives in Porto.", "Noted.")  # the newest exchange, never summarized
        chat_store.save_chat(self.dir, chat)
        saved = chat_store.load_chat(self.dir, saved["id"])
        events, calls, _ = self.send(self.payload(saved, self.ASKED))
        self.assertTrue(events[-1].get("done"), events[-1])
        request = calls[0]
        correction = [i for i, m in enumerate(request) if m["content"] == "Actually, my sister lives in Porto."]
        self.assertEqual(len(correction), 1)  # the page's own message is sent as it is, once
        quote = [i for i, m in enumerate(request) if m is self.quote(request)]
        if quote:  # an older quote, if one is made, comes before the newer message and says later messages replace it
            self.assertLess(quote[0], correction[0])
            self.assertIn("replace earlier ones", request[quote[0]]["content"])

    # Stale tabs.

    def test_a_stale_tab_conflicts_then_reloading_recalls(self):
        saved = self.seed(self.FACT, "Noted.")
        stale = self.payload(saved, self.ASKED, "t1")
        # Another tab adds a turn, so this page's revision is out of date.
        chat = chat_store.load_chat(self.dir, saved["id"])
        chat_store.add_turn(chat, "From another tab", "Reply", turn_id="other")
        chat_store.save_chat(self.dir, chat)
        events, calls, _ = self.send(stale)
        self.assertEqual(calls, [])
        self.assertTrue(events[-1]["conflict"])
        self.assertEqual(len(events), 1)
        self.assertNotIn("Lisbon", json.dumps(events))
        # Reload: the detail has the new revision and the whole chat; the page clips it again and resends.
        status, _, body = self.request("GET", f"/api/chats/{saved['id']}")
        self.assertEqual(status, 200)
        detail = json.loads(body)
        fresh = chat_store.load_chat(self.dir, saved["id"])
        self.assertEqual(detail["revision"], chat_store.revision(fresh))
        events, calls, _ = self.send(self.payload(fresh, self.ASKED, "t2"))
        self.assertTrue(events[-1].get("done"), events[-1])
        self.assertEqual(self.quoted(calls[0]), [(0, self.FACT)])

    def test_a_history_that_does_not_match_the_saved_tail_is_refused_before_anything_is_read_for_recall(self):
        saved = self.seed(self.FACT, "Noted.")
        offset = self.clipped(saved)
        bad = self.payload(saved, self.ASKED, offset=offset)
        bad["history"][-1] = {**bad["history"][-1], "content": "edited"}
        events, calls, _ = self.send(bad)
        self.assertEqual(calls, [])
        self.assertTrue(events[-1]["conflict"])
        self.assertNotIn("Lisbon", json.dumps(events))
        shifted = self.payload(saved, self.ASKED, offset=offset + 2)  # a history shorter than the page claims
        shifted["history_offset"] = offset
        events, calls, _ = self.send(shifted)
        self.assertEqual(calls, [])
        self.assertTrue(events[-1]["conflict"])

    # Isolation.

    def test_two_chats_with_identical_prefixes_and_different_facts_never_cross(self):
        one = self.seed("My sister lives in Lisbon.", "Noted.", exchanges=40)
        two = self.seed("My sister lives in Oslo.", "Noted.", exchanges=40)
        args = self.recalling()  # one cache and one server, as in a real run
        for round, (chat_id, mine, other) in enumerate(((one["id"], "Lisbon", "Oslo"), (two["id"], "Oslo", "Lisbon"),
                                                        (one["id"], "Lisbon", "Oslo"), (two["id"], "Oslo", "Lisbon"))):
            saved = chat_store.load_chat(self.dir, chat_id)
            events, calls, _ = self.send(self.payload(saved, self.ASKED, offset=2, turn=f"t{round}"), args)
            self.assertTrue(events[-1].get("done"), events[-1])
            text = json.dumps(calls[0])
            self.assertIn(mine, text)
            self.assertNotIn(other, text)
        for chat_id, other in ((one["id"], "Oslo"), (two["id"], "Lisbon")):
            self.assertNotIn(other, self.path(chat_id).read_text(encoding="utf-8"))

    def test_the_saved_prefix_belongs_to_the_chat_the_page_names_even_when_two_tails_are_identical(self):
        one = self.seed("My sister lives in Lisbon.", "Noted.", exchanges=10)
        two = self.seed("My sister lives in Oslo.", "Noted.", exchanges=10)
        mixed = self.payload(one, self.ASKED, offset=2)  # the page's tail matches both chats; its id and revision name two
        mixed["chat"], mixed["revision"] = two["id"], chat_store.revision(two)
        events, calls, _ = self.send(mixed)
        self.assertTrue(events[-1].get("done"), events[-1])
        self.assertEqual(self.quoted(calls[0]), [(0, "My sister lives in Oslo.")])
        self.assertNotIn("Lisbon", json.dumps(calls[0]))
        # With the page's own revision but the other chat's id, the revision cannot match: a conflict, no model call.
        wrong = self.payload(one, self.ASKED, offset=2, turn="t9")
        wrong["chat"] = two["id"]
        events, calls, _ = self.send(wrong)
        self.assertEqual(calls, [])
        self.assertTrue(events[-1]["conflict"])

    def test_nothing_is_borrowed_from_disk_for_a_chat_that_is_new_reset_missing_or_deleted(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=10)
        other = chat_store.new_id()
        history = self.page_history(saved, 4)
        revision = chat_store.revision(saved)
        loaded = []
        real = chat_store.load_chat

        def spy(directory, chat_id, cancelled=None):
            loaded.append(chat_id)
            return real(directory, chat_id)

        cases = {
            "a different id": {"chat": other, "revision": None, "history": history, "history_offset": 4},
            "a reset page": {"chat": other, "revision": None, "history": [], "history_offset": 4},
            "a missing file": {"chat": other, "revision": revision, "history": history, "history_offset": 4},
        }
        with patch("chat_store.load_chat", side_effect=spy), patch("chat_store.list_status", side_effect=AssertionError), \
                patch("chat_store.list_chats", side_effect=AssertionError):
            for name, fields in cases.items():
                with self.subTest(name):
                    events, calls, _ = self.send({"prompt": self.ASKED, "turn": "t1", **fields})
                    self.assertEqual(calls, [])
                    self.assertTrue(events[-1]["conflict"])
            chat_store.delete_chat(self.dir, saved["id"])
            events, calls, _ = self.send(self.payload(saved, self.ASKED, offset=4))
            self.assertEqual(calls, [])
            self.assertTrue(events[-1]["conflict"])
        self.assertLessEqual(set(loaded), {other, saved["id"]})  # never another chat, and the folder was never listed

    def test_a_chat_deleted_while_it_is_answered_is_not_saved_and_is_not_recalled_afterwards(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=10)
        events, calls, _ = self.send(
            self.payload(saved, self.ASKED, offset=2), hook=lambda: chat_store.delete_chat(self.dir, saved["id"]),
        )
        self.assertEqual(self.quoted(calls[0]), [(0, self.FACT)])  # it was read before the delete
        self.assertTrue(events[-1]["conflict"])
        self.assertNotIn(self.FACT, self.path(saved["id"]).read_text())  # the file is a note without text
        events, calls, _ = self.send(self.payload(saved, "Where does my sister live now?", offset=2, turn="t2"))
        self.assertEqual(calls, [])
        self.assertTrue(events[-1]["conflict"])

    # Saving off, and chats that are not saved.

    def test_with_saving_off_no_file_is_read_and_only_the_pages_own_history_is_recalled(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=10)
        args = self.recalling(chats=None)
        page = self.page_history(saved, 4)
        with patch("chat_store.load_chat", side_effect=AssertionError("read a chat")), \
                patch("chat_store.list_status", side_effect=AssertionError), patch("builtins.open", wraps=open) as opened:
            events, calls, _ = self.send(
                {"prompt": self.ASKED, "history": page, "history_offset": 4, "chat": saved["id"], "turn": "t1", "revision": None}, args,
            )
            self.assertTrue(events[-1].get("done"))
        self.assertEqual(self.quoted(calls[0]), [])  # the fact was only in the part the page left out
        self.assertFalse([call for call in opened.call_args_list if str(self.dir) in str(call.args[0])])

    def test_a_chat_that_is_not_saved_recalls_what_compaction_hid_from_the_page_history(self):
        history = [{"role": "user", "content": self.FACT}, {"role": "assistant", "content": "Noted."}]
        for number in range(40):
            history += [{"role": "user", "content": "x" * (3000 + number)}, {"role": "assistant", "content": "y" * (3000 + number)}]
        for args in (self.recalling(chats=None), self.recalling()):  # saving off, and saving on with no chat id
            with self.subTest(saving=args.chats):
                events, calls, _ = self.send({"prompt": self.ASKED, "history": history}, args)
                self.assertTrue(events[-1].get("done"))
                self.assertEqual(self.quoted(calls[0]), [(0, self.FACT)])
        self.assertFalse(self.dir.exists())

    # The turn being continued.

    def test_a_continued_turn_is_not_part_of_the_prefix(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=10)
        chat = chat_store.load_chat(self.dir, saved["id"])
        chat_store.add_turn(chat, self.ASKED, "She lives in", truncated=True, turn_id="cut")
        chat_store.save_chat(self.dir, chat)
        saved = chat_store.load_chat(self.dir, saved["id"])
        end = len(saved["messages"]) - 2
        real = compaction.prepare
        seen = []

        def spy(*arguments, **keywords):
            seen.append(keywords["prefix"])
            return real(*arguments, **keywords)

        payload = self.payload(saved, self.ASKED, turn="cut", offset=4, partial="She lives in")
        payload["history"] = self.page_history(saved, 4)[:end - 4]
        with patch("browser_chat.compaction.prepare", side_effect=spy):
            events, calls, _ = self.send(payload, chunks=(" Lisbon.",))
        self.assertTrue(events[-1].get("done"), events[-1])
        (prefix,) = seen
        self.assertEqual(len(prefix), 4)
        self.assertNotIn(self.ASKED, [message["content"] for message in prefix])
        self.assertEqual(self.quoted(calls[0]), [(0, self.FACT)])
        self.assertEqual(calls[0][-3:-1], [{"role": "user", "content": self.ASKED}, {"role": "assistant", "content": "She lives in"}])
        self.assertEqual(chat_store.load_chat(self.dir, saved["id"])["messages"][-1]["content"], "She lives in\nLisbon.")

    # A saved chat that changes while the request is being prepared.

    def mid_prepare(self, change):
        """A prepare() that runs `change` after it has finished, as another program could while a summary is made."""
        real = compaction.prepare

        def prepare(*arguments, **keywords):
            view = real(*arguments, **keywords)
            change()
            return view

        return patch("browser_chat.compaction.prepare", side_effect=prepare)

    def test_a_chat_deleted_while_the_request_is_prepared_never_reaches_the_model(self):
        saved = self.seed(self.FACT, "Noted.")
        payload = self.payload(saved, self.ASKED)
        with self.mid_prepare(lambda: chat_store.delete_chat(self.dir, saved["id"])):
            events, calls, _ = self.send(payload)
        self.assertEqual(calls, [])
        self.assertEqual(list(events[-1]), ["error", "conflict"])
        self.assertTrue(events[-1]["conflict"])
        self.assertNotIn(self.FACT, json.dumps(events))

    def test_a_chat_updated_while_the_request_is_prepared_never_reaches_the_model(self):
        saved = self.seed(self.FACT, "Noted.")
        payload = self.payload(saved, self.ASKED)

        def update():
            newer = chat_store.load_chat(self.dir, saved["id"])
            chat_store.add_turn(newer, "Forget my sister.", "Done.")
            chat_store.save_chat(self.dir, newer, written=True)

        with self.mid_prepare(update):
            events, calls, _ = self.send(payload)
        self.assertEqual(calls, [])
        self.assertEqual(list(events[-1]), ["error", "conflict"])
        self.assertEqual(chat_store.load_chat(self.dir, saved["id"])["messages"][-2]["content"], "Forget my sister.")  # untouched

    def test_an_unchanged_chat_is_sent_as_before(self):
        saved = self.seed(self.FACT, "Noted.")
        with self.mid_prepare(lambda: None):
            events, calls, _ = self.send(self.payload(saved, self.ASKED))
        self.assertTrue(events[-1].get("done"), events)
        self.assertEqual(self.quoted(calls[0]), [(0, self.FACT)])

    def test_a_request_with_nothing_from_disk_is_not_checked_again(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=2, size=200)
        payload = self.payload(saved, "Tell me about gardens.", offset=0)
        with self.mid_prepare(lambda: chat_store.delete_chat(self.dir, saved["id"])):
            events, calls, _ = self.send(payload)
        self.assertEqual(len(calls), 1)  # nothing saved was quoted, so the model may be asked; the save then conflicts
        self.assertIn("error", events[-1])

    # The stamp comes from the file that was read, and is looked at again before every request to the model.

    def real_attempt(self, change, script):
        """A stand-in for one request to the model that, like the real one, asks the stop flag right before it sends.

        `change` runs once, in the first attempt, in the time between the last check and that ask. script is called with
        the attempt number and returns the outcome of the attempt ("ok" text, or a retry reason).
        """
        sent = []

        def attempt(args, messages, num_predict, cancelled=None, sending=None):
            if not sent:
                change()
            with replies._holding(sending):  # what the real attempt does just before connection.request
                replies._check_cancelled(cancelled)
                sent.append(messages)
            outcome = script(len(sent))
            if outcome is None:
                yield "ok"
            return outcome

        return sent, patch("csoulgpt.replies._stream_attempt", side_effect=attempt)

    def wire(self, change=None, replies_=()):
        """The real request to the model with a fake connection. `change` is a competing program's save, run in a thread
        started the moment the first request begins. replies_ are the events each request is answered with (default: one
        short reply). Returns (record, patcher): record has what was sent, whether the folder was held while each request
        was sent, and where the competing save stood while the bytes were sent and while the reply was awaited."""
        record = {"sent": [], "held": [], "writing": None, "during_reply": None, "order": []}
        writer = threading.Thread(target=lambda: (change(), record["order"].append("committed"))) if change else None
        answers = list(replies_) or [[{"message": {"content": "ok"}, "done": True, "done_reason": "stop"}]]

        class Response:
            status = 200

            def __init__(self, events):
                self.events = events

            def __enter__(self):
                return self

            def __exit__(self, *exception):
                return False

            def __iter__(self):
                return iter([json.dumps(event).encode() for event in self.events])

        class Connection:
            def request(self, method, path, body=None, headers=None):
                record["held"].append(chat_store._lock_depth > 0)
                if writer is not None and not writer.is_alive() and not record["sent"]:
                    writer.start()
                    writer.join(0.4)  # the bytes are being sent: a save must not commit now
                    record["writing"] = writer.is_alive()
                record["sent"].append(json.loads(body))
                record["order"].append("sent")

            def getresponse(self):
                if writer is not None and writer.is_alive():
                    writer.join(5)  # waiting for the reply: the folder is free, the save goes through
                record["during_reply"] = writer is None or not writer.is_alive()
                record["held_for_reply"] = chat_store._lock_depth > 0
                return Response(answers.pop(0) if len(answers) > 1 else answers[0])

            def close(self):
                pass

        return record, patch.multiple(
            "csoulgpt.replies", ollama_connection=lambda *arguments, **keywords: Connection(), _wait_for_output=lambda *arguments: None,
        )

    def test_a_save_attempted_while_the_request_is_sent_waits_and_the_request_carries_the_old_copy(self):
        saved = self.seed(self.FACT, "Noted.")
        payload = self.payload(saved, self.ASKED)

        def update():
            newer = chat_store.load_chat(self.dir, saved["id"])
            chat_store.add_turn(newer, "Forget my sister.", "Done.")
            chat_store.save_chat(self.dir, newer, written=True)

        record, patched = self.wire(update)
        with patched:
            events = self.go(payload)
        self.assertTrue(record["writing"])  # the save was held back while the bytes went out
        self.assertTrue(record["during_reply"])  # and not while the reply was awaited or streamed
        self.assertEqual(record["order"], ["sent", "committed"])
        (body,) = record["sent"]
        self.assertEqual(self.quoted(body["messages"]), [(0, self.FACT)])
        self.assertEqual(list(events[-1]), ["error", "conflict"])  # the chat moved on, so this reply is not saved over it

    def test_every_request_to_the_model_including_a_retry_is_sent_under_the_lock_and_never_awaited_under_it(self):
        saved = self.seed(self.FACT, "Noted.")
        thinking = [{"message": {"thinking": "hmm"}, "done": True, "done_reason": "stop"}]
        answer = [{"message": {"content": "ok"}, "done": True, "done_reason": "stop"}]
        record, patched = self.wire(replies_=[thinking, answer])
        with patched:
            events = self.go(self.payload(saved, self.ASKED))
        self.assertTrue(events[-1].get("done"), events)
        self.assertEqual(len(record["sent"]), 2)  # the first had no visible text, so there was a retry
        self.assertEqual(record["held"], [True, True])
        self.assertFalse(record["held_for_reply"])
        for body in record["sent"]:
            self.assertEqual(self.quoted(body["messages"]), [(0, self.FACT)])

    def test_a_request_with_nothing_quoted_from_disk_is_sent_without_the_lock(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=2, size=200)
        record, patched = self.wire()
        with patched:
            events = self.go(self.payload(saved, "Tell me about gardens.", offset=0))
        self.assertTrue(events[-1].get("done"), events)
        self.assertEqual(record["held"], [False])

    def go(self, payload, args=None):
        status, _, content = self.request("POST", "/api/chat", payload, args or self.recalling())
        self.assertEqual(status, 200)
        return [json.loads(line) for line in content.splitlines()]

    def test_a_prefix_that_the_quote_leaves_out_is_sent_without_the_lock_or_the_stamp_check(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=6, size=200)
        payload = self.payload(saved, "What is the boiling point of water?", offset=2)  # the prefix exists, nothing quotes it
        record, patched = self.wire()
        with patched, patch("browser_chat.chat_store.stamp", side_effect=AssertionError("no stamp is needed")):
            events = self.go(payload)
        self.assertTrue(events[-1].get("done"), events)
        self.assertEqual(record["held"], [False])
        # Deleted while the request was prepared: nothing from disk was quoted, so the model is still asked.
        other = self.seed(self.FACT, "Noted.", exchanges=6, size=200)
        with self.mid_prepare(lambda: chat_store.delete_chat(self.dir, other["id"])):
            events, calls, _ = self.send(self.payload(other, "What is the boiling point of water?", offset=2))
        self.assertEqual(len(calls), 1)
        self.assertIsNone(self.quote(calls[0]))

    def test_a_quote_of_messages_the_page_itself_sent_needs_no_lock_even_with_a_prefix(self):
        # The fact is the page's second exchange: below compaction's floor, so it is quoted, but it is not from disk.
        saved = self.seed("Hello", "Hi", self.FACT, "Noted.", exchanges=70)
        payload = self.payload(saved, self.ASKED, offset=2)
        record, patched = self.wire()
        with patched, patch("browser_chat.chat_store.stamp", side_effect=AssertionError("no stamp is needed")):
            events = self.go(payload)
        self.assertTrue(events[-1].get("done"), events)
        (body,) = record["sent"]
        self.assertEqual(self.quoted(body["messages"]), [(2, self.FACT)])
        self.assertEqual(record["held"], [False])

    def test_a_quote_that_holds_a_prefix_message_is_sent_under_the_lock(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=6, size=200)
        record, patched = self.wire()
        with patched:
            events = self.go(self.payload(saved, self.ASKED, offset=2))
        self.assertTrue(events[-1].get("done"), events)
        self.assertEqual(self.quoted(record["sent"][0]["messages"]), [(0, self.FACT)])
        self.assertEqual(record["held"], [True])

    def test_the_prefix_test_reads_the_indices_the_quote_holds_not_its_text(self):
        from browser_chat import quotes_the_prefix
        from csoulgpt.recall import RECALL_RULE, Quote

        line = json.dumps({"message": 3, "role": "user", "text": "x"})
        quote = Quote({"role": "system", "content": "\n".join([RECALL_RULE, line])}, [2])
        self.assertTrue(quotes_the_prefix([quote], 3))
        self.assertTrue(quotes_the_prefix([None, [quote]][1], 4))
        self.assertFalse(quotes_the_prefix([quote], 2))
        self.assertFalse(quotes_the_prefix([{"role": "system", "content": "other"}], 10))
        self.assertFalse(quotes_the_prefix(None, 10))
        # Only a quote that recall built counts: a message that merely looks like one is never read.
        self.assertFalse(quotes_the_prefix([{"role": "system", "content": "\n".join([RECALL_RULE, line])}], 10))

    def test_the_prefix_test_survives_line_separators_and_extra_lines_in_the_quote(self):
        from browser_chat import quotes_the_prefix
        from csoulgpt.recall import Quote, find_recall

        for separator in ("\u2028", "\u2029", "\x85"):  # the ones json.dumps keeps as they are
            with self.subTest(separator=separator):
                hidden = [
                    {"role": "user", "content": f"My sister lives in Lisbon.{separator}She works nights."},
                    {"role": "assistant", "content": "Nice."},
                ] + [
                    {"role": "user" if number % 2 == 0 else "assistant", "content": f"Topic {number} is about gardening tools."}
                    for number in range(6)
                ]
                quote = find_recall("Where does my sister live?", [(0, hidden)]).render()
                self.assertIsInstance(quote, Quote)
                self.assertIn(separator, quote["content"])
                self.assertEqual(quote.indices, (0,))
                self.assertTrue(quotes_the_prefix([quote], 1))
                self.assertFalse(quotes_the_prefix([quote], 0))
                # A line that is no JSON at all, as a later change to the message may add, changes nothing.
                longer = Quote({**quote, "content": quote["content"] + "\nIf two quotes disagree, ask which is right."}, quote.indices)
                self.assertTrue(quotes_the_prefix([longer], 1))
                self.assertFalse(quotes_the_prefix([longer], 0))

    def hold_the_folder(self, seconds=15):
        """Another program that holds the folder lock until `release` is touched or `seconds` pass. Returns (process, release)."""
        ready, release = self.dir.parent / "held", self.dir.parent / "release"
        holder = subprocess.Popen([
            sys.executable, "-B", "-c",
            "import sys, time, chat_store\n"
            "from pathlib import Path\n"
            "with chat_store.locked(Path(sys.argv[1])):\n"
            "    Path(sys.argv[2]).touch()\n"
            "    end = time.monotonic() + float(sys.argv[4])\n"
            "    while time.monotonic() < end and not Path(sys.argv[3]).exists():\n"
            "        time.sleep(0.02)\n",
            str(self.dir), str(ready), str(release), str(seconds),
        ], cwd=Path(chat_store.__file__).parent)

        def stop():
            release.touch()
            holder.wait(timeout=20)

        self.addCleanup(stop)
        deadline = time.monotonic() + 20
        while not ready.exists():
            self.assertLess(time.monotonic(), deadline, "the other program never took the lock")
            time.sleep(0.02)
        return holder, release

    def test_stop_while_another_program_holds_the_folder_ends_the_request_without_sending_and_frees_the_slot(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=6, size=200)
        payload = self.payload(saved, self.ASKED, offset=2)
        args = self.recalling()
        stopped = threading.Event()

        class Stopped:
            def __bool__(self):
                return stopped.is_set()

        record, patched = self.wire()
        outcome = {}

        def post():
            outcome["result"] = self.request("POST", "/api/chat", payload, args, gone=Stopped())

        _, release = self.hold_the_folder()
        with patched:
            thread = threading.Thread(target=post)
            started = time.monotonic()
            thread.start()
            time.sleep(0.6)
            self.assertTrue(thread.is_alive())  # waiting for the folder, which is held
            self.assertEqual(record["sent"], [])
            self.assertEqual(args.reply_slots._value, 1)  # this request holds one of the two reply slots
            stopped.set()
            thread.join(timeout=5)
            self.assertFalse(thread.is_alive())
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(record["sent"], [])  # never dispatched
        status, _, content = outcome["result"]
        self.assertEqual((status, content), (200, b""))  # nothing to tell a page that stopped the reply
        self.assertEqual(args.reply_slots._value, 2)  # the slot is back
        self.assertEqual(chat_store.load_chat(self.dir, saved["id"])["messages"], saved["messages"])  # nothing saved
        release.touch()

    def test_a_request_waits_for_the_folder_while_the_page_is_still_there_and_then_goes_out(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=6, size=200)
        payload = self.payload(saved, self.ASKED, offset=2)
        record, patched = self.wire()
        _, release = self.hold_the_folder()
        outcome = {}
        with patched:
            thread = threading.Thread(target=lambda: outcome.update(events=self.go(payload)))
            thread.start()
            time.sleep(0.5)
            self.assertEqual(record["sent"], [])
            release.touch()
            thread.join(timeout=20)
            self.assertFalse(thread.is_alive())
        self.assertEqual(len(record["sent"]), 1)
        self.assertTrue(outcome["events"][-1].get("done"), outcome["events"])

    def test_a_loaded_chat_carries_the_stamp_of_the_file_it_was_read_from(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=3, size=200)
        loaded = chat_store.load_chat(self.dir, saved["id"])
        self.assertEqual(loaded.stamp, chat_store.stamp(self.dir, saved["id"]))
        self.assertEqual(loaded, saved)  # still an ordinary chat in every other way
        with patch("chat_store.stamp", return_value=None):  # a failing separate stat changes nothing about what was read
            self.assertEqual(chat_store.load_chat(self.dir, saved["id"]).stamp, loaded.stamp)
        self.assertEqual(json.loads(json.dumps(loaded)), saved)

    def test_the_stamp_is_the_one_fstat_of_the_open_file_read(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=3, size=200)
        with patch("chat_store.os.fstat", wraps=os.fstat) as fstat, patch.object(Path, "stat", side_effect=OSError("no stat")):
            loaded = chat_store.load_chat(self.dir, saved["id"])
        self.assertIsNotNone(loaded.stamp)
        self.assertEqual(fstat.call_count, 1)  # the size check and the stamp are one look at the same handle

    def test_a_stamp_that_cannot_be_read_refuses_the_request_with_the_conflict_error(self):
        saved = self.seed(self.FACT, "Noted.")
        with patch("browser_chat.chat_store.stamp", return_value=None):
            events, calls, _ = self.send(self.payload(saved, self.ASKED))
        self.assertEqual(calls, [])
        self.assertEqual(list(events[-1]), ["error", "conflict"])
        self.assertTrue(events[-1]["conflict"])

    def test_a_chat_without_a_readable_stamp_is_a_conflict_before_anything_is_prepared(self):
        saved = self.seed(self.FACT, "Noted.")
        real = chat_store.load_chat

        def without_stamp(directory, chat_id, cancelled=None):
            return dict(real(directory, chat_id))  # a plain dict: no stamp

        with patch("chat_store.load_chat", side_effect=without_stamp), patch("browser_chat.compaction.prepare", side_effect=AssertionError):
            events, calls, _ = self.send(self.payload(saved, self.ASKED))
        self.assertEqual(calls, [])
        self.assertEqual(list(events[-1]), ["error", "conflict"])

    def test_a_failed_separate_stat_cannot_switch_the_recheck_off(self):
        saved = self.seed(self.FACT, "Noted.")
        real = chat_store.stamp
        looks = []  # the first look at the file by its path fails; the later ones work

        def stamp(directory, chat_id):
            looks.append(1)
            return None if len(looks) == 1 else real(directory, chat_id)

        with patch("browser_chat.chat_store.stamp", side_effect=stamp), self.mid_prepare(lambda: chat_store.delete_chat(self.dir, saved["id"])):
            events, calls, _ = self.send(self.payload(saved, self.ASKED))
        self.assertEqual(calls, [])
        self.assertEqual(list(events[-1]), ["error", "conflict"])

    def test_a_change_between_the_last_check_and_the_request_is_refused(self):
        saved = self.seed(self.FACT, "Noted.")
        payload = self.payload(saved, self.ASKED)

        def update():
            newer = chat_store.load_chat(self.dir, saved["id"])
            chat_store.add_turn(newer, "Forget my sister.", "Done.")
            chat_store.save_chat(self.dir, newer, written=True)

        sent, patched = self.real_attempt(update, lambda number: None)
        with patched:
            events = self.go(payload)
        self.assertEqual(sent, [])
        self.assertEqual(list(events[-1]), ["error", "conflict"])
        self.assertEqual(chat_store.load_chat(self.dir, saved["id"])["messages"][-2]["content"], "Forget my sister.")

    def test_a_change_between_the_last_check_and_the_request_by_a_delete_is_refused(self):
        saved = self.seed(self.FACT, "Noted.")
        sent, patched = self.real_attempt(lambda: chat_store.delete_chat(self.dir, saved["id"]), lambda number: None)
        with patched:
            events = self.go(self.payload(saved, self.ASKED))
        self.assertEqual(sent, [])
        self.assertEqual(list(events[-1]), ["error", "conflict"])

    def test_an_unchanged_chat_sends_one_request_and_a_retry_sends_a_second(self):
        saved = self.seed(self.FACT, "Noted.")
        sent, patched = self.real_attempt(lambda: None, lambda number: replies.REASONING_ONLY if number == 1 else None)
        with patched:
            events = self.go(self.payload(saved, self.ASKED))
        self.assertEqual(len(sent), 2)
        self.assertTrue(events[-1].get("done"), events)
        for messages in sent:
            self.assertEqual(self.quoted(messages), [(0, self.FACT)])

    def test_a_retry_is_checked_before_it_is_sent_too(self):
        saved = self.seed(self.FACT, "Noted.")
        payload = self.payload(saved, self.ASKED)

        def update():
            pass

        def script(number):
            if number == 1:  # the first attempt had no visible text; while it ended the chat was deleted
                chat_store.delete_chat(self.dir, saved["id"])
                return replies.REASONING_ONLY
            return None

        sent, patched = self.real_attempt(update, script)
        with patched:
            events = self.go(payload)
        self.assertEqual(len(sent), 1)  # the retry was never sent
        self.assertEqual(list(events[-1]), ["error", "conflict"])
        self.assertEqual(events[-1]["conflict"], True)

    def test_an_excerpts_retry_is_checked_before_it_is_sent_too(self):
        import knowledge

        saved = self.seed(self.FACT, "Noted.", exchanges=10)
        payload = self.payload(saved, self.ASKED, offset=2, lookup=True)
        passage = knowledge.Passage("Book", "", "Lisbon is the capital of Portugal.", 1.0)

        def script(number):
            if number == 1:
                chat_store.delete_chat(self.dir, saved["id"])
                return replies.EXCERPTS_LACKING
            return None

        sent, patched = self.real_attempt(lambda: None, script)
        with patched, patch("browser_chat.lookup", return_value=[passage]):
            events = self.go(payload)
        self.assertEqual(len(sent), 1)
        self.assertEqual(list(events[-1]), ["error", "conflict"])

    def test_sending_to_an_oversize_chat_is_answered_exactly_like_sending_to_an_unknown_one(self):
        saved = self.seed("Hi", "Hello", exchanges=3)
        payload = self.payload(saved, "Next", offset=2)
        unknown = {**payload, "chat": chat_store.new_id()}
        before = self.bytes_of(saved)
        with patch.object(chat_store, "MAX_CHAT_BYTES", 100), patch("chat_store.json.load", side_effect=AssertionError):
            oversize, calls, _ = self.send(payload)
            missing, other_calls, _ = self.send(unknown)
        self.assertEqual((calls, other_calls), ([], []))
        self.assertEqual(oversize, missing)
        self.assertEqual(list(oversize[-1]), ["error", "conflict"])
        self.assertEqual(self.bytes_of(saved), before)

    def lookup_without_the_quote_on_the_first_request(self):
        """Patches that make a lookup's first request carry no recall quote, while the request without excerpts has it."""
        import browser_chat
        import knowledge
        from csoulgpt.recall import RECALL_RULE

        real = browser_chat.lookup_messages

        def bare(*arguments, **keywords):
            messages, sources = real(*arguments, **keywords)
            return [m for m in messages if not (m["role"] == "system" and m["content"].startswith(RECALL_RULE))], sources

        passage = knowledge.Passage("Book", "", "Lisbon is the capital of Portugal.", 1.0)
        return patch("browser_chat.lookup", return_value=[passage]), patch("browser_chat.lookup_messages", side_effect=bare)

    def test_only_the_request_that_quotes_the_saved_copy_is_sent_under_the_lock(self):
        lacking = [{"message": {"content": "The excerpts do not mention that."}, "done": True, "done_reason": "stop"}]
        answer = [{"message": {"content": "Lisbon."}, "done": True, "done_reason": "stop"}]
        saved = self.seed(self.FACT, "Noted.", exchanges=10)
        payload = self.payload(saved, self.ASKED, offset=2, lookup=True)
        record, patched = self.wire(replies_=[lacking, answer])
        looked, bare = self.lookup_without_the_quote_on_the_first_request()
        with patched, looked, bare:
            events = self.go(payload)
        self.assertTrue(events[-1].get("done"), events)
        self.assertEqual(len(record["sent"]), 2)
        self.assertEqual([self.quoted(body["messages"]) for body in record["sent"]], [[], [(0, self.FACT)]])
        self.assertEqual(record["held"], [False, True])  # the retry that quotes the copy is locked, the first request is not

    def test_a_fallback_that_quotes_the_saved_copy_does_not_lock_a_request_that_does_not(self):
        answer = [{"message": {"content": "Lisbon."}, "done": True, "done_reason": "stop"}]
        saved = self.seed(self.FACT, "Noted.", exchanges=10)
        payload = self.payload(saved, self.ASKED, offset=2, lookup=True)
        record, patched = self.wire(replies_=[answer])
        looked, bare = self.lookup_without_the_quote_on_the_first_request()
        with patched, looked, bare:
            events = self.go(payload)
        self.assertTrue(events[-1].get("done"), events)
        self.assertEqual(self.quoted(record["sent"][0]["messages"]), [])
        self.assertEqual(record["held"], [False])

    def test_stop_while_the_first_read_waits_for_the_folder_frees_the_slot(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=6, size=200)
        payload = self.payload(saved, self.ASKED, offset=2)
        args = self.recalling()
        stopped = threading.Event()

        class Stopped:
            def __bool__(self):
                return stopped.is_set()

        record, patched = self.wire()
        outcome = {}
        _, release = self.hold_the_folder()

        def other_save():  # holds this program's lock while it waits for the folder another program holds
            with chat_store.locked(self.dir):
                pass

        blocker = threading.Thread(target=other_save)
        blocker.start()
        time.sleep(0.3)
        with patched:
            thread = threading.Thread(target=lambda: outcome.update(result=self.request("POST", "/api/chat", payload, args, gone=Stopped())))
            started = time.monotonic()
            thread.start()
            time.sleep(0.5)
            self.assertTrue(thread.is_alive())  # the first read of the saved chat is waiting
            self.assertEqual(args.reply_slots._value, 1)
            stopped.set()
            thread.join(timeout=5)
            self.assertFalse(thread.is_alive())
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(record["sent"], [])
        self.assertEqual(args.reply_slots._value, 2)
        release.touch()
        blocker.join(timeout=20)

    def test_a_request_with_nothing_quoted_from_disk_is_not_checked_at_every_attempt(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=2, size=200)
        payload = self.payload(saved, "Tell me about gardens.", offset=0)
        with patch("browser_chat.chat_store.stamp", side_effect=AssertionError("no stamp is needed")):
            sent, patched = self.real_attempt(lambda: None, lambda number: replies.REASONING_ONLY if number == 1 else None)
            with patched:
                events = self.go(payload)
        self.assertEqual(len(sent), 2)
        self.assertTrue(events[-1].get("done"), events)

    # Requests that must not change.

    def test_a_short_chat_and_no_compact_send_exactly_what_they_sent_before(self):
        for compact in (True, False):
            saved = self.seed(self.FACT, "Noted.", exchanges=2, size=200)
            args = self.recalling() if compact else self.args(compact=False, summarizer=FakeSummarizer())
            events, calls, _ = self.send(self.payload(saved, "Tell me about gardens.", offset=0), args)
            self.assertEqual(events[-1].get("done"), True, events)
            self.assertEqual(calls[0], chat_messages(self.page_history(saved), "Tell me about gardens.", 256, model="m"))
        # A big offset with --no-compact is trimmed exactly as before: no prefix, no quote, no summary.
        big = self.seed(self.FACT, "Noted.")
        off = self.args(compact=False, summarizer=FakeSummarizer())
        offset = self.clipped(big)
        with patch("browser_chat.compaction.prepare", side_effect=AssertionError):
            events, calls, _ = self.send(self.payload(big, self.ASKED, offset=offset), off)
        self.assertEqual(calls[0], chat_messages(self.page_history(big, offset), self.ASKED, 256, model="m"))
        self.assertEqual(off.summarizer.calls, [])
        self.assertNotIn("summaries", chat_store.load_chat(self.dir, big["id"]))

    def test_a_question_that_matches_nothing_in_the_prefix_changes_nothing(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=30)
        asked = "What is the boiling point of water?"
        events, calls, _ = self.send(self.payload(saved, asked, offset=2))
        self.assertIsNone(self.quote(calls[0]))
        history = self.page_history(saved, 2)
        memory = compaction.prepare(history, 2, args=self.recalling(), cache_scope=object())  # the page's own view
        self.assertEqual(calls[0], chat_messages(history, asked, 256, model="m", memory=memory))

    def test_a_lookup_request_recalls_with_and_without_its_excerpts(self):
        import knowledge

        saved = self.seed(self.FACT, "Noted.", exchanges=10)
        passage = knowledge.Passage("Book", "", "Lisbon is the capital of Portugal.", 1.0)
        with patch("browser_chat.lookup", return_value=[passage]):
            events, calls, options = self.send(self.payload(saved, self.ASKED, offset=2, lookup=True))
        self.assertTrue(events[-1].get("done"), events[-1])
        self.assertEqual(self.quoted(calls[0]), [(0, self.FACT)])
        retry = options[0]["without_excerpts"]
        self.assertEqual(self.quoted(retry), [(0, self.FACT)])
        self.assertIn("Lisbon is the capital", json.dumps(calls[0]))
        self.assertNotIn("Lisbon is the capital", json.dumps(retry))
        self.assertTrue(chat_store.load_chat(self.dir, saved["id"])["messages"][-2]["lookup"])

    # Reads change nothing.

    def test_a_request_that_ends_without_a_save_leaves_the_file_byte_for_byte(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=20)
        before = self.bytes_of(saved)
        payload = self.payload(saved, self.ASKED, offset=2)
        for name, options in {
            "a reply the page stopped": {"gone": True},
            "a model error": {"error": ChatError("down"), "chunks": ()},
        }.items():
            with self.subTest(name):
                self.send(payload, **options)
                self.assertEqual(self.bytes_of(saved), before)
        self.assertEqual(self.request("GET", f"/api/chats/{saved['id']}")[0], 200)
        self.assertEqual(self.bytes_of(saved), before)

    def test_a_saved_file_stays_a_version_one_chat_after_recall(self):
        saved = self.seed(self.FACT, "Noted.")
        events, calls, _ = self.send(self.payload(saved, self.ASKED))
        reloaded = chat_store.load_chat(self.dir, saved["id"])  # the same reader every earlier version uses
        self.assertEqual((reloaded["format"], reloaded["version"]), (chat_store.FORMAT, 1))
        self.assertLessEqual({*reloaded} - {*saved}, {"summaries"})
        for message in reloaded["messages"]:
            self.assertLessEqual({*message}, {"role", "content", "time", "lookup", "turn", "truncated"})
        # The earlier compactor, with recall off, reads the same file the same way and quotes nothing.
        messages = [{"role": m["role"], "content": m["content"]} for m in reloaded["messages"]]
        view = compaction.prepare(
            messages, 0, args=self.recalling(), recall=False,
            store_summaries=compaction.stored_summaries(reloaded, "m", chat_store.valid_summaries),
        )
        self.assertEqual(view.recall(messages, self.ASKED).spans, ())

    def test_stop_while_recall_is_scanning_returns_without_a_reply_or_a_save(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=100)
        before = self.bytes_of(saved)
        real = compaction.prepare
        flags = []

        def spy(*arguments, **keywords):
            flags.append(keywords["cancelled"])
            return real(*arguments, **keywords)

        # Nothing needs summarizing, so the only thing that can notice the stop is recall's scan.
        small = self.seed(self.FACT, "Noted.", exchanges=100, size=100)
        with patch("browser_chat.compaction.prepare", side_effect=spy):
            events, calls, _ = self.send(self.payload(small, self.ASKED, offset=2), gone=True)
        self.assertEqual((events, calls), ([], []))
        self.assertTrue(flags and flags[0]())  # the handler's own stop flag is what recall's scan asks
        self.assertEqual(chat_store.load_chat(self.dir, small["id"])["messages"], small["messages"])
        self.assertEqual(self.bytes_of(saved), before)

    def test_one_disk_read_per_request_before_the_model_starts(self):
        saved = self.seed(self.FACT, "Noted.", exchanges=10)
        real = chat_store.load_chat
        loads = []
        started = []

        def spy(directory, chat_id, cancelled=None):
            loads.append(chat_id)
            return real(directory, chat_id)

        with patch("chat_store.load_chat", side_effect=spy):
            self.send(self.payload(saved, self.ASKED, offset=2), hook=lambda: started.append(len(loads)))
        self.assertEqual(started, [1])  # recall used the copy that validated the page: no second read
        self.assertEqual(len(loads), 2)  # the second is the revision check under the save lock

    # A file too large to open.

    def test_load_chat_refuses_a_file_over_the_limit_without_parsing_it(self):
        self.assertEqual(chat_store.MAX_CHAT_BYTES, 64 * 1024 * 1024)
        self.assertTrue(issubclass(chat_store.ChatTooLarge, ChatStoreError))
        self.assertFalse(issubclass(chat_store.ChatTooLarge, OSError))
        saved = self.seed("Hi", "Hello", exchanges=3)
        size = self.path(saved["id"]).stat().st_size
        with patch.object(chat_store, "MAX_CHAT_BYTES", size):
            self.assertEqual(chat_store.load_chat(self.dir, saved["id"])["id"], saved["id"])  # exactly at the limit opens
        with patch.object(chat_store, "MAX_CHAT_BYTES", size - 1), patch("chat_store.json.load", side_effect=AssertionError):
            with self.assertRaises(chat_store.ChatTooLarge) as caught:
                chat_store.load_chat(self.dir, saved["id"])
        self.assertIn("too large", str(caught.exception).lower())
        self.assertIn(saved["id"], str(caught.exception))

    def test_an_oversize_chat_is_a_visible_error_a_skipped_listing_row_and_never_a_crash(self):
        saved = self.seed("Hi", "Hello", exchanges=3)
        small = self.seed("Hi", "Hello", exchanges=0)
        self.path(small["id"]).write_bytes(self.path(small["id"]).read_bytes())
        before = self.bytes_of(saved)
        payload = self.payload(saved, "Next", offset=2)
        limit = self.path(small["id"]).stat().st_size + 10
        with patch.object(chat_store, "MAX_CHAT_BYTES", limit):
            listing = chat_store.list_status(self.dir)
            self.assertEqual([item["id"] for item in listing.chats], [small["id"]])
            self.assertEqual((listing.problem, listing.skipped), (None, 1))
            status, _, body = self.request("GET", "/api/chats")
            self.assertEqual(status, 200)
            self.assertEqual((json.loads(body)["skipped"], len(json.loads(body)["chats"])), (1, 1))
            self.assertEqual(self.request("GET", f"/api/chats/{saved['id']}")[0], 404)  # as an unknown chat, see below
            events, calls, _ = self.send(payload)
            self.assertEqual(calls, [])
            self.assertEqual(list(events[-1]), ["error", "conflict"])  # as for a chat that is gone: nothing shows its size
            self.assertNotIn("large", events[-1]["error"])
            self.assertEqual(self.request("DELETE", f"/api/chats/{saved['id']}")[0], 404)
        self.assertEqual(self.bytes_of(saved), before)
        self.assertEqual(chat_store.load_chat(self.dir, saved["id"])["id"], saved["id"])  # under the limit, as before

    def test_an_oversize_file_is_answered_exactly_like_an_unknown_chat_whoever_made_it(self):
        terminal = self.seed("Hi", "Hello", exchanges=3)
        terminal_file = chat_store.load_chat(self.dir, terminal["id"])
        terminal_file["source"] = "terminal"
        chat_store.save_chat(self.dir, terminal_file, written=True)
        browser = self.seed("Hi", "Hello", exchanges=3)
        unknown = chat_store.new_id()
        with patch.object(chat_store, "MAX_CHAT_BYTES", 100), patch("chat_store.json.load", side_effect=AssertionError):
            answers = {name: self.request("GET", f"/api/chats/{chat_id}") for name, chat_id in (
                ("terminal", terminal["id"]), ("browser", browser["id"]), ("unknown", unknown),
            )}
        self.assertEqual({status for status, _, _ in answers.values()}, {404})
        self.assertEqual(answers["terminal"], answers["unknown"])
        self.assertEqual(answers["browser"], answers["unknown"])
        for _, head, content in answers.values():
            self.assertNotIn(terminal["id"], head + content.decode("utf-8"))

    # A save that would push a chat over the limit.

    def test_a_save_over_the_limit_writes_nothing_and_keeps_the_old_file(self):
        self.assertTrue(issubclass(chat_store.ChatSaveTooLarge, ChatStoreError))
        self.assertTrue(issubclass(chat_store.ChatSaveTooLarge, ValueError))  # the paths that catch a failed save see it
        saved = self.seed("Hi", "Hello", exchanges=3, size=200)
        before = self.bytes_of(saved)
        chat_store.add_turn(saved, "More", "Words " * 200)
        size = len(json.dumps(saved, ensure_ascii=False, indent=1).encode("utf-8"))
        self.assertGreater(size, len(before))
        with patch.object(chat_store, "MAX_CHAT_BYTES", size - 1), patch("chat_store.os.replace", side_effect=AssertionError):
            with self.assertRaises(chat_store.ChatSaveTooLarge) as caught:
                chat_store.save_chat(self.dir, saved, written=True)
        self.assertIn("too large", str(caught.exception).lower())
        self.assertEqual(self.bytes_of(saved), before)
        self.assertEqual(self.files(), [f"{saved['id']}.json"])  # no temporary file left behind
        with patch.object(chat_store, "MAX_CHAT_BYTES", size):  # exactly at the limit is written, and can be opened again
            chat_store.save_chat(self.dir, saved, written=True)
            self.assertEqual(len(chat_store.load_chat(self.dir, saved["id"])["messages"]), len(saved["messages"]))

    def test_a_new_chat_over_the_limit_is_not_created(self):
        saved = chat_store.new_chat(model="m", source="terminal")
        chat_store.add_turn(saved, "Hi", "Hello " * 100)
        with patch.object(chat_store, "MAX_CHAT_BYTES", 100):
            with self.assertRaises(chat_store.ChatSaveTooLarge):
                chat_store.save_chat(self.dir, saved, new=True)
        self.assertEqual(self.files(), [])

    def test_the_terminal_says_so_once_and_keeps_the_old_file(self):
        recorder = chat_store.Recorder(self.dir, model="m", settings={})
        recorder.record("Hi", "Hello")
        path = self.path(recorder.chat["id"])
        before = path.read_bytes()
        errors = io.StringIO()
        with patch.object(chat_store, "MAX_CHAT_BYTES", len(before)), redirect_stderr(errors):
            recorder.record("More", "Words " * 200)
            recorder.record("Again", "Words " * 200)
        self.assertEqual(errors.getvalue().count("Could not save this chat"), 1)
        self.assertIn("too large", errors.getvalue())
        self.assertEqual(path.read_bytes(), before)

    def test_the_browser_shows_a_save_that_would_pass_the_limit_and_keeps_the_old_file(self):
        saved = self.seed("Hi", "Hello", exchanges=3, size=200)
        before = self.bytes_of(saved)
        payload = self.payload(saved, "More", offset=0)
        errors = io.StringIO()
        with patch.object(chat_store, "MAX_CHAT_BYTES", len(before) + 10), redirect_stderr(errors):
            events, calls, _ = self.send(payload, self.args(chats=self.dir, compact=False), chunks=("Words " * 200,))
        self.assertEqual(len(calls), 1)
        self.assertEqual(list(events[-1]), ["error"])  # the reply arrived but is not saved, and the page is told
        self.assertIn("too large", events[-1]["error"])
        self.assertIn("too large", errors.getvalue())
        self.assertEqual(self.bytes_of(saved), before)
        self.assertEqual(self.files(), [f"{saved['id']}.json"])
        self.assertEqual(chat_store.load_chat(self.dir, saved["id"])["id"], saved["id"])


OLD_SPANISH = "¿Cuál es la capital de España? Respóndeme en español, por favor."
OLD_CHINESE = "请用中文介绍一下长城。"
RESUME_ID = "20250102-030405-abcdef"


class ResumeTests(TempDirTests):
    """Reopening a saved browser chat and sending the next turn, against the real handler with a fake model."""

    HOST = BrowserTests.HOST
    args = BrowserTests.args
    request = BrowserTests.request
    page_history = staticmethod(BrowserTests.page_history)

    # An older file: no turn ids, no lookup flags, a message language, and fields this app does not know.
    OLD = [
        {"role": "user", "content": OLD_SPANISH, "time": "2025-01-02T03:04:05Z", "language": "es", "nota": {"ñ": ["á", 1]}},
        {"role": "assistant", "content": "La capital de España es Madrid. ¡Con mucho gusto!", "time": "2025-01-02T03:04:09Z", "language": "es"},
        {"role": "user", "content": OLD_CHINESE, "time": "2025-01-02T03:05:00Z", "lookup": True, "turn": "old-turn-2", "language": "zh"},
        {"role": "assistant", "content": "长城是中国古代的军事防御工程。", "time": "2025-01-02T03:05:30Z", "truncated": False, "language": "zh", "extra": 7},
    ]

    def path(self, chat_id=RESUME_ID):
        return self.dir / f"{chat_id}.json"

    def write_raw(self, chat):
        """Write a chat file the way this app does, without going through the store."""
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.path(chat["id"]), "w", encoding="utf-8", newline="\n") as file:
            json.dump(chat, file, ensure_ascii=False, indent=1)
        return chat["id"]

    def seed(self, chat_id=RESUME_ID, messages=None, **fields):
        chat = {
            "format": chat_store.FORMAT, "version": 1, "id": chat_id, "title": OLD_SPANISH[:20], "created": "2025-01-02T03:04:05Z",
            "updated": "2025-01-02T03:05:30Z", "source": "browser", "model": "old-model", "language": "es",
            "settings": {"temperature": 0.7}, "replay_of": None,
            "messages": json.loads(json.dumps(self.OLD if messages is None else messages)), "x_future": {"keep": ["me"]},
        }
        chat.update(fields)
        return self.write_raw(chat)

    def bytes_of(self, chat_id=RESUME_ID):
        return self.path(chat_id).read_bytes()

    def detail(self, chat_id=RESUME_ID):
        status, _, body = self.request("GET", f"/api/chats/{chat_id}")
        self.assertEqual(status, 200)
        return json.loads(body)

    def payload(self, detail, prompt, turn, **extra):
        return {
            "prompt": prompt, "chat": detail["id"], "turn": turn, "revision": detail["revision"],
            "history": self.page_history(detail), **extra,
        }

    def send(self, payload, chunks=("ok",), error=None, args=None, hook=None):
        """Post a chat request and return (events, the messages that went to the model, one list per call)."""
        calls = []

        def stream(_args, messages, **__):
            calls.append(messages)
            if hook:
                hook()
            yield from chunks
            if error:
                raise error

        with patch("browser_chat.stream_reply", side_effect=stream):
            status, _, content = self.request("POST", "/api/chat", payload, args)
        self.assertEqual(status, 200)
        return [json.loads(line) for line in content.splitlines()], calls

    def assert_refused(self, events, calls, *private):
        """A conflict that reached no model, streamed no text and carried none of the chat's words."""
        self.assertEqual(calls, [])
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0].get("conflict"))
        self.assertEqual(set(events[0]), {"error", "conflict"})
        for text in private:
            self.assertNotIn(text, json.dumps(events, ensure_ascii=False))

    def assert_readable(self, chat_id=RESUME_ID):
        saved = chat_store.load_chat(self.dir, chat_id)  # the v1 reader accepts it
        self.assertEqual((saved["format"], saved["version"]), (chat_store.FORMAT, 1))
        self.assertEqual(self.files().count(f"{chat_id}.json"), 1)
        self.assertFalse([name for name in self.files() if name.endswith(".tmp")])
        return saved

    def test_reopening_and_appending_keeps_every_old_message_and_its_metadata(self):
        self.seed()
        before = self.bytes_of()
        detail = self.detail()
        self.assertEqual(self.bytes_of(), before)  # reading is not writing
        self.assertEqual(detail["revision"], chat_store.revision(chat_store.load_chat(self.dir, RESUME_ID)))
        old = json.loads(json.dumps(self.OLD))
        events, calls = self.send(self.payload(detail, "Ahora cuéntame algo más en inglés.", "new-1"))
        self.assertEqual(len(calls), 1)
        saved = self.assert_readable()
        self.assertEqual(saved["messages"][:4], old)  # every field, known or not
        text = self.path().read_text(encoding="utf-8")
        listing = json.dumps({"m": old}, ensure_ascii=False, indent=1)
        self.assertIn(listing[len('{\n "m": '):-len("\n ]\n}")], text)  # the old messages' own text, character for character
        self.assertEqual([(m["role"], m["content"]) for m in saved["messages"][4:]], [("user", "Ahora cuéntame algo más en inglés."), ("assistant", "ok")])
        self.assertEqual(saved["messages"][4]["turn"], "new-1")
        self.assertEqual(len(saved["messages"]), 6)
        self.assertEqual(events[-1], {"done": True, "chat": RESUME_ID, "revision": chat_store.revision(saved)})
        others = {key: value for key, value in saved.items() if key not in ("messages", "updated")}
        expected = json.loads(before.decode("utf-8"))
        self.assertEqual(others, {key: value for key, value in expected.items() if key not in ("messages", "updated")})
        # The next turn rides on the revision the done event gave, with no new read, and is appended once.
        second = {
            "prompt": "Gracias.", "chat": RESUME_ID, "turn": "new-2", "revision": events[-1]["revision"],
            "history": self.page_history(saved),
        }
        again, _ = self.send(second)
        self.assertTrue(again[-1]["done"])
        saved = self.assert_readable()
        self.assertEqual([m["content"] for m in saved["messages"][4:]], ["Ahora cuéntame algo más en inglés.", "ok", "Gracias.", "ok"])
        self.assertEqual(saved["messages"][:4], old)

    def test_two_chats_with_the_same_title_never_touch_each_other(self):
        other = "20250102-030405-fedcba"
        self.seed()
        self.seed(other, messages=[
            self.OLD[0], {**self.OLD[1], "content": "Otra respuesta, otro archivo."}, *self.OLD[2:],
        ], title=OLD_SPANISH[:20])
        self.assertEqual(self.detail()["title"], self.detail(other)["title"])
        first_a, first_b = self.bytes_of(), self.bytes_of(other)
        events, _ = self.send(self.payload(self.detail(), "Solo para A.", "a-1"))
        self.assertTrue(events[-1]["done"])
        self.assertEqual(self.bytes_of(other), first_b)
        self.assertNotEqual(self.bytes_of(), first_a)
        after_a = self.bytes_of()
        events, _ = self.send(self.payload(self.detail(other), "Solo para B.", "b-1"))
        self.assertTrue(events[-1]["done"])
        self.assertEqual(self.bytes_of(), after_a)
        self.assertEqual([m["content"] for m in self.assert_readable(other)["messages"][4:]], ["Solo para B.", "ok"])
        # One chat's history and revision never unlock the other chat.
        a, b = self.detail(), self.detail(other)
        after_b = self.bytes_of(other)
        for sent in (
            {**self.payload(a, "Cruzado", "x-1"), "chat": other},
            {**self.payload(b, "Cruzado", "x-2"), "chat": RESUME_ID},
            {**self.payload(a, "Cruzado", "x-3"), "chat": other, "revision": b["revision"]},
        ):
            with self.subTest(sent=sent["turn"]):
                events, calls = self.send(sent)
                self.assert_refused(events, calls, "Otra respuesta", "Solo para A", "Solo para B")
        self.assertEqual((self.bytes_of(), self.bytes_of(other)), (after_a, after_b))

    def test_a_stale_revision_conflicts_with_no_write_no_model_call_and_no_context(self):
        self.seed()
        stale = self.detail()
        tab = chat_store.load_chat(self.dir, RESUME_ID)
        chat_store.add_turn(tab, "Otra pestaña", "Respuesta de la otra pestaña.", turn_id="tab-2")
        chat_store.save_chat(self.dir, tab)
        before = self.bytes_of()
        for prompt in ("Hola de nuevo.", "what's my name?", "How many letters?"):  # the last two are answered without the model
            with self.subTest(prompt=prompt):
                events, calls = self.send(self.payload(stale, prompt, f"s-{len(prompt)}"))
                self.assert_refused(events, calls, "Otra pestaña", "Respuesta de la otra", "Madrid", "长城")
        events, calls = self.send(self.payload(stale, "Con compactación.", "s-c"), args=self.args(compact=True))
        self.assert_refused(events, calls, "Madrid")
        self.assertEqual(self.bytes_of(), before)
        # After reading again, the same page can send.
        fresh = self.detail()
        self.assertTrue(self.send(self.payload(fresh, "Hola de nuevo.", "s-ok"))[0][-1]["done"])

    def test_a_revision_alone_catches_a_change_the_pages_history_cannot_show(self):
        self.seed()
        stale = self.detail()
        changed = json.loads(self.bytes_of())
        changed["title"] = "Renamed elsewhere"
        changed["messages"][1]["time"] = "2025-02-02T00:00:00Z"
        self.write_raw(changed)
        before = self.bytes_of()
        events, calls = self.send(self.payload(stale, "Mismos mensajes.", "rev-1"))  # its history still matches the messages
        self.assert_refused(events, calls, "Madrid")
        self.assertEqual(self.bytes_of(), before)

    def test_a_deleted_or_missing_chat_conflicts_and_is_not_recreated(self):
        self.seed()
        detail = self.detail()
        status, _, content = self.request("DELETE", f"/api/chats/{RESUME_ID}")
        self.assertEqual((status, json.loads(content)), (200, {"deleted": True}))
        tombstone = self.bytes_of()
        events, calls = self.send(self.payload(detail, "¿Sigues ahí?", "d-1"))
        self.assert_refused(events, calls, "Madrid")
        self.assertEqual(self.bytes_of(), tombstone)
        self.assertEqual(self.files(), [f"{RESUME_ID}.json"])
        # A page that believes the chat is new does not bring a deleted id back either.
        events, calls = self.send({"prompt": "¿Sigues ahí?", "chat": RESUME_ID, "turn": "d-2", "revision": None, "history": []})
        self.assert_refused(events, calls)
        self.assertEqual(self.bytes_of(), tombstone)
        # A file removed by hand: conflict, and it stays gone.
        gone = "20250102-030405-111111"
        self.seed(gone)
        detail = self.detail(gone)
        self.path(gone).unlink()
        events, calls = self.send(self.payload(detail, "¿Sigues ahí?", "d-3"))
        self.assert_refused(events, calls, "Madrid")
        self.assertEqual(self.files(), [f"{RESUME_ID}.json"])

    def test_a_chat_deleted_or_removed_while_the_reply_streams_is_not_recreated(self):
        for how in ("deleted", "removed"):
            with self.subTest(how=how):
                chat_id = {"deleted": "20250102-030405-222222", "removed": "20250102-030405-333333"}[how]
                self.seed(chat_id)

                def lose_the_chat():
                    if how == "deleted":
                        chat_store.delete_chat(self.dir, chat_id)
                    else:
                        self.path(chat_id).unlink()

                events, calls = self.send(self.payload(self.detail(chat_id), "Una más.", f"g-{how}"), hook=lose_the_chat)
                self.assertEqual(len(calls), 1)
                self.assertTrue(events[-1].get("conflict"))
                self.assertFalse([e for e in events if "done" in e])
                if how == "deleted":
                    self.assertEqual(json.loads(self.bytes_of(chat_id)), {"format": chat_store.FORMAT, "version": 1, "id": chat_id, "deleted": True})
                else:
                    self.assertNotIn(f"{chat_id}.json", self.files())

    def test_a_turn_id_that_was_already_saved_never_makes_a_second_pair(self):
        self.seed()
        detail = self.detail()
        first = self.payload(detail, "Primera.", "dup-1")
        events, _ = self.send(first)
        self.assertTrue(events[-1]["done"])
        saved = self.assert_readable()
        after = self.bytes_of()
        # The same request again, with the revision it was built on.
        events, calls = self.send(first)
        self.assert_refused(events, calls, "Madrid")
        # The same turn and prompt after the page read the chat again: the turn is complete, not replaceable.
        fresh = self.detail()
        events, calls = self.send(self.payload(fresh, "Primera.", "dup-1"))
        self.assert_refused(events, calls)
        events, calls = self.send(self.payload(fresh, "Otra cosa.", "dup-1"))
        self.assert_refused(events, calls)
        # A turn id from an older exchange, reused with a new prompt, or with its own prompt.
        for turn, prompt in (("old-turn-2", "Un mensaje nuevo."), ("old-turn-2", OLD_CHINESE), ("dup-1", OLD_SPANISH)):
            with self.subTest(turn=turn, prompt=prompt[:6]):
                events, calls = self.send(self.payload(fresh, prompt, turn))
                self.assert_refused(events, calls)
        self.assertEqual(self.bytes_of(), after)
        self.assertEqual(len(saved["messages"]), 6)

    def test_two_sends_of_one_turn_at_once_save_one_pair(self):
        self.seed()
        sent = self.payload(self.detail(), "Doble clic.", "twice")
        racing = []
        events, calls = self.send(sent, hook=lambda: racing.append(self.send(sent, chunks=("second",))))
        self.assertEqual(len(calls), 1)
        inner_events, inner_calls = racing[0]
        self.assertEqual(len(inner_calls), 1)  # both read the same revision, so both generated
        self.assertTrue(inner_events[-1].get("done"))
        self.assertTrue(events[-1].get("conflict"))  # the slower one finds the chat changed, and saves nothing
        saved = self.assert_readable()
        self.assertEqual([m["content"] for m in saved["messages"][4:]], ["Doble clic.", "second"])
        self.assertEqual([m.get("turn") for m in saved["messages"][::2]].count("twice"), 1)

    def test_a_lost_acknowledgment_conflicts_and_the_reloaded_chat_continues(self):
        self.seed()
        page = self.detail()
        events, _ = self.send(self.payload(page, "Se pierde el aviso.", "lost-1"))
        self.assertTrue(events[-1]["done"])  # saved, but the page never saw this event
        saved_bytes = self.bytes_of()
        saved = chat_store.load_chat(self.dir, RESUME_ID)
        self.assertNotEqual(chat_store.revision(saved), page["revision"])
        # The page retries the same turn with the revision and history it still holds.
        events, calls = self.send(self.payload(page, "Se pierde el aviso.", "lost-1"))
        self.assert_refused(events, calls)
        # The page's history matches the file, but the revision is the old one.
        events, calls = self.send({**self.payload(page, "Se pierde el aviso.", "lost-1"), "history": self.page_history(saved)})
        self.assert_refused(events, calls)
        self.assertEqual(self.bytes_of(), saved_bytes)
        # It reads the chat again, sees the reply, and sends the next turn.
        reread = self.detail()
        self.assertEqual(reread["messages"][-2]["content"], "Se pierde el aviso.")
        events, _ = self.send(self.payload(reread, "Y ahora la siguiente.", "lost-2"))
        self.assertTrue(events[-1]["done"])
        contents = [m["content"] for m in self.assert_readable()["messages"][4:]]
        self.assertEqual(contents, ["Se pierde el aviso.", "ok", "Y ahora la siguiente.", "ok"])

    def test_a_saved_cut_off_reply_is_finished_by_a_new_turn_and_never_replaced(self):
        chat_id = "20250102-030405-444444"
        cut = {"prompt": "请讲一个长故事。", "chat": chat_id, "turn": "cut-1", "revision": None, "history": []}
        events, _ = self.send(cut, chunks=("很久以前，", "有一座山"), error=ReplyTruncated("limit"))
        self.assertTrue(events[-1]["truncated"])
        original = chat_store.load_chat(self.dir, chat_id)["messages"]
        self.assertEqual(original[1], {**original[1], "content": "很久以前，有一座山", "truncated": True})
        before = self.bytes_of(chat_id)
        page = self.detail(chat_id)  # reopened later
        # Replacing it by its historical id without a continuation, or with the wrong one, is refused.
        replacing = [
            self.payload(page, "请讲一个长故事。", "cut-1"),
            {**self.payload(page, "请讲一个长故事。", "cut-1"), "history": []},
            self.payload(page, "请讲一个长故事。", "cut-1", partial="完全不同的开头"),
            {**self.payload(page, "请讲一个长故事。", "cut-1", partial="很久以前，有一座山"), "history": self.page_history(page)},
            self.payload(page, "另一个问题。", "cut-1", partial="很久以前，有一座山"),
        ]
        for i, sent in enumerate(replacing):
            with self.subTest(attempt=i):
                events, calls = self.send(sent)
                self.assert_refused(events, calls)
        self.assertEqual(self.bytes_of(chat_id), before)
        # A follow-up with a fresh id is a new pair after it.
        events, calls = self.send(self.payload(page, "请继续。", "cut-2"), chunks=("后来，",))
        self.assertEqual(len(calls), 1)
        saved = self.assert_readable(chat_id)
        self.assertEqual(saved["messages"][:2], original)
        self.assertTrue(saved["messages"][1]["truncated"])
        self.assertEqual([(m["content"], m.get("truncated")) for m in saved["messages"][2:]], [("请继续。", None), ("后来，", False)])
        # The old turn is no longer the latest, so even a matching continuation cannot replace it.
        later = self.detail(chat_id)
        events, calls = self.send(self.payload(later, "请讲一个长故事。", "cut-1", partial="很久以前，有一座山"))
        self.assert_refused(events, calls)
        self.assertEqual(self.assert_readable(chat_id)["messages"][:2], original)

    def test_history_that_differs_from_the_saved_messages_conflicts_before_any_model_call(self):
        self.seed()
        page = self.detail()
        full = self.page_history(page)
        edited = [dict(m) for m in full]
        edited[3] = {**edited[3], "content": "长城是中国古代的军事防御工程！"}
        before = self.bytes_of()
        wrong = {
            "edited": {"history": edited},
            "dropped pair": {"history": full[:-2]},
            "extra pair": {"history": [*full, {"role": "user", "content": "Fantasma"}, {"role": "assistant", "content": "Eco"}]},
            "empty": {"history": []},
            "offset of a full history": {"history": full, "history_offset": 2},
            "offset past the end": {"history": full[2:], "history_offset": 4},
            "offset with edited tail": {"history": [full[2], {**full[3], "content": "otra"}], "history_offset": 2},
            "offset with the head": {"history": full[:2], "history_offset": 2},
            "name shortcut over a different history": {
                "prompt": "what's my name?", "history": [{"role": "user", "content": "My name is Riley."}, {"role": "assistant", "content": "ok"}],
            },
        }
        for name, change in wrong.items():
            with self.subTest(name):
                events, calls = self.send({**self.payload(page, "Hola.", "h-1"), **change})
                self.assert_refused(events, calls, "Madrid", "长城")
        for bad in (1, 3, -2, True, "2", 2.0):  # not a whole number of exchanges
            with self.subTest(offset=bad):
                events, calls = self.send({**self.payload(page, "Hola.", "h-2"), "history": full[2:], "history_offset": bad})
                self.assertEqual(calls, [])
                self.assertEqual([list(e) for e in events], [["error"]])
        self.assertEqual(self.bytes_of(), before)

    def test_an_offset_history_that_matches_the_saved_tail_is_accepted(self):
        self.seed()
        page = self.detail()
        events, calls = self.send({**self.payload(page, "Hola.", "o-1"), "history": self.page_history(page)[2:], "history_offset": 2})
        self.assertEqual(len(calls), 1)
        self.assertTrue(events[-1]["done"])
        saved = self.assert_readable()
        self.assertEqual(saved["messages"][:4], json.loads(json.dumps(self.OLD)))
        self.assertEqual([m["content"] for m in saved["messages"][4:]], ["Hola.", "ok"])

    def test_a_terminal_or_sourceless_chat_is_not_resumed_as_a_browser_chat(self):
        private = "palabras privadas de la terminal"
        cases = {}
        cases["terminal"] = self.seed("20250102-030405-555555", source="terminal", title=private)
        cases["sourceless"] = self.seed("20250102-030405-666666", title=private)
        raw = json.loads(self.bytes_of(cases["sourceless"]))
        del raw["source"]
        self.write_raw(raw)
        cases["empty source"] = self.seed("20250102-030405-777777", source="", title=private)
        for name, chat_id in cases.items():
            with self.subTest(name):
                before = self.bytes_of(chat_id)
                raw = json.loads(before)
                right = {
                    "prompt": "Sigue.", "chat": chat_id, "turn": f"t-{name[:3]}", "revision": chat_store.revision(raw),
                    "history": [{"role": m["role"], "content": m["content"]} for m in raw["messages"]],
                }
                events, calls = self.send(right)  # even a correct hash and history do not unlock it
                self.assert_refused(events, calls, "Madrid", private)
                events, calls = self.send({**right, "revision": None, "history": []})
                self.assert_refused(events, calls, "Madrid", private)
                self.assertEqual(self.bytes_of(chat_id), before)
        self.assertEqual(len(self.files()), 3)

    def test_a_failed_write_after_streamed_text_reports_an_error_and_changes_nothing(self):
        self.seed()
        page = self.detail()
        before = self.bytes_of()
        sent = self.payload(page, "Esto no se guarda.", "fail-1")
        breakers = {
            "replace": patch("chat_store.os.replace", side_effect=OSError("disk full")),
            "save": patch("chat_store.save_chat", side_effect=OSError("disk full")),
        }
        for name, breaker in breakers.items():
            with self.subTest(name), redirect_stderr(io.StringIO()), breaker:
                events, calls = self.send(sent, chunks=("Texto ", "ya enviado."))
                self.assertEqual(len(calls), 1)
                self.assertEqual([e["text"] for e in events[:-1]], ["Texto ", "ya enviado."])
                self.assertEqual(set(events[-1]), {"error"})
                self.assertNotIn("Madrid", json.dumps(events, ensure_ascii=False))
                self.assertEqual(self.bytes_of(), before)
                self.assertEqual(self.files(), [f"{RESUME_ID}.json"])  # no half file left beside it
        # Nothing was held back: the same request, once the folder works, is saved once.
        events, _ = self.send(sent)
        self.assertTrue(events[-1]["done"])
        saved = self.assert_readable()
        self.assertEqual([m["content"] for m in saved["messages"][4:]], ["Esto no se guarda.", "ok"])

    def test_resumed_chats_stay_readable_by_the_v1_reader_and_in_english(self):
        # A chat this server made, reopened and continued several times.
        chat_id = "20250102-030405-888888"
        events, _ = self.send({"prompt": "Hello", "chat": chat_id, "turn": "r-0", "revision": None, "history": []})
        for n in range(1, 4):
            page = self.detail(chat_id)
            events, _ = self.send(self.payload(page, f"Turn {n}", f"r-{n}"), chunks=(f"Reply {n}",))
            self.assertTrue(events[-1]["done"])
        saved = self.assert_readable(chat_id)
        self.assertEqual((saved["language"], saved["source"], len(saved["messages"])), ("en", "browser", 8))
        known = {"role", "content", "time", "turn", "lookup", "truncated"}
        self.assertTrue(all(set(m) <= known and "language" not in m for m in saved["messages"]))
        self.assertEqual(
            set(saved), {"format", "version", "id", "title", "created", "updated", "source", "model", "language", "settings", "replay_of", "messages"},
        )
        self.assertEqual(events[-1]["revision"], chat_store.revision(saved))
        # An older Spanish chat keeps the language it was saved with and its extra fields, and is still one v1 file.
        self.seed()
        self.send(self.payload(self.detail(), "Hola.", "r-es"))
        old = self.assert_readable()
        self.assertEqual((old["language"], old["x_future"]), ("es", {"keep": ["me"]}))
        self.assertEqual(old["version"], 1)
        self.assertEqual(sorted(self.files()), [f"{chat_id}.json", f"{RESUME_ID}.json"])

    def test_the_folder_lock_is_free_while_a_resumed_turn_generates_and_another_tab_can_save(self):
        self.seed()
        outcome = []

        def other_tab():
            def save():
                with chat_store.locked(self.dir):
                    tab = chat_store.load_chat(self.dir, RESUME_ID)
                    chat_store.add_turn(tab, "Otra pestaña", "Respuesta de la otra pestaña.", turn_id="tab-9")
                    chat_store.save_chat(self.dir, tab)
                outcome.append("saved")

            thread = threading.Thread(target=save, daemon=True)
            thread.start()
            thread.join(10)
            outcome.append("free" if not thread.is_alive() else "held")

        events, calls = self.send(self.payload(self.detail(), "Mientras tanto.", "lock-1"), hook=other_tab)
        self.assertEqual(outcome, ["saved", "free"])  # the lock was not held while the reply streamed
        self.assertEqual(len(calls), 1)
        self.assertTrue(events[-1].get("conflict"))  # this reply was built on a revision the other tab changed
        saved = self.assert_readable()
        self.assertEqual([m["content"] for m in saved["messages"][4:]], ["Otra pestaña", "Respuesta de la otra pestaña."])
        self.assertEqual(saved["messages"][:4], json.loads(json.dumps(self.OLD)))


class CommandLineTests(TempDirTests):
    def run_main(self, argv, **chat_patch):
        import main

        output, errors = io.StringIO(), io.StringIO()
        with patch("sys.argv", ["main.py", *argv]), \
                patch("main.supports_thinking", return_value=False), patch("main.check_ollama", return_value=False) as ollama, \
                patch("main.chat", **(chat_patch or {"return_value": 0})) as chat_command, \
                patch("browser_chat.serve", return_value=0) as serve, redirect_stdout(output), redirect_stderr(errors):
            code = main.main()
        return code, chat_command, serve, ollama, output.getvalue(), errors.getvalue()

    def save(self, *turns, **kwargs):
        saved = self.make(*turns, **kwargs)
        chat_store.save_chat(self.dir, saved)
        return saved

    def test_chats_list_show_and_delete(self):
        first, second = self.save(("Older chat", "Reply one")), self.save(("Newer chat\nmore", "Reply two"))
        first["updated"], second["updated"] = "2026-01-01T00:00:00Z", "2026-03-01T00:00:00Z"
        chat_store.save_chat(self.dir, first)
        chat_store.save_chat(self.dir, second)
        code, chat_command, serve, ollama, output, errors = self.run_main(["chats", "list", "--chats", str(self.dir)])
        self.assertEqual(code, 0)
        self.assertEqual(output.splitlines(), [
            f"{second['id']}  2026-03-01T00:00:00Z  2 messages  Newer chat",
            f"{first['id']}  2026-01-01T00:00:00Z  2 messages  Older chat",
        ])
        for unused in (chat_command, serve, ollama):
            unused.assert_not_called()
        code, *_, output, errors = self.run_main(["chats", "show", second["id"], "--chats", str(self.dir)])
        self.assertEqual(code, 0)
        self.assertEqual(output.splitlines()[0], f"{second['id']}  m  en  {second['created']}")
        self.assertIn("You> Newer chat\nmore\n", output)
        self.assertIn("Bot> Reply two\n", output)
        code, *_, output, errors = self.run_main(["chats", "delete", first["id"], "--chats", str(self.dir)])
        self.assertEqual((code, output, errors), (0, f"Deleted {first['id']}.\n", ""))
        self.assertEqual([item["id"] for item in chat_store.list_chats(self.dir)], [second["id"]])

    def test_chats_show_without_a_language_prints_en(self):
        chat = self.save(("Hello", "Hi"))
        del chat["language"]
        chat_store.save_chat(self.dir, chat)
        code, *_, output, _ = self.run_main(["chats", "show", chat["id"], "--chats", str(self.dir)])
        self.assertEqual((code, output.splitlines()[0]), (0, f"{chat['id']}  m  en  {chat['created']}"))

    def test_chats_list_of_an_empty_folder(self):
        code, *_, output, _ = self.run_main(["chats", "list", "--chats", str(self.dir)])
        self.assertEqual((code, output), (0, f"No saved chats in {self.dir}.\n"))

    def test_chats_uses_the_environment_folder(self):
        saved = self.save(("Hi", "Hello"))
        os.environ[chat_store.CHATS_ENV] = str(self.dir)
        code, *_, output, _ = self.run_main(["chats", "list"])
        self.assertEqual(code, 0)
        self.assertIn(saved["id"], output)

    def test_chats_errors_exit_1(self):
        for argv in (["show", "20260101-000000-aaaaaa"], ["delete", "20260101-000000-aaaaaa"], ["show", "../x"], ["delete", "nope"]):
            with self.subTest(argv=argv):
                code, _, _, _, output, errors = self.run_main(["chats", *argv, "--chats", str(self.dir)])
                self.assertEqual((code, output), (1, ""))
                self.assertTrue(errors)
        code, _, _, _, _, errors = self.run_main(["chats", "show", "--chats", str(self.dir)])
        self.assertEqual(code, 2)
        with self.assertRaises(SystemExit):
            with redirect_stderr(io.StringIO()):
                self.run_main(["chats", "wipe"])

    def test_saving_is_on_for_the_interactive_chat_and_the_browser(self):
        _, chat_command, *_ = self.run_main(["chat", "--chats", str(self.dir)])
        self.assertEqual(chat_command.call_args.args[0].chats, self.dir)
        os.environ[chat_store.CHATS_ENV] = str(self.dir)
        _, chat_command, *_ = self.run_main(["chat"])
        self.assertEqual(chat_command.call_args.args[0].chats, self.dir)
        _, _, serve, *_ = self.run_main(["web", "--no-browser"])
        self.assertEqual(serve.call_args.args[0].chats, self.dir)
        del os.environ[chat_store.CHATS_ENV]
        _, chat_command, *_ = self.run_main(["chat"])
        self.assertEqual(chat_command.call_args.args[0].chats, chat_store.DEFAULT_CHATS_DIR)

    def test_no_save_and_one_shot_runs_do_not_save(self):
        for argv in (["chat", "--no-save"], ["chat", "--prompt", "Hi"], ["chat", "--stdin"], ["chat", "--prompt", "Hi", "--chats", str(self.dir)]):
            with self.subTest(argv=argv), patch("sys.stdin", SimpleNamespace(buffer=io.BytesIO(b"Hi"))):
                _, chat_command, *_ = self.run_main(argv)
                self.assertIsNone(chat_command.call_args.args[0].chats)
        _, _, serve, *_ = self.run_main(["web", "--no-browser", "--no-save"])
        self.assertIsNone(serve.call_args.args[0].chats)

    def test_defaults_are_unchanged(self):
        _, chat_command, *_ = self.run_main(["chat"])
        args = chat_command.call_args.args[0]
        self.assertEqual((args.model, args.replay), (DEFAULT_MODEL, None))
        self.assertFalse(hasattr(args, "replay_lines"))
        _, chat_command, *_ = self.run_main(["chat", "--model", "other"])
        self.assertEqual(chat_command.call_args.args[0].model, "other")
        with self.assertRaises(SystemExit):
            with redirect_stderr(io.StringIO()):
                self.run_main(["chat", "--model", " "])

    def test_the_old_language_option_prints_a_note_and_the_chat_goes_on(self):
        for argv in (["--language", "es"], ["--language=zh"], ["--language"], ["--language", "xx", "--model", "other"]):
            with self.subTest(argv=argv):
                code, chat_command, _, _, output, errors = self.run_main(["chat", *argv])
                self.assertEqual(code, 0)
                chat_command.assert_called_once()
                self.assertEqual(errors, "CsoulGPT replies in English only; --language was removed.\n")
                self.assertEqual(output, "")
        code, chat_command, _, _, _, errors = self.run_main(["chat"])
        self.assertEqual((code, errors), (0, ""))

    def test_replay_uses_the_saved_model(self):
        saved = self.save(("Hola", "r"), model="saved-model")
        chat_store.add_turn(saved, "Back in English", "r")
        chat_store.save_chat(self.dir, saved)
        code, chat_command, _, _, output, _ = self.run_main(["chat", "--replay", saved["id"], "--chats", str(self.dir)])
        self.assertEqual(code, 0)
        args = chat_command.call_args.args[0]
        self.assertEqual((args.model, args.replay_of), ("saved-model", saved["id"]))
        self.assertEqual(args.replay_lines, ["Hola", "Back in English"])
        self.assertEqual(args.chats, self.dir)
        self.assertEqual(output, f"Replaying chat {saved['id']}: 4 messages with saved-model.\n")

    def test_replay_flags_override_the_saved_chat(self):
        saved = self.make(("Hola", "r"), model="saved-model")
        chat_store.save_chat(self.dir, saved)
        _, chat_command, *_ = self.run_main(
            ["chat", "--replay", saved["id"], "--chats", str(self.dir), "--model", "mine"],
        )
        args = chat_command.call_args.args[0]
        self.assertEqual(args.model, "mine")
        self.assertEqual(args.replay_lines, ["Hola"])

    def test_replay_of_a_missing_chat_stops_before_ollama(self):
        for replay in ("20260101-000000-aaaaaa", "../x"):
            with self.subTest(replay=replay):
                code, chat_command, _, ollama, output, errors = self.run_main(
                    ["chat", "--replay", replay, "--chats", str(self.dir)],
                )
                self.assertEqual((code, output), (1, ""))
                self.assertTrue(errors)
                chat_command.assert_not_called()
                ollama.assert_not_called()

    def test_replay_cannot_be_combined_with_a_prompt(self):
        for extra in (["--prompt", "Hi"], ["--stdin"]):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                self.run_main(["chat", "--replay", "20260101-000000-aaaaaa", *extra])
            self.assertEqual(caught.exception.code, 2)

    def test_replay_runs_the_real_chat(self):
        saved = self.save(("Hello", "r"), ("Second", "r"))
        sent = []
        with patch("local_chat.stream_reply", side_effect=lambda args, messages, **_: sent.append(messages[-1]["content"]) or iter(["Again"])), \
                patch("builtins.input", side_effect=["/exit"]):
            code, *_, output, _ = self.run_main(["chat", "--replay", saved["id"], "--chats", str(self.dir)], side_effect=chat)
        self.assertEqual(code, 0)
        self.assertEqual(sent, ["Hello", "Second"])
        self.assertIn("You> Hello", output)
        copies = [chat_store.load_chat(self.dir, item["id"]) for item in chat_store.list_chats(self.dir) if item["id"] != saved["id"]]
        self.assertEqual(len(copies), 1)
        self.assertEqual(copies[0]["replay_of"], saved["id"])
        self.assertEqual([m["content"] for m in copies[0]["messages"]], ["Hello", "Again", "Second", "Again"])


FIXTURES = Path(__file__).resolve().parent / "fixtures"
SPANISH_CHAT = "20261201-101500-5ba15f"
CHINESE_CHAT = "20261202-093000-c41a7e"
FIXTURE_FILES = {SPANISH_CHAT: "chat-v1-spanish.json", CHINESE_CHAT: "chat-v1-chinese.json"}
SPANISH_SHOW = (
    "20261201-101500-5ba15f  lfm2.5:8b  es  2026-12-01T10:15:00Z\n"
    "You> Hola, ¿cómo estás?\n"
    "Bot> ¡Muy bien, gracias! ¿Y tú?\n"
    "You> Tell me one fact about the moon.\n"
    "Bot> The moon is slowly drifting away from Earth, about 3.8 centimeters each year.\n"
    "You> ¿Cuántas letras tiene tu última respuesta?\n"
    "Bot> 62 letras.\n"
    "You> bicycles\n"
    "Bot> Una bicicleta es un vehículo de dos ruedas.\n"
)
CHINESE_SHOW = (
    "20261202-093000-c41a7e  lfm2.5:8b  zh  2026-12-02T09:30:00Z\n"
    "You> 你好！今天过得怎么样？\n"
    "Bot> 我很好，谢谢！你呢？\n"
    "You> 17 乘以 23 等于多少？\n请只回答数字。\n"
    "Bot> 391。\n"
)


class OldChatsWithALanguageTests(TempDirTests):
    """Version 1 chats written when CsoulGPT had reply languages: read as saved, never rewritten, replayed in English."""

    run_main = CommandLineTests.run_main

    def install(self, chat_id):
        """Copy a fixture into the chats folder and return the bytes the copy holds."""
        self.dir.mkdir(parents=True, exist_ok=True)
        data = (FIXTURES / FIXTURE_FILES[chat_id]).read_bytes()
        (self.dir / f"{chat_id}.json").write_bytes(data)
        return data

    def fixture_bytes(self, chat_id):
        return (self.dir / f"{chat_id}.json").read_bytes()

    def replay(self, chat_id, lookup_pack=()):
        """Replay the saved chat in the terminal, with a stand-in model; return what the model saw and what was printed."""
        saved = chat_store.load_chat(self.dir, chat_id)
        seen = []

        def stream(args, messages, **_):
            seen.append(messages)
            yield "Reply"

        args = terminal_args(chats=self.dir, replay_lines=chat_store.replay_inputs(saved), replay_of=chat_id)
        output = io.StringIO()
        with patch("builtins.input", side_effect=["/exit"]), patch("local_chat.stream_reply", side_effect=stream), \
                patch("local_chat.knowledge.lookup", return_value=list(lookup_pack)), redirect_stdout(output):
            self.assertEqual(chat(args), 0)
        return seen, output.getvalue()

    def test_both_languages_open_and_list(self):
        for chat_id, language in ((SPANISH_CHAT, "es"), (CHINESE_CHAT, "zh")):
            with self.subTest(chat=chat_id):
                self.install(chat_id)
                saved = chat_store.load_chat(self.dir, chat_id)
                self.assertEqual((saved["language"], saved["version"]), (language, 1))  # read as saved
        found = chat_store.list_chats(self.dir)
        self.assertEqual({item["id"] for item in found}, {SPANISH_CHAT, CHINESE_CHAT})
        self.assertTrue(all("language" not in item for item in found))

    def test_chats_show_prints_each_chat_exactly_as_saved(self):
        for chat_id, expected in ((SPANISH_CHAT, SPANISH_SHOW), (CHINESE_CHAT, CHINESE_SHOW)):
            with self.subTest(chat=chat_id):
                self.install(chat_id)
                code, *_, output, errors = self.run_main(["chats", "show", chat_id, "--chats", str(self.dir)])
                self.assertEqual((code, output, errors), (0, expected, ""))

    def test_replay_lines_are_the_user_turns_with_no_language_switch(self):
        self.install(SPANISH_CHAT)
        self.install(CHINESE_CHAT)
        self.assertEqual(chat_store.replay_inputs(chat_store.load_chat(self.dir, SPANISH_CHAT)), [
            "Hola, ¿cómo estás?", "Tell me one fact about the moon.", "¿Cuántas letras tiene tu última respuesta?",
            "/lookup bicycles",
        ])
        self.assertEqual(chat_store.replay_inputs(chat_store.load_chat(self.dir, CHINESE_CHAT)), [
            "你好！今天过得怎么样？", PASTE_COMMAND, "17 乘以 23 等于多少？\n请只回答数字。", PASTE_END,
        ])
        code, chat_command, *_ = self.run_main(["chat", "--replay", SPANISH_CHAT, "--chats", str(self.dir)])
        self.assertEqual(code, 0)
        args = chat_command.call_args.args[0]
        self.assertEqual((args.model, args.replay_of), ("lfm2.5:8b", SPANISH_CHAT))
        self.assertNotIn("/language", " ".join(args.replay_lines))

    def test_the_replay_sends_every_turn_under_the_english_rule(self):
        # The letter count is answered without the model.
        for chat_id, expected in (
            (SPANISH_CHAT, ["Hola, ¿cómo estás?", "Tell me one fact about the moon.", "bicycles"]),
            (CHINESE_CHAT, ["你好！今天过得怎么样？", "17 乘以 23 等于多少？\n请只回答数字。"]),
        ):
            with self.subTest(chat=chat_id):
                self.install(chat_id)
                seen, output = self.replay(chat_id)
                self.assertEqual([messages[-1]["content"] for messages in seen], expected)
                for messages in seen:
                    self.assertEqual(messages[0], {"role": "system", "content": system_prompt(DEFAULT_MODEL)})
                    self.assertIn(ENGLISH_RULE, messages[0]["content"])
                self.assertIn(ENGLISH_REMINDER, seen[0])  # non-English text brings the English reminder, as in any chat
                self.assertNotIn("/language", output)
                self.assertNotIn(ENGLISH_ONLY.format("/language"), output)

    def test_the_files_are_never_rewritten_and_new_chats_are_english(self):
        saved_bytes = {chat_id: self.install(chat_id) for chat_id in (SPANISH_CHAT, CHINESE_CHAT)}
        for chat_id in saved_bytes:
            chat_store.load_chat(self.dir, chat_id)
        chat_store.list_chats(self.dir)
        for chat_id in saved_bytes:
            self.run_main(["chats", "show", chat_id, "--chats", str(self.dir)])
            self.run_main(["chat", "--replay", chat_id, "--chats", str(self.dir)])
            self.replay(chat_id)
        for chat_id, data in saved_bytes.items():
            self.assertEqual(self.fixture_bytes(chat_id), data)
        copies = [
            chat_store.load_chat(self.dir, item["id"]) for item in chat_store.list_chats(self.dir)
            if item["id"] not in saved_bytes
        ]
        self.assertEqual({copy["replay_of"] for copy in copies}, set(saved_bytes))
        for copy in copies:
            self.assertEqual(copy["language"], "en")
            self.assertTrue(all("language" not in message for message in copy["messages"]))


if __name__ == "__main__":
    unittest.main()
