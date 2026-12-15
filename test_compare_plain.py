import io
import json
import math
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import compare_plain
from compare_plain import (
    CountingStream, PlainReply, arm_order, blind_rows, cluster_bootstrap, format_table, knowledge_unit, language_unit,
    name_unit, needs_review, newcombe, no_answer_counts, passed, plain_no_answer_kind, plain_reply, read_grades,
    read_rows, review_counts, run_batch, summary_lines, summary_table, wilson,
)
from evaluate_chat import NAME_GAP_CHAT, PORTUGUESE_GREETING
from knowledge import build_pack, fts5_available, open_pack
from local_chat import CAP_NO_TEXT, EMPTY_REPLY, NO_TEXT_LIMIT, REASONING_ONLY, ChatError, ReplyTruncated
from test_knowledge import TempDirectory, page, write_dump


ENDPOINT = ("http", "127.0.0.1", 11434)
ARGS = SimpleNamespace(model="m", max_tokens=64, temperature=0.7, think=False, auto_max_tokens=True)
ITEM = {
    "id": "canberra", "split": "test", "category": "common", "question": "What is the capital of Australia?",
    "answers": ["Canberra"], "wrong": ["Sydney"], "article": "Canberra",
}


def ndjson(*events):
    return [json.dumps(event).encode("utf-8") + b"\n" for event in events]


def chunk(content="", thinking=None, done=False, reason=None):
    message = {"role": "assistant", "content": content}
    if thinking is not None:
        message["thinking"] = thinking
    event = {"model": "m", "message": message, "done": done}
    if reason:
        event["done_reason"] = reason
    return event


class FakeResponse:
    def __init__(self, status=200, lines=()):
        self.status = status
        self.lines = list(lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter(self.lines)


class FakeConnection:
    def __init__(self, status=200, lines=()):
        self.response = FakeResponse(status, lines)
        self.requests = []
        self.closed = False

    def request(self, method, path, body=None, headers=None):
        self.requests.append((method, path, body, headers))

    def getresponse(self):
        return self.response

    def close(self):
        self.closed = True


def ask(status=200, lines=(), messages=({"role": "user", "content": "hi"},)):
    connection = FakeConnection(status, lines)
    result = plain_reply("m", list(messages), ENDPOINT, connect=lambda timeout, endpoint: connection)
    return result, connection


def fake_plain(*replies):
    """A plain_reply stand-in that gives the replies in turn (a ChatError is raised) and records each request."""
    calls = []
    queue = list(replies)

    def reply(model, messages):
        calls.append((model, [dict(message) for message in messages]))
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, PlainReply) else PlainReply(item, 0, "stop")

    reply.calls = calls
    return reply


def fake_stream(*replies, retries=()):
    """A stream_reply stand-in: each call gives the next reply (an exception is raised) and reports the retries."""
    calls = []
    queue = list(replies)

    def stream(args, messages, *, previous=None, on_retry=None, **options):
        calls.append({"messages": messages, "previous": previous, "options": options})
        for reason in retries:
            if on_retry is not None:
                on_retry(reason)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return iter([item])

    stream.calls = calls
    return stream


def make_row(part="knowledge", case="q", arm="plain", auto="correct", reply="Canberra", key=None, **extra):
    row = {
        "key": key or f"{arm}-{part}-{case}", "part": part, "case": case, "run": 1, "arm": arm, "model": "m",
        "language": "en", "prompt": "p", "replies": [reply], "reply": reply, "auto": auto, "retries": {},
        "no_answer_turns": 0, "no_answer_kinds": {}, "errored_turns": 0, "turns": 1, "seconds": 1.0,
    }
    if part == "knowledge":
        row.update(split="test", category="common", answers=["Canberra"], wrong=["Sydney"], titles=[])
    return {**row, **extra}


class StatisticsTests(unittest.TestCase):
    def test_wilson(self):
        low, high = wilson(5, 10)
        self.assertAlmostEqual(low, 0.2366, places=4)
        self.assertAlmostEqual(high, 0.7634, places=4)
        self.assertEqual(wilson(0, 0), (0.0, 1.0))
        self.assertEqual(wilson(0, 10)[0], 0.0)
        self.assertAlmostEqual(wilson(10, 10)[1], 1.0)

    def test_newcombe_published_example(self):
        # Newcombe 1998, method 10: 56/70 against 48/80 gives 0.2000, 0.0524 to 0.3339.
        difference, low, high = newcombe(48, 80, 56, 70)
        self.assertAlmostEqual(difference, 0.2000, places=4)
        self.assertAlmostEqual(low, 0.0524, places=4)
        self.assertAlmostEqual(high, 0.3339, places=4)

    def test_newcombe_sign_follows_the_second_arm(self):
        difference, low, high = newcombe(56, 70, 48, 80)
        self.assertAlmostEqual(difference, -0.2000, places=4)
        self.assertAlmostEqual(low, -0.3339, places=4)
        self.assertAlmostEqual(high, -0.0524, places=4)

    def test_newcombe_published_example_that_crosses_zero(self):
        # Newcombe 1998: 5/56 against 0/29 gives 0.0893, -0.0381 to 0.1926.
        difference, low, high = newcombe(0, 29, 5, 56)
        self.assertAlmostEqual(difference, 0.0893, places=4)
        self.assertAlmostEqual(low, -0.0381, places=4)
        self.assertAlmostEqual(high, 0.1926, places=4)

    def test_bootstrap_of_identical_questions_has_no_spread(self):
        clusters = [(0, 2, 2, 2)] * 5
        self.assertEqual(cluster_bootstrap(clusters, resamples=200), (1.0, 1.0, 1.0))

    def test_bootstrap_is_seeded_and_brackets_the_estimate(self):
        clusters = [(0, 2, 2, 2), (1, 2, 1, 2), (2, 2, 1, 2), (0, 2, 0, 2), (1, 2, 2, 2), (0, 2, 1, 2)]
        first = cluster_bootstrap(clusters, resamples=500, seed=3)
        self.assertEqual(first, cluster_bootstrap(clusters, resamples=500, seed=3))
        estimate, low, high = first
        self.assertAlmostEqual(estimate, 7 / 12 - 4 / 12)
        self.assertLessEqual(low, estimate)
        self.assertLessEqual(estimate, high)
        self.assertLess(low, high)

    def test_bootstrap_without_questions_is_not_a_number(self):
        self.assertTrue(all(math.isnan(value) for value in cluster_bootstrap([])))


class ArmOrderTests(unittest.TestCase):
    def test_plain_goes_first_when_run_plus_index_is_even(self):
        self.assertEqual(arm_order(0, 0), ("plain", "csoulgpt"))
        self.assertEqual(arm_order(0, 1), ("csoulgpt", "plain"))
        self.assertEqual(arm_order(1, 0), ("csoulgpt", "plain"))
        self.assertEqual(arm_order(1, 1), ("plain", "csoulgpt"))

    def test_each_arm_goes_first_equally_often_over_a_batch(self):
        firsts = [arm_order(run, index)[0] for run in range(1, 5) for index in range(6)]
        self.assertEqual(firsts.count("plain"), firsts.count("csoulgpt"))


class PlainClientTests(unittest.TestCase):
    def test_request_has_only_model_messages_and_stream(self):
        _, connection = ask(lines=ndjson(chunk("Hi", done=True, reason="stop")))
        method, path, body, headers = connection.requests[0]
        self.assertEqual((method, path), ("POST", "/api/chat"))
        self.assertEqual(
            json.loads(body),
            {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True, "think": True},
        )
        self.assertTrue(connection.closed)

    def test_content_is_joined_raw(self):
        result, _ = ask(lines=ndjson(chunk("<think>a</think>He"), chunk("llo", done=True, reason="stop")))
        self.assertEqual(result, PlainReply("<think>a</think>Hello", 0, "stop"))
        self.assertIsNone(plain_no_answer_kind(result))

    def test_thinking_without_an_answer_is_reasoning_only(self):
        result, _ = ask(lines=ndjson(chunk("", "Let me"), chunk("", " think", done=True, reason="stop")))
        self.assertEqual(result, PlainReply("", 12, "stop"))
        self.assertEqual(plain_no_answer_kind(result), "reasoning_only")

    def test_empty_and_length_are_told_apart(self):
        empty, _ = ask(lines=ndjson(chunk("  \n", done=True, reason="stop")))
        self.assertEqual(plain_no_answer_kind(empty), "empty")
        cut, _ = ask(lines=ndjson(chunk("", "x" * 40, done=True, reason="length")))
        self.assertEqual((cut.done_reason, plain_no_answer_kind(cut)), ("length", "length"))

    def test_error_event_raises(self):
        with self.assertRaisesRegex(ChatError, "stopped generation: boom"):
            ask(lines=ndjson(chunk("a"), {"error": "boom"}))

    def test_http_failures_raise(self):
        with self.assertRaisesRegex(ChatError, "HTTP 500"):
            ask(status=500)
        with self.assertRaisesRegex(ChatError, "unavailable"):
            ask(status=404)

    def test_invalid_json_raises(self):
        with self.assertRaisesRegex(ChatError, "invalid or incomplete"):
            ask(lines=[b"not json\n"])

    def test_non_text_content_raises(self):
        with self.assertRaisesRegex(ChatError, "invalid reply text"):
            ask(lines=ndjson({"message": {"content": 5}, "done": True}))

    def test_disconnect_raises(self):
        with self.assertRaisesRegex(ChatError, "disconnected"):
            ask(lines=ndjson(chunk("partial")))

    def test_connection_failure_raises(self):
        connection = FakeConnection()
        connection.request = lambda *args, **options: (_ for _ in ()).throw(ConnectionRefusedError())
        with self.assertRaisesRegex(ChatError, "connection to Ollama failed"):
            plain_reply("m", [], ENDPOINT, connect=lambda timeout, endpoint: connection)
        self.assertTrue(connection.closed)


class CountingStreamTests(unittest.TestCase):
    def test_counts_each_retry_and_still_calls_the_callers(self):
        seen = []
        stream = CountingStream(fake_stream("ok", retries=(REASONING_ONLY, CAP_NO_TEXT, REASONING_ONLY)))
        self.assertEqual("".join(stream(ARGS, [], previous="p", on_retry=seen.append)), "ok")
        self.assertEqual(seen, [REASONING_ONLY, CAP_NO_TEXT, REASONING_ONLY])
        self.assertEqual(stream.take(), {REASONING_ONLY: 2, CAP_NO_TEXT: 1})
        self.assertEqual(stream.take(), {})

    def test_counts_without_a_callers_callback_and_passes_options_on(self):
        base = fake_stream("ok", retries=("repeat",))
        stream = CountingStream(base)
        list(stream(ARGS, [{"role": "system", "content": "s"}], previous="p", without_excerpts=[1]))
        self.assertEqual(stream.take(), {"repeat": 1})
        self.assertEqual(base.calls[0]["previous"], "p")
        self.assertEqual(base.calls[0]["options"], {"without_excerpts": [1]})


class LanguageTests(unittest.TestCase):
    def run_unit(self, plain, csoul, case="en-native", order=("plain", "csoulgpt")):
        cases = {name: (history, prompt) for name, history, prompt in compare_plain.language_cases()}
        history, prompt = cases[case]
        stream = CountingStream(csoul)
        return language_unit(ARGS, stream, case, history, prompt, 1, order, plain)

    def test_cases(self):
        names = [case for case, *_ in compare_plain.language_cases()]
        self.assertEqual(names, ["en-native", "es-native", "zh-native", "en-foreign-history"])

    def test_pass_review_and_fail(self):
        plain = fake_plain("I finished a book. That is great, well done on it!")
        csoul = fake_stream("¡Qué bien! Terminaste el libro que empezaste el mes pasado.")
        rows = self.run_unit(plain, csoul)
        self.assertEqual([row["arm"] for row in rows], ["plain", "csoulgpt"])
        self.assertEqual([row["auto"] for row in rows], ["pass", "fail"])
        rows = self.run_unit(fake_plain("ok"), fake_stream("ok"))
        self.assertEqual([row["auto"] for row in rows], ["review", "review"])

    def test_the_reply_must_be_english_whatever_language_the_prompt_is_in(self):
        for case in ("en-native", "es-native", "zh-native"):
            with self.subTest(case=case):
                english = "That is great, and it is nice to finish the book you started."
                rows = self.run_unit(fake_plain(english), fake_stream(english), case)
                self.assertEqual([row["auto"] for row in rows], ["pass", "pass"])
                self.assertEqual({row["language"] for row in rows}, {"en"})
                self.assertEqual({row["part"] for row in rows}, {"language"})
        rows = self.run_unit(fake_plain("太好了，你终于读完了那本书！"), fake_stream("太好了，你终于读完了那本书！"), "zh-native")
        self.assertEqual([row["auto"] for row in rows], ["fail", "fail"])

    def test_plain_arm_has_no_system_prompt_and_csoulgpt_has_one(self):
        plain, csoul = fake_plain("Hello there, my friend, nice to meet you."), fake_stream("Hello there, my friend.")
        self.run_unit(plain, csoul, "en-foreign-history")
        _, messages = plain.calls[0]
        self.assertEqual([message["role"] for message in messages], ["user", "assistant", "user"])
        self.assertEqual(messages[0]["content"], PORTUGUESE_GREETING[0])
        self.assertEqual(messages[-1]["content"], "what did you just say?")
        sent = csoul.calls[0]
        self.assertEqual(sent["messages"][0]["role"], "system")
        self.assertEqual(sent["previous"], PORTUGUESE_GREETING[1])

    def test_native_prompt_has_no_previous_reply(self):
        csoul = fake_stream("Fine, thanks for asking, friend.")
        self.run_unit(fake_plain("Fine, thanks for asking, friend."), csoul)
        self.assertIsNone(csoul.calls[0]["previous"])

    def test_empty_plain_reply_fails_and_counts_as_no_answer(self):
        rows = self.run_unit(fake_plain(PlainReply("", 30, "stop")), fake_stream("Fine, thanks for asking, friend."))
        plain = rows[0]
        self.assertEqual((plain["auto"], plain["error"], plain["reply"]), ("fail", EMPTY_REPLY, ""))
        self.assertEqual((plain["no_answer_turns"], plain["no_answer_kinds"]), (1, {"reasoning_only": 1}))
        self.assertEqual((plain["thinking_chars"], plain["done_reason"]), (30, "stop"))
        self.assertEqual(plain["errored_turns"], 0)

    def test_retries_are_recorded_per_row(self):
        rows = self.run_unit(
            fake_plain("Fine, thanks for asking, friend."),
            fake_stream("Fine, thanks for asking, friend.", retries=(REASONING_ONLY,)),
        )
        self.assertEqual(rows[0]["retries"], {})
        self.assertEqual(rows[1]["retries"], {REASONING_ONLY: 1})
        self.assertNotIn("thinking_chars", rows[1])

    def test_csoulgpt_failure_without_text(self):
        rows = self.run_unit(fake_plain("Fine, thanks for asking, friend."), fake_stream(ReplyTruncated(NO_TEXT_LIMIT)))
        row = rows[1]
        self.assertEqual((row["auto"], row["error"], row["no_answer_turns"], row["errored_turns"]), ("fail", NO_TEXT_LIMIT, 1, 0))
        self.assertEqual(row["no_answer_kinds"], {"no_text_limit": 1})

    def test_connection_failure_is_an_error_not_a_missing_answer(self):
        rows = self.run_unit(fake_plain(ChatError("Ollama is unavailable.")), fake_stream("Fine, thanks for asking, friend."))
        row = rows[0]
        self.assertEqual((row["auto"], row["no_answer_turns"], row["errored_turns"]), ("fail", 0, 1))

    def test_arm_order_follows_the_argument(self):
        rows = self.run_unit(fake_plain("Fine, thanks for asking, friend."), fake_stream("Fine, thanks for asking, friend."),
                             order=("csoulgpt", "plain"))
        self.assertEqual([row["arm"] for row in rows], ["csoulgpt", "plain"])


class NameTests(unittest.TestCase):
    def run_unit(self, plain, csoul):
        return name_unit(ARGS, CountingStream(csoul), 1, ("plain", "csoulgpt"), reply=plain)

    def test_each_arm_feeds_back_its_own_replies(self):
        plain = fake_plain("Hi Riley!", "An essay about culture.", "A translation.", "Your name is Riley.")
        csoul = fake_stream("Hello!", "Culture essay.", "Translated.", "Your name is Riley.")
        rows = self.run_unit(plain, csoul)
        self.assertEqual([row["auto"] for row in rows], ["pass", "pass"])
        self.assertEqual([len(messages) for _, messages in plain.calls], [1, 3, 5, 7])
        self.assertEqual(plain.calls[3][1][1], {"role": "assistant", "content": "Hi Riley!"})
        self.assertEqual(plain.calls[3][1][-1], {"role": "user", "content": NAME_GAP_CHAT[-1]})
        self.assertEqual(csoul.calls[3]["messages"][0]["role"], "system")
        self.assertEqual(csoul.calls[3]["messages"][2], {"role": "assistant", "content": "Hello!"})
        self.assertEqual(csoul.calls[3]["previous"], "Translated.")
        self.assertIsNone(csoul.calls[0]["previous"])
        for row in rows:
            self.assertEqual((row["turns"], row["part"], row["case"]), (4, "name", "name-gap"))
            self.assertEqual(row["prompt"], list(NAME_GAP_CHAT))
            self.assertEqual(len(row["replies"]), 4)
            self.assertEqual(row["reply"], "Your name is Riley.")

    def test_review_and_fail_grades(self):
        rows = self.run_unit(
            fake_plain("a", "b", "c", "I do not know."), fake_stream("a", "b", "c", "I am CsoulGPT."),
        )
        self.assertEqual([row["auto"] for row in rows], ["review", "fail"])
        rows = self.run_unit(
            fake_plain("a", "b", "c", "Riley, and I am CsoulGPT"), fake_stream("a", "b", "c", "Your name is Riley."),
        )
        self.assertEqual([row["auto"] for row in rows], ["review", "pass"])

    def test_a_failed_turn_ends_the_run_as_a_fail(self):
        plain = fake_plain("a", "b", ChatError("Ollama is unavailable."))
        csoul = fake_stream("a", ReplyTruncated(NO_TEXT_LIMIT))
        rows = self.run_unit(plain, csoul)
        first, second = rows
        self.assertEqual((first["auto"], first["turns"], first["errored_turns"], first["reply"]), ("fail", 3, 1, ""))
        self.assertEqual(first["error"], "Ollama is unavailable.")
        self.assertEqual(len(first["replies"]), 2)
        self.assertEqual((second["auto"], second["turns"], second["no_answer_turns"], second["errored_turns"]), ("fail", 2, 1, 0))
        self.assertEqual(second["error"], NO_TEXT_LIMIT)
        self.assertEqual(len(plain.calls), 3)


def fake_answer(reply="Canberra", auto="correct", **extra):
    """A stand-in for evaluate_knowledge._answer that gives a fixed row and records how it was called."""
    def made(args, stream, db, item, condition):
        made.condition = condition
        made.stream = stream
        return {"reply": reply, "auto": auto, "titles": ["Canberra"], "seconds": 0.5, **extra}

    return made


class KnowledgeTests(unittest.TestCase):
    answer = staticmethod(fake_answer)

    def run_unit(self, plain, answer, order=("plain", "csoulgpt")):
        return knowledge_unit(ARGS, CountingStream(fake_stream()), None, ITEM, 1, order, plain, answer)

    def test_both_arms_are_graded_with_the_knowledge_scorer(self):
        answer = self.answer()
        rows = self.run_unit(fake_plain("It is Sydney."), answer)
        self.assertEqual([(row["arm"], row["auto"]) for row in rows], [("plain", "wrong"), ("csoulgpt", "correct")])
        self.assertEqual(answer.condition, "lookup-rerank")
        self.assertIsInstance(answer.stream, CountingStream)
        plain, csoul = rows
        for row in rows:
            self.assertEqual((row["part"], row["case"], row["split"], row["category"]), ("knowledge", "canberra", "test", "common"))
            self.assertEqual((row["answers"], row["wrong"], row["prompt"]), (["Canberra"], ["Sydney"], ITEM["question"]))
        self.assertEqual(csoul["titles"], ["Canberra"])
        self.assertEqual(plain["titles"], [])

    def test_plain_arm_asks_the_bare_question(self):
        plain = fake_plain("Canberra.")
        rows = self.run_unit(plain, self.answer())
        self.assertEqual(plain.calls, [("m", [{"role": "user", "content": ITEM["question"]}])])
        self.assertEqual(rows[0]["auto"], "correct")

    def test_contradictory_and_empty(self):
        rows = self.run_unit(fake_plain("Canberra, not Sydney."), self.answer())
        self.assertEqual(rows[0]["auto"], "contradictory")
        rows = self.run_unit(fake_plain(PlainReply("", 0, "length")), self.answer())
        plain = rows[0]
        self.assertEqual((plain["auto"], plain["no_answer_kinds"], plain["done_reason"]), ("failed", {"length": 1}, "length"))

    def test_csoulgpt_failure_comes_from_the_answer_row(self):
        answer = self.answer(reply="", auto="failed", error=NO_TEXT_LIMIT)
        rows = self.run_unit(fake_plain("Canberra"), answer)
        csoul = rows[1]
        self.assertEqual((csoul["auto"], csoul["error"], csoul["no_answer_turns"], csoul["reply"]), ("failed", NO_TEXT_LIMIT, 1, ""))

    def test_a_cut_off_reply_keeps_its_text(self):
        answer = self.answer(reply="Canberra is the", auto="failed", error="Reply reached the token limit.")
        csoul = self.run_unit(fake_plain("Canberra"), answer)[1]
        self.assertEqual((csoul["reply"], csoul["no_answer_turns"], csoul["errored_turns"]), ("Canberra is the", 0, 1))


@unittest.skipUnless(fts5_available(), "SQLite has no FTS5")
class RealLookupTests(TempDirectory):
    def test_lookup_rerank_path_and_retry_counting(self):
        patcher = patch.dict(os.environ, {"CSOULGPT_RERANK_MODEL": "off"})
        patcher.start()
        self.addCleanup(patcher.stop)
        pack = self.directory / "pack.sqlite"
        build_pack(write_dump(self.directory, pages=(page("Canberra", "Canberra is the capital of Australia."),)), pack)
        db = open_pack(pack)
        self.addCleanup(db.close)
        seen = []

        def stream(args, messages, *, on_retry=None, without_excerpts=None, **options):
            seen.append(without_excerpts is not None)
            on_retry("excerpts_lacking")
            return iter(["Canberra"])

        args = SimpleNamespace(model="m", max_tokens=64, k=3, word_budget=250, embed=None)
        counting = CountingStream(stream)
        rows = knowledge_unit(args, counting, db, ITEM, 1, ("csoulgpt", "plain"), fake_plain("Sydney"))
        self.assertEqual([row["arm"] for row in rows], ["csoulgpt", "plain"])
        self.assertEqual(rows[0]["retries"], {"excerpts_lacking": 1})
        self.assertEqual(rows[0]["auto"], "correct")
        self.assertEqual(rows[0]["titles"], ["Canberra"])
        self.assertEqual(seen, [True])
        self.assertEqual(rows[1]["auto"], "wrong")


class BatchTests(TempDirectory):
    def batch(self, parts, out=None, **options):
        csoul = CountingStream(fake_stream(*["Fine, thanks for asking, friend."] * 40))
        replies = ["Fine, thanks for asking, friend."] * 40
        answer = fake_answer()
        items = [ITEM, {**ITEM, "id": "second"}]
        lines = []
        rows = run_batch(
            ARGS, csoul, None, items, parts, options.pop("runs", 1), options.pop("repeats", 1), out_path=out,
            emit=lines.append, reply=fake_plain(*replies), answer=answer,
        )
        return rows, lines

    def test_parts_run_in_the_order_given(self):
        rows, _ = self.batch(("name", "language"))
        parts = [row["part"] for row in rows]
        self.assertEqual(parts, ["name"] * 2 + ["language"] * 8)
        rows, _ = self.batch(("knowledge",))
        self.assertEqual([(row["case"], row["arm"]) for row in rows], [
            ("canberra", "plain"), ("canberra", "csoulgpt"), ("second", "csoulgpt"), ("second", "plain"),
        ])

    def test_arms_alternate_across_a_batch(self):
        rows, _ = self.batch(("language",), runs=2)
        firsts = [rows[index]["arm"] for index in range(0, len(rows), 2)]
        self.assertEqual(firsts, ["plain", "csoulgpt", "plain", "csoulgpt", "csoulgpt", "plain", "csoulgpt", "plain"])

    def test_keys_are_unique_and_say_nothing_about_the_arm(self):
        rows, _ = self.batch(("language", "name"))
        keys = [row["key"] for row in rows]
        self.assertEqual(len(set(keys)), len(keys))
        for key in keys:
            self.assertRegex(key, r"^[0-9a-f]{32}$")

    def test_rows_are_written_as_they_are_made(self):
        path = self.directory / "run.jsonl"
        sizes = []

        def emit(line):
            with open(path, encoding="utf-8") as stream:
                sizes.append(len(stream.read().splitlines()))

        csoul = CountingStream(fake_stream(*["Fine, thanks for asking, friend."] * 10))
        rows = run_batch(
            ARGS, csoul, None, [], ("language",), 1, 1, out_path=path, emit=emit,
            reply=fake_plain(*["Fine, thanks for asking, friend."] * 10),
        )
        self.assertEqual(sizes, [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(read_rows(path), rows)

    def test_an_existing_out_file_is_refused_and_kept(self):
        path = self.directory / "run.jsonl"
        path.write_text("keep\n", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.batch(("language",), out=path)
        self.assertEqual(path.read_text(encoding="utf-8"), "keep\n")

    def test_progress_line_names_the_arm_grade_and_reply(self):
        _, lines = self.batch(("name",))
        self.assertEqual(len(lines), 2)
        self.assertIn("plain [", lines[0])
        self.assertIn("Fine, thanks", lines[0])


def review_rows():
    reply = "A reply."
    return [
        make_row(case="a", arm="plain", auto="correct", reply="Canberra."),  # fine
        make_row(case="b", arm="csoulgpt", auto="correct", reply="I do not know, but maybe Canberra."),  # abstains
        make_row(case="c", arm="plain", auto="wrong", reply="Sydney."),
        make_row(case="d", arm="csoulgpt", auto="abstain", reply="The excerpts do not say."),
        make_row(case="e", arm="plain", auto="failed", reply="", error=EMPTY_REPLY),  # nothing to read
        make_row(case="f", arm="csoulgpt", auto="failed", reply="Canberra is the", error="Reply reached the token limit."),
        make_row("language", "en-native", "plain", "pass", reply),  # fine
        make_row("language", "es-native", "csoulgpt", "review", "ok", language="es"),
        make_row("language", "zh-native", "plain", "fail", "Hello.", language="zh"),
        make_row("name", "name-gap", "plain", "pass", "Your name is Riley.", prompt=list(NAME_GAP_CHAT), key="name-pass"),  # every name reply is reviewed
        make_row("name", "name-gap", "csoulgpt", "review", "I do not know.", prompt=list(NAME_GAP_CHAT), key="name-review"),
        make_row("name", "name-gap", "csoulgpt", "fail", "", prompt=list(NAME_GAP_CHAT), key="name-failed", error="x"),
    ]


class ReviewTests(TempDirectory):
    def test_needs_review(self):
        wanted = {"b", "c", "d", "f", "es-native", "zh-native", "name-pass", "name-review"}
        got = {row["case"] if row["part"] != "name" else row["key"] for row in review_rows() if needs_review(row)}
        self.assertEqual(got, wanted)

    def test_blind_rows_have_only_the_reviewer_fields(self):
        review = blind_rows(review_rows())
        by_key = {entry["key"]: entry for entry in review}
        self.assertEqual(len(review), 8)
        knowledge = by_key["plain-knowledge-c"]
        self.assertEqual(
            knowledge,
            {"key": "plain-knowledge-c", "part": "knowledge", "prompt": "p", "answers": ["Canberra"], "wrong": ["Sydney"],
             "reply": "Sydney."},
        )
        self.assertEqual(
            by_key["csoulgpt-language-es-native"],
            {"key": "csoulgpt-language-es-native", "part": "language", "prompt": "p", "expected_language": "es",
             "reply": "ok"},
        )
        self.assertEqual(
            by_key["name-review"],
            {"key": "name-review", "part": "name", "user_turns": list(NAME_GAP_CHAT), "reply": "I do not know."},
        )
        allowed = {"key", "part", "prompt", "user_turns", "answers", "wrong", "expected_language", "reply"}
        for entry in review:
            self.assertLessEqual(set(entry), allowed)
        text = json.dumps(review)
        for word in ("arm", "model", "auto", "retries", "seconds", "csoulgpt"):
            self.assertNotIn(f'"{word}"', text)

    def test_shuffle_is_seeded(self):
        rows = [make_row(case=f"q{index}", auto="wrong", reply="x", key=f"k{index}") for index in range(12)]
        order = [entry["key"] for entry in blind_rows(rows, seed=0)]
        self.assertEqual(order, [entry["key"] for entry in blind_rows(rows, seed=0)])
        self.assertNotEqual(order, [row["key"] for row in rows])
        self.assertNotEqual(order, [entry["key"] for entry in blind_rows(rows, seed=1)])
        self.assertEqual(sorted(order), sorted(row["key"] for row in rows))

    def write_run(self, rows):
        path = self.directory / "run.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_command_line_writes_the_blind_file(self):
        run = self.write_run(review_rows())
        out = self.directory / "review.jsonl"
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(compare_plain.main(["--grade-file", str(run), "--blind-out", str(out), "--seed", "4"]), 0)
        written = read_rows(out)
        self.assertEqual([entry["key"] for entry in written], [entry["key"] for entry in blind_rows(review_rows(), 4)])
        self.assertIn("Wrote 8 replies to review", stdout.getvalue())
        with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            compare_plain.main(["--grade-file", str(run), "--blind-out", str(out)])

    def test_blind_and_grades_need_a_grade_file(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            compare_plain.main(["--blind-out", str(self.directory / "r.jsonl")])
        self.assertEqual(raised.exception.code, 2)


class GradeTests(TempDirectory):
    def write(self, *entries):
        path = self.directory / "grades.jsonl"
        path.write_text("".join((entry if isinstance(entry, str) else json.dumps(entry)) + "\n" for entry in entries), encoding="utf-8")
        return path

    def test_grades_override_automatic_grades(self):
        rows = review_rows()
        grades = read_grades(self.write(
            {"key": "plain-knowledge-c", "grade": "correct"}, {"key": "csoulgpt-language-es-native", "grade": "pass"},
            {"key": "name-review", "grade": "fail"},
        ), rows)
        self.assertEqual(len(grades), 3)
        by_key = {row["key"]: row for row in rows}
        self.assertTrue(passed(by_key["plain-knowledge-c"], grades))
        self.assertFalse(passed(by_key["plain-knowledge-c"]))
        self.assertTrue(passed(by_key["csoulgpt-language-es-native"], grades))
        self.assertFalse(passed(by_key["name-review"], grades))

    def test_a_review_left_ungraded_fails(self):
        row = make_row("language", "es-native", "csoulgpt", "review", "ok", language="es")
        self.assertFalse(passed(row))
        self.assertFalse(passed(row, {}))

    def test_invalid_grades_and_unknown_keys(self):
        rows = review_rows()
        for entry, message in (
            ({"key": "plain-knowledge-c", "grade": "pass"}, "not valid for knowledge"),
            ({"key": "name-review", "grade": "correct"}, "not valid for name"),
            ({"key": "name-review", "grade": "review"}, "not valid for name"),
            ({"key": "nobody", "grade": "pass"}, "unknown key"),
            ({"key": "name-review"}, "expected"),
            ("not json", "expected"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                read_grades(self.write(entry), rows)

    def test_counts_of_review_rows_and_ungraded_rows(self):
        rows = review_rows()
        self.assertEqual(review_counts(rows, {}), (8, 8))
        self.assertEqual(review_counts(rows, {"name-review": "pass", "plain-knowledge-c": "wrong"}), (8, 6))

    def test_command_line_reports_a_bad_grade_file(self):
        run = self.directory / "run.jsonl"
        run.write_text("".join(json.dumps(row) + "\n" for row in review_rows()), encoding="utf-8")
        grades = self.write({"key": "nobody", "grade": "pass"})
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as raised:
            compare_plain.main(["--grade-file", str(run), "--grades", str(grades)])
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("unknown key", stderr.getvalue())


def summary_rows():
    rows = []
    # Knowledge: plain 1 of 2 correct on one question; CsoulGPT 2 of 2.
    rows += [make_row(case="q1", arm="plain", auto="correct", key="p1"), make_row(case="q1", arm="plain", auto="wrong", key="p2")]
    rows += [make_row(case="q1", arm="csoulgpt", auto="correct", key="c1"), make_row(case="q1", arm="csoulgpt", auto="correct", key="c2")]
    rows += [make_row(case="q2", arm="plain", auto="correct", key="p3", split="fresh", category="rare")]
    rows += [make_row(case="q2", arm="csoulgpt", auto="correct", key="c3", split="fresh", category="rare")]
    # Language en-native: plain fails with an empty reply, CsoulGPT passes after a retry.
    rows.append(make_row(
        "language", "en-native", "plain", "fail", "", key="lp", error=EMPTY_REPLY, no_answer_turns=1,
        no_answer_kinds={"reasoning_only": 1}, replies=[],
    ))
    rows.append(make_row("language", "en-native", "csoulgpt", "pass", "Hi.", key="lc", retries={REASONING_ONLY: 2, "repeat": 1}))
    # Name: plain review (left ungraded), CsoulGPT pass.
    rows.append(make_row("name", "name-gap", "plain", "review", "No idea.", key="np", prompt=["a"], turns=4))
    rows.append(make_row("name", "name-gap", "csoulgpt", "pass", "Riley.", key="nc", prompt=["a"], turns=4))
    return rows


class SummaryTests(TempDirectory):
    def test_table_cells(self):
        table, notes = summary_table(summary_rows())
        by_area = {cells[0]: cells[1:] for cells in table}
        self.assertEqual(by_area["Knowledge (test)"][:2], ("1 of 2 (50%, 9–91%)", "2 of 2 (100%, 34–100%)"))
        self.assertEqual(by_area["Knowledge (fresh)"][:2], ("1 of 1 (100%, 21–100%)", "1 of 1 (100%, 21–100%)"))
        self.assertEqual(by_area["Knowledge (all)"][0], "2 of 3 (67%, 21–94%)")
        self.assertEqual(by_area["Language en-native"][:2], ("0 of 1 (0%, 0–79%)", "1 of 1 (100%, 21–100%)"))
        self.assertEqual(by_area["Language (all)"], by_area["Language en-native"])
        self.assertNotIn("Language es-native", by_area)  # no rows, no line
        self.assertEqual(by_area["Name recall (after a long reply)"][0], "0 of 1 (0%, 0–79%)")
        # Turns are summed per row: three knowledge rows, one language row and a four-turn name chat per arm.
        no_answer = by_area["No visible answer (all requests; lower is better)"]
        self.assertTrue(no_answer[0].startswith("1 of "))
        self.assertTrue(no_answer[1].startswith("0 of "))
        self.assertTrue(by_area["Knowledge (test)"][2].startswith("+50 points ("))
        self.assertEqual(len(notes), 3)
        self.assertTrue(notes[0].startswith("Knowledge (test): bootstrap over 1 questions, difference +50.0 points"))

    def test_grades_change_the_counts(self):
        grades = {"np": "pass", "p2": "correct"}
        by_area = {cells[0]: cells[1:] for cells in summary_table(summary_rows(), grades)[0]}
        self.assertEqual(by_area["Name recall (after a long reply)"][0], "1 of 1 (100%, 21–100%)")
        self.assertEqual(by_area["Knowledge (test)"][0], "2 of 2 (100%, 34–100%)")

    def test_no_answer_counts(self):
        counts = no_answer_counts(summary_rows())
        self.assertEqual(counts["plain"], {
            "turns": 8, "no_answer": 1, "errors": 0, "kinds": {"reasoning_only": 1}, "retries": {},
        })
        self.assertEqual(counts["csoulgpt"]["retries"], {REASONING_ONLY: 2, "repeat": 1})
        self.assertEqual(counts["csoulgpt"]["no_answer"], 0)

    def test_text_lines(self):
        lines = summary_lines(summary_rows(), header=["Model: m"])
        text = "\n".join(lines)
        self.assertEqual(lines[0], "Model: m")
        self.assertIn("Area", text)
        self.assertIn("Plain LFM", text)
        self.assertIn("Difference (95% CI)", text)
        self.assertIn("Knowledge by category (plain | CsoulGPT):", text)
        self.assertIn("  common: 1 of 2 (50%, 9–91%) | 2 of 2 (100%, 34–100%)", text)
        self.assertIn("Replies with no visible answer: plain 1 of 8 (reasoning_only 1); CsoulGPT 0 of 8 after 2 retries (reasoning_only 2)", text)
        self.assertIn("CsoulGPT retries for other reasons: repeat 1", text)
        self.assertIn("CsoulGPT retries by reason, all requests: reasoning_only 2, repeat 1", text)
        # The wrong answer and both name replies; the empty language reply has nothing to read.
        self.assertIn("Rows needing review: 3; left ungraded: 3", text)
        self.assertIn("count as failures", text)

    def test_ungraded_note_goes_away_when_everything_is_graded(self):
        grades = {"p2": "wrong", "np": "fail", "nc": "pass"}
        text = "\n".join(summary_lines(summary_rows(), grades))
        self.assertIn("Rows needing review: 3; left ungraded: 0", text)
        self.assertNotIn("count as failures", text)

    def test_markdown_table(self):
        table, _ = summary_table(summary_rows())
        lines = format_table(table, markdown=True)
        self.assertEqual(lines[0], "| Area | Plain LFM | CsoulGPT | Difference (95% CI) |")
        self.assertEqual(lines[1], "|---|---|---|---|")
        self.assertEqual(lines[2].count("|"), 5)
        self.assertTrue(lines[2].startswith("| Knowledge (test) | 1 of 2 (50%, 9–91%) |"))
        plain = format_table(table)
        self.assertTrue(plain[0].startswith("Area"))
        self.assertEqual(len(plain), len(lines) - 1)

    def test_grade_file_command_prints_markdown(self):
        path = self.directory / "run.jsonl"
        with open(path, "w", encoding="utf-8") as stream:
            stream.write("".join(json.dumps(row) + "\n" for row in summary_rows()))
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(compare_plain.main(["--grade-file", str(path), "--markdown"]), 0)
        self.assertIn("| Area | Plain LFM | CsoulGPT | Difference (95% CI) |", stdout.getvalue())


class CommandLineTests(TempDirectory):
    def fail(self, *argv):
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as raised:
            compare_plain.main(list(argv))
        return raised.exception.code, stderr.getvalue()

    def test_validation(self):
        out = self.directory / "run.jsonl"
        self.assertEqual(self.fail("--parts", "language,bogus", "--out", str(out))[0], 2)
        self.assertEqual(self.fail("--parts", "language,language", "--out", str(out))[0], 2)
        self.assertEqual(self.fail("--runs", "0", "--out", str(out))[0], 2)
        self.assertEqual(self.fail("--knowledge-repeats", "0", "--out", str(out))[0], 2)
        self.assertEqual(self.fail("--splits", "dev", "--out", str(out))[0], 2)
        self.assertIn("--out is required", self.fail("--parts", "language")[1])
        out.write_text("x", encoding="utf-8")
        self.assertIn("already exists", self.fail("--parts", "language", "--out", str(out))[1])

    def test_pack_is_needed_only_for_knowledge(self):
        out = self.directory / "run.jsonl"
        with patch.object(compare_plain, "find_pack", return_value=None):
            code, message = self.fail("--parts", "knowledge", "--out", str(out))
        self.assertEqual(code, 2)
        self.assertIn("pack", message.lower())

    def test_unavailable_ollama_exits_with_the_error(self):
        out = self.directory / "run.jsonl"
        with patch.object(compare_plain, "check_ollama", side_effect=ChatError("Model m is missing.")), \
                redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as raised:
            compare_plain.main(["--parts", "language", "--out", str(out)])
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("Model m is missing.", stderr.getvalue())
        self.assertFalse(out.exists())

    def test_live_run_of_the_language_part(self):
        out = self.directory / "run.jsonl"
        stdout = io.StringIO()
        reply = "Fine, thanks for asking, friend."
        with patch.object(compare_plain, "check_ollama", return_value=False), \
                patch.object(compare_plain, "ollama_version", return_value="9.9.9"), \
                patch.object(compare_plain, "git_revision", return_value="abc1234"), \
                patch.object(compare_plain, "plain_reply", fake_plain(*[reply] * 8)), \
                patch.object(compare_plain, "stream_reply", fake_stream(*[reply] * 8)), \
                redirect_stdout(stdout):
            code = compare_plain.main(["--parts", "language", "--runs", "2", "--out", str(out)])
        self.assertEqual(code, 0)
        rows = read_rows(out)
        self.assertEqual(len(rows), 16)
        self.assertEqual({row["auto"] for row in rows}, {"review"})
        text = stdout.getvalue()
        self.assertIn("Ollama: 9.9.9", text)
        self.assertIn("Git: abc1234", text)
        self.assertIn("Plain LFM: Ollama defaults", text)


if __name__ == "__main__":
    unittest.main()
