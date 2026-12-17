import threading
import unittest
from unittest.mock import MagicMock, Mock, patch

import input_battery
from input_battery import (
    REJECTED_OR_CLOSED, TOO_LONG, UNREADABLE, Turn, build_cases, check_turn, find_launch_address, history_turns, post,
    read_events, start_server,
)
from browser_chat import MAX_REQUEST_BYTES
from local_chat import CONTEXT_LENGTH, DEFAULT_MODEL, ChatError, message_cost, DEFAULT_MAX_TOKENS, chat_messages, letter_count_reply


def result(text="", done=True, truncated=False, error=None, connection=None):
    return {"text": text, "done": done, "truncated": truncated, "error": error, "connection": connection}


class EventTests(unittest.TestCase):
    def test_events_are_summarized(self):
        self.assertEqual(
            read_events([{"text": "Hi "}, {"text": "there"}, {"done": True, "truncated": True}]),
            result_without_connection("Hi there", True, True, None),
        )
        self.assertEqual(read_events([{"error": "boom"}]), result_without_connection("", False, False, "boom"))

    def test_only_answered_turns_join_the_history(self):
        self.assertEqual(history_turns("Q", result(" A \n")), [
            {"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"},
        ])
        for unanswered in (result("  "), result("A", done=False), result("A", done=False, error="boom")):
            with self.subTest(unanswered=unanswered):
                self.assertEqual(history_turns("Q", unanswered), [])


def result_without_connection(text, done, truncated, error):
    return {"text": text, "done": done, "truncated": truncated, "error": error}


class CheckTests(unittest.TestCase):
    def check(self, expected, reply, turn=Turn("Hi"), previous=None):
        self.assertEqual(check_turn(turn, reply, previous), expected)

    def test_errors_and_connections(self):
        self.check([], result("Hello!"))
        self.check(["error"], result(done=False, error=TOO_LONG))
        self.check(["connection"], result(done=False, connection="closed"))
        self.check(["connection"], result("Hel", done=False))
        self.check(["truncated"], result("Hel", truncated=True))
        self.check(["empty"], result(" \n"))

    def test_expected_rejections_need_the_apps_own_error(self):
        turn = Turn("", expect=UNREADABLE)
        self.check([], result(done=False, error=UNREADABLE), turn)
        for reply in (result("Hi"), result(done=False, error=TOO_LONG), result(done=False, connection="closed")):
            with self.subTest(reply=reply):
                self.check(["connection" if reply["connection"] else "rejection"], reply, turn)

    def test_an_oversized_request_may_be_rejected_or_dropped_but_not_refused(self):
        turn = Turn("big", expect=REJECTED_OR_CLOSED)
        self.check([], result(done=False, error=UNREADABLE), turn)
        self.check([], result(done=False, connection="closed"), turn)
        self.check(["rejection"], result(done=False, connection="refused: no server"), turn)
        self.check(["rejection"], result("Sure"), turn)

    def test_leaked_tags(self):
        self.check(["leaked_think"], result("A </think> B"))
        self.check([], result("The <think> tag marks reasoning."), Turn("Tags?", tags=True))
        self.check(["leaked_think"], result("<think> I wonder"), Turn("Tags?", tags=True))
        self.check(["leaked_think"], result("? Maybe.\n</think>\nA tag."), Turn("Tags?", tags=True))

    def test_a_reply_in_another_language_fails(self):
        spanish = "Hola, estoy muy bien, gracias. ¿Cómo estás tú?"
        self.check(["language"], result(spanish))
        self.check(["language"], result(spanish), Turn("Hola"))
        self.check([], result("I am very well, and you?"), Turn("Hola, ¿cómo estás?"))
        self.check([], result("391."), Turn("17 乘以 23 等于多少？"))

    def test_repeats_literal_requests_and_patterns(self):
        joke = "Cats never lie; they just rest on the truth."
        self.check(["repeat"], result(joke), previous=joke)
        again = Turn("Say that again.", literal=True)
        self.check([], result(joke + "\n"), again, joke)
        self.check(["literal"], result("Cats rule."), again, joke)
        math = Turn("17*23?", patterns=(r"\b391\b",))
        self.check([], result("It is 391."), math)
        self.check(["expect"], result("It is 400."), math)

    def test_letter_counts_must_be_the_shortcut_text(self):
        turn = Turn("How many letters?", letters=True)
        expected = letter_count_reply(turn.prompt, "Rain.")
        self.check([], result(expected), turn, "Rain.")
        self.check(["letters"], result("There are 4 letters."), turn, "Rain.")
        self.check(["letters"], result(expected), turn, None)


class CaseTests(unittest.TestCase):
    def test_every_letter_case_uses_a_wording_the_shortcut_accepts(self):
        for name, turns in build_cases().items():
            for turn in turns:
                if turn.letters:
                    with self.subTest(name=name):
                        self.assertIsNotNone(letter_count_reply(turn.prompt, "abc"))

    def test_table_and_link_cases_match_what_the_browser_renders(self):
        cases = build_cases()
        table, link = cases["table"][0], cases["link"][0]
        self.check_patterns(table, "Here it is:\n| Drink | Caffeine |\n|:---|---:|\n| Tea | Less |", True)
        self.check_patterns(table, "Drink | Caffeine\n--- | ---\nTea | Less", True)
        self.check_patterns(table, "Tea | Coffee\nTea has less caffeine.", False)
        self.check_patterns(link, "Visit [Python](https://www.python.org).", True)
        self.check_patterns(link, "Visit python.org for details.", False)

    def check_patterns(self, turn, text, passes):
        self.assertEqual(check_turn(turn, result(text)), [] if passes else ["expect"])

    def test_no_case_picks_a_reply_language(self):
        cases = build_cases()
        for gone in ("name-es", "name-zh", "request-en-in-zh", "request-es-direct", "es-english", "zh-english"):
            self.assertNotIn(gone, cases)
        for name, turns in cases.items():
            for turn in turns:
                with self.subTest(name=name):
                    self.assertFalse(hasattr(turn, "language") or hasattr(turn, "suggest"))
        for name in ("es-greeting", "zh-greeting", "zh-math", "letters-es", "letters-zh"):
            self.assertIn(name, cases)  # other languages are still typed; the reply is English

    def test_translation_and_rating_requests_expect_an_english_reply(self):
        cases = build_cases()
        spanish, japanese, rating = cases["translate-es"][0], cases["translate-ja"][0], cases["rate-translation"][0]
        self.check_patterns(spanish, "I only reply in English, so I can't translate that.", True)
        self.assertIn("expect", check_turn(spanish, result("Me encantan los gatos y las tardes lluviosas.")))
        self.check_patterns(japanese, "I reply in English only.", True)
        self.check_patterns(japanese, "ありがとうございます", False)
        self.check_patterns(rating, "The translation is accurate; “cerró temprano” works well.", True)
        self.check_patterns(rating, "Here is a new essay.", False)

    def test_paste_cases_sit_on_the_expected_side_of_the_context_limit(self):
        cases = build_cases()
        for name, length in [("paste-12k", 12000), ("paste-29k", 29000), ("paste-zh-16k", 16000)]:
            self.assertEqual(len(cases[name][0].prompt), length)
        for name in ("paste-12k", "paste-zh-2k", "paste-29k", "paste-zh-16k"):
            turn = cases[name][0]
            with self.subTest(name=name):
                try:
                    chat_messages([], turn.prompt, DEFAULT_MAX_TOKENS, model=DEFAULT_MODEL)
                    error = None
                except ChatError as raised:
                    error = str(raised)
                self.assertEqual(error, TOO_LONG if turn.expect == TOO_LONG else None)

    def test_the_too_long_paste_stays_inside_the_browser_and_server_limits(self):
        turn = build_cases()["paste-zh-16k"][0]
        self.assertLessEqual(len(turn.prompt), 30000)  # the browser box's maxlength
        self.assertLess(len(turn.prompt.encode("utf-8")), MAX_REQUEST_BYTES)
        self.assertGreater(message_cost({"content": turn.prompt}), CONTEXT_LENGTH)
        self.assertEqual(build_cases()["paste-29k"][0].patterns, build_cases()["paste-12k"][0].patterns)


KEY = "k3y_with-url_safe_CHARS"
LAUNCH = f"CsoulGPT is running at http://127.0.0.1:8123/#key={KEY}\n"


class LaunchTests(unittest.TestCase):
    def test_the_address_and_key_come_from_the_launch_line(self):
        lines = ["Checking Ollama.\n", LAUNCH, "Keep this window open. Press Ctrl+C to stop.\n"]
        self.assertEqual(find_launch_address(iter(lines)), f"http://127.0.0.1:8123/#key={KEY}")

    def test_an_address_without_a_key_is_not_a_launch_line(self):
        self.assertIsNone(find_launch_address(iter(["CsoulGPT is running at http://127.0.0.1:8123/\n"])))

    def test_the_end_of_the_output_returns_none_at_once(self):
        self.assertIsNone(find_launch_address(iter([]), timeout=30))

    def test_a_server_that_never_prints_the_line_does_not_hang_the_tool(self):
        never = threading.Event()

        def silent():
            never.wait(10)  # a pipe that stays open and quiet
            yield from ()

        try:
            self.assertIsNone(find_launch_address(silent(), timeout=0.2))
        finally:
            never.set()

    def started(self, lines, running=True):
        process = MagicMock()
        process.stdout = iter(lines)
        process.poll.return_value = None if running else 1
        return process

    def test_start_server_returns_the_process_and_the_address_with_its_key(self):
        process = self.started([LAUNCH])
        with patch("input_battery.subprocess.Popen", return_value=process):
            self.assertEqual(start_server("auto", None), (process, f"http://127.0.0.1:8123/#key={KEY}"))
        process.terminate.assert_not_called()

    def test_start_server_stops_a_server_that_stays_silent(self):
        process = self.started([])
        process.stdout = iter([])
        with patch("input_battery.subprocess.Popen", return_value=process):
            self.assertEqual(start_server("auto", None), (process, None))
        process.terminate.assert_called_once_with()
        with patch("input_battery.subprocess.Popen", return_value=self.started([], running=False)) as popen:
            self.assertIsNone(start_server("auto", None)[1])  # one that already exited needs no stopping
            popen.return_value.terminate.assert_not_called()

    def test_a_silent_running_server_is_given_up_on_after_the_start_timeout(self):
        never = threading.Event()

        def silent():
            never.wait(10)
            yield from ()

        process = self.started([])
        process.stdout = silent()
        try:
            with patch("input_battery.subprocess.Popen", return_value=process), patch("input_battery.START_TIMEOUT", 0.2):
                self.assertEqual(start_server("auto", None), (process, None))
        finally:
            never.set()
        process.terminate.assert_called_once_with()


class PostTests(unittest.TestCase):
    def sent_headers(self, url):
        connection = MagicMock()
        connection.getresponse.return_value.__enter__.return_value = MagicMock(status=200, __iter__=lambda self: iter([b'{"done": true}']))
        with patch("input_battery.HTTPConnection", return_value=connection):
            result = post(url, {"prompt": "Hi", "history": []})
        (method, path), keywords = connection.request.call_args.args[:2], connection.request.call_args.kwargs
        self.assertEqual((method, path), ("POST", "/api/chat"))
        return keywords["headers"], result

    def test_the_session_key_is_sent_as_a_header_and_not_in_the_address(self):
        headers, result = self.sent_headers(f"http://127.0.0.1:8123/#key={KEY}")
        self.assertEqual(headers["X-CsoulGPT-Key"], KEY)
        self.assertEqual(headers["Origin"], "http://127.0.0.1:8123")
        self.assertTrue(result["done"])

    def test_no_key_in_the_address_sends_no_key(self):
        headers, _ = self.sent_headers("http://127.0.0.1:8123/")
        self.assertNotIn("X-CsoulGPT-Key", headers)


if __name__ == "__main__":
    unittest.main()
