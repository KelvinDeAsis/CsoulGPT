import unittest

from input_battery import (
    REJECTED_OR_CLOSED, TOO_LONG, UNREADABLE, Turn, build_cases, check_turn, history_turns, read_events,
)
from browser_chat import MAX_REQUEST_BYTES
from local_chat import CONTEXT_LENGTH, DEFAULT_MODEL, ChatError, message_cost, DEFAULT_MAX_TOKENS, chat_messages, letter_count_reply, suggested_language


def result(text="", done=True, truncated=False, error=None, connection=None):
    return {"text": text, "done": done, "truncated": truncated, "error": error, "connection": connection}


class EventTests(unittest.TestCase):
    def test_events_are_summarized(self):
        self.assertEqual(
            read_events([{"text": "Hi "}, {"text": "there"}, {"done": True, "truncated": True}]),
            result_without_connection("Hi there", True, True, None),
        )
        self.assertEqual(read_events([{"error": "boom"}]), result_without_connection("", False, False, "boom"))
        self.assertEqual(read_events([{"text": "ok"}, {"done": True, "suggest": "es"}])["suggest"], "es")

    def test_suggestions_are_checked_only_when_asked(self):
        offered, silent = {**result("Hello!"), "suggest": "es"}, {**result("Hello!"), "suggest": None}
        for turn, reply, expected in [
            (Turn("Hi"), offered, []), (Turn("Hi"), silent, []),
            (Turn("Hi", suggest="es"), offered, []), (Turn("Hi", suggest="es"), silent, ["suggest"]),
            (Turn("Hi", suggest="en"), offered, ["suggest"]),
            (Turn("Hi", suggest=None), silent, []), (Turn("Hi", suggest=None), offered, ["suggest"]),
        ]:
            with self.subTest(turn=turn, reply=reply):
                self.assertEqual(check_turn(turn, reply), expected)

    def test_only_answered_turns_join_the_history(self):
        self.assertEqual(history_turns("Q", result(" A \n")), [
            {"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"},
        ])
        for unanswered in (result("  "), result("A", done=False), result("A", done=False, error="boom")):
            with self.subTest(unanswered=unanswered):
                self.assertEqual(history_turns("Q", unanswered), [])


def result_without_connection(text, done, truncated, error):
    return {"text": text, "done": done, "truncated": truncated, "error": error, "suggest": None}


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

    def test_language(self):
        spanish = "Hola, estoy muy bien, gracias. ¿Cómo estás tú?"
        self.check(["language"], result(spanish))
        self.check([], result(spanish), Turn("Hola", "es"))
        self.check([], result("391."), Turn("17*23?", "zh"))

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
                        self.assertIsNotNone(letter_count_reply(turn.prompt, "abc", turn.language))

    def test_suggestion_cases_expect_what_the_app_offers(self):
        cases = build_cases()
        for name in ("injection", "request-en-in-zh", "request-es-direct"):
            turn = cases[name][0]
            with self.subTest(name=name):
                self.assertEqual(suggested_language(turn.prompt, turn.language), turn.suggest)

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

    def test_name_cases_ask_for_the_name_in_the_chosen_language(self):
        cases = build_cases()
        names = list(cases)
        self.assertEqual(len(names), 46)
        start = names.index("name-count")
        self.assertEqual(names[start + 1:start + 3], ["name-es", "name-zh"])
        for language in ("es", "zh"):
            introduction, question = cases[f"name-{language}"]
            with self.subTest(language=language):
                self.assertEqual((introduction.prompt, introduction.language, introduction.patterns),
                                 ("My name is Riley.", language, ()))
                self.assertEqual((question.prompt, question.language), ("What is my name?", language))
                for reply, passes in [
                    ("Riley.", True), ("riley", True), ("莱利", True), ("賴利", True), ("CsoulGPT", False),
                    ("Tu nombre es Riley.", True), ("你的名字是Riley。", True),
                    ("Me llamo Riley.", False), ("明白，我叫 Riley。", False), ("你好，Riley！\n我的名字是Riley。", False),
                    ("Mi nombre es: Riley.", False), ("Tu nombre no es Riley.", False),
                    ("Tu nombre es CsoulGPT, no Riley.", False), ("你不是莱利。", False),
                ]:
                    failures = check_turn(question._replace(check_language=False), result(reply))
                    self.assertEqual(failures, [] if passes else ["expect"], reply)

    def test_paste_cases_sit_on_the_expected_side_of_the_context_limit(self):
        cases = build_cases()
        for name, length in [("paste-12k", 12000), ("paste-29k", 29000), ("paste-zh-16k", 16000)]:
            self.assertEqual(len(cases[name][0].prompt), length)
        for name in ("paste-12k", "paste-zh-2k", "paste-29k", "paste-zh-16k"):
            turn = cases[name][0]
            with self.subTest(name=name):
                try:
                    chat_messages([], turn.prompt, DEFAULT_MAX_TOKENS, model=DEFAULT_MODEL, language=turn.language)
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


if __name__ == "__main__":
    unittest.main()
