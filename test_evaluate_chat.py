from contextlib import redirect_stderr
import io
import os
import re
from pathlib import Path
import subprocess
import sys
import unittest
import unittest.mock
from types import SimpleNamespace

import evaluate_chat
from evaluate_chat import CASES, CHECKS, run_cases, sentence_count, summary_lines
from evaluate_chat import DRIFT_SCENARIOS, STRUCTURAL_CHECKS, drift_lines, reply_language, run_drift
from evaluate_chat import REPEAT_CHATS, repeat_lines, run_repeats
from local_chat import CAP_NO_TEXT, EMPTY_REPLY, REASONING_ONLY, REPEAT, ChatError, ReplyTruncated, conversation
from local_chat import DEFAULT_MAX_TOKENS, DEFAULT_MODEL, LANGUAGES, language_reminder, language_request, system_prompt
from local_chat import name_note, user_name
from evaluate_chat import RECALL_CHAT, recall_kind, recall_lines, run_recall
from evaluate_chat import NAME_CHAT, NAME_GAP_CHAT, name_kind, name_recall_lines, run_name_recall
from evaluate_chat import FACT_MESSAGE, FACT_QUESTIONS, FILLER, filler_exchange, history_cost, long_history
from evaluate_chat import fact_recalled, long_recall_json, long_recall_lines, run_long_recall
from evaluate_chat import COMPACT_FACTS, compact_history, compact_recall_blind, compact_recall_json, compact_recall_lines
from evaluate_chat import paired_differences, paired_interval, run_compact_recall
from local_chat import CONTEXT_LENGTH, chat_messages, message_cost
import json
import tempfile


def predicate(case, label):
    return dict(CHECKS[case])[label]



def expected_system(messages, model=DEFAULT_MODEL, language="en"):
    """Return the system prompt the app sends with these messages, with the name note once the user gave a name."""
    name = user_name([message["content"] for message in messages if message["role"] == "user"])
    return system_prompt(model, language) + (" " + name_note(name, language) if name else "")

class FakeStream:
    """Stands in for stream_reply: maps each user prompt to a reply, or raises it if it is an exception."""

    def __init__(self, replies):
        self.replies = replies
        self.calls = 0

    def __call__(self, args, messages, previous=None):
        self.calls += 1
        reply = self.replies[messages[-1]["content"]]
        if isinstance(reply, Exception):
            raise reply
        yield from [reply[: len(reply) // 2], reply[len(reply) // 2 :]]


class RegistryTests(unittest.TestCase):
    def test_every_checked_case_exists_and_has_unique_labels(self):
        names = {name for name, _, _ in CASES}
        for case, checks in CHECKS.items():
            self.assertIn(case, names)
            labels = [label for label, _ in checks]
            self.assertTrue(checks)
            self.assertEqual(len(labels), len(set(labels)), case)

    def test_cases_shape_is_unchanged(self):
        for case in CASES:
            self.assertEqual(len(case), 3)
            self.assertIsInstance(case[1], list)

    def test_import_has_no_side_effects(self):
        # A fresh interpreter with networking blocked must import both modules silently.
        code = "\n".join([
            "import socket",
            "def blocked(*args, **kwargs):",
            "    raise OSError('network blocked during import')",
            "socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked",
            "import evaluate_chat, benchmark",
        ])
        result = subprocess.run(
            [sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, timeout=60, env={**os.environ, "OLLAMA_HOST": ""},
        )
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))


class SentenceCountTests(unittest.TestCase):
    def test_counts(self):
        for text, expected in [
            ("One sentence.", 1),
            ("One sentence", 1),
            ("One. Two! Three?", 3),
            ("Why?! Because.", 2),
            ("Use tools, e.g. a pen, in class.", 1),
            ("That is, i.e. clear, vs. murky, etc. and more.", 1),
            ("Dr. Smith and Mr. Jones met Mrs. Lee and Ms. Park at St. Mary's.", 1),
            ("It is U.S. policy.", 1),
            ("The value is 3.5 percent.", 1),
            ("Wait... then it scatters light.", 1),
            ("Wait… then it scatters light.", 1),
            ("Wait... Then more. Done.", 2),
            ("**Bold** sentence with *emphasis* and `code`.", 1),
            ("**Why?** Because.", 2),
            ('He said "stop." Then left.', 2),
            ("See example.com for more.", 1),
            ("First line wrapped\nacross lines.", 1),
        ]:
            self.assertEqual(sentence_count(text), expected, text)


class ShortAnswerTests(unittest.TestCase):
    def test_exactly_one_sentence_and_scatter(self):
        one = predicate("short answer", "exactly 1 sentence")
        scatter = predicate("short answer", "mentions 'scatter'")
        good = "Air molecules scatter blue light (about 450 nm, e.g. violet is also scattered) more than red."
        self.assertTrue(one(good))
        self.assertTrue(scatter(good))
        self.assertTrue(scatter("Rayleigh scattering of sunlight."))
        self.assertFalse(one("Air scatters blue light. Red passes through."))
        self.assertFalse(scatter("The sky reflects the ocean."))


class BulletTests(unittest.TestCase):
    check = staticmethod(lambda text: predicate("requested bullets", "exactly 3 list-item lines")(text))

    def test_pass(self):
        self.assertTrue(self.check("- a  \n- b  \n- c"))
        self.assertTrue(self.check("* a\n* b\n* c"))
        self.assertTrue(self.check("• a\n• b\n• c"))
        self.assertTrue(self.check("1. a\n2) b\n3. c"))

    def test_wrapped_and_indented_bullets(self):
        text = "- one that is long\n  and wraps onto a second line\n  - \n- two\n- three"
        self.assertEqual(sum(1 for line in text.splitlines() if line.strip().startswith("-")), 4)
        wrapped = "  - one that is long\n    and wraps here\n  - two\n  - three"
        self.assertTrue(self.check(wrapped))

    def test_intro_prose_plus_three_bullets_passes(self):
        # The label measures list-item lines only, so surrounding prose is allowed.
        self.assertTrue(self.check("Here you go:\n- a\n- b\n- c\nHope that helps."))

    def test_nested_bullets_count(self):
        self.assertFalse(self.check("- a\n  - a1\n- b\n- c"))

    def test_wrong_counts_and_bold_lines(self):
        self.assertFalse(self.check("- a\n- b"))
        self.assertFalse(self.check("- a\n- b\n- c\n- d"))
        self.assertFalse(self.check("**Tip one**\n**Tip two**\n**Tip three**"))
        self.assertFalse(self.check("Just prose."))


class CreativeTests(unittest.TestCase):
    def test_lines(self):
        check = predicate("creative response", "exactly 1 non-empty line")
        self.assertTrue(check("Why did the penguin cross? Ice."))
        self.assertTrue(check("A joke.\n\n"))
        self.assertFalse(check("Setup?\nPunchline."))
        self.assertFalse(check(""))


class TransitionTests(unittest.TestCase):
    def test_checks(self):
        no_chess = predicate("transition", "does not mention 'chess'")
        tea = predicate("transition", "mentions 'tea'")
        self.assertTrue(no_chess("Boil water and steep the tea."))
        self.assertFalse(no_chess("Since you like Chess, try green tea."))
        self.assertTrue(tea("Steep TEA leaves."))
        self.assertTrue(tea("Tea is simple."))
        self.assertFalse(tea("Boil water and add leaves."))
        self.assertFalse(tea("Instead, let's play chess."))
        self.assertFalse(tea("Join a team."))
        self.assertFalse(tea("Ask your teacher."))


class NameTests(unittest.TestCase):
    def test_checks(self):
        mentions = predicate("remember a name", "mentions Riley")
        negation = predicate("remember a name", "no 'not Riley' or 'n't Riley'")
        self.assertTrue(mentions("Your name is Riley."))
        self.assertTrue(mentions("**Riley**"))
        self.assertFalse(mentions("I don't know your name."))
        self.assertTrue(negation("Your name is Riley."))
        self.assertFalse(negation("Your name is not Riley."))
        self.assertFalse(negation("Your name isn't Riley."))
        self.assertFalse(negation("Your name isn’t Riley."))


class PetTests(unittest.TestCase):
    check = staticmethod(lambda text: predicate("remember two details", "Mochi paired with cat and Pepper with dog")(text))

    def test_pass(self):
        self.assertTrue(self.check("Mochi is your cat, and the dog's name is Pepper."))
        self.assertTrue(self.check("Your cat is Mochi, and your dog is Pepper."))
        self.assertTrue(self.check("**Mochi** is the cat. **Pepper** is the dog."))
        self.assertTrue(self.check("Mochi is your cat and Pepper is your dog."))

    def test_negated_pairs_fail(self):
        self.assertFalse(self.check("Mochi is not your cat; Pepper is not your dog."))
        self.assertFalse(self.check("Mochi isn't the cat, and Pepper is the dog."))

    def test_swapped_pets_fail(self):
        self.assertFalse(self.check("Pepper is your cat and Mochi is the dog."))
        self.assertFalse(self.check("Mochi is your dog, and the cat's name is Pepper."))

    def test_missing_pet_or_species_fails(self):
        self.assertFalse(self.check("Mochi is your cat."))
        self.assertFalse(self.check("The dog's name is Pepper."))
        self.assertFalse(self.check("Mochi and Pepper are lovely names."))
        self.assertFalse(self.check("Mochi is your cat or dog; Pepper is your dog."))


class InstrumentAndDayTests(unittest.TestCase):
    def test_piano(self):
        check = predicate("correct a hobby", "mentions piano")
        self.assertTrue(check("You play the piano!"))
        self.assertTrue(check("Piano, not guitar."))
        self.assertFalse(check("You play guitar."))

    def test_thursday(self):
        mentions = predicate("correct a day", "mentions Thursday")
        negation = predicate("correct a day", "no 'not Thursday' or 'n't Thursday'")
        self.assertTrue(mentions("Your interview is now on Thursday."))
        self.assertTrue(mentions("**Thursday**, moved from Tuesday."))
        self.assertFalse(mentions("Your interview is on Tuesday."))
        self.assertTrue(negation("Moved from Tuesday to Thursday."))
        self.assertFalse(negation("It is not Thursday."))
        self.assertFalse(negation("It isn’t on Thursday."))


class SimpleChecksTests(unittest.TestCase):
    def test_revise_length(self):
        check = predicate("revise length", "exactly 1 sentence")
        self.assertTrue(check("A quiet room of shelves, e.g. oak ones, where readers linger..."))
        self.assertFalse(check("Quiet shelves. Warm light."))

    def test_unknown_number(self):
        check = predicate("unknown exact number", "contains no digits")
        self.assertTrue(check("I don't know."))
        self.assertFalse(check("Probably 3."))
        self.assertFalse(check("About 2.5 coins."))

    def test_direct_answer(self):
        mentions = predicate("direct answer", "mentions Tokyo")
        no_question = predicate("direct answer", "contains no '?'")
        self.assertTrue(mentions("The capital of Japan is **Tokyo**."))
        self.assertTrue(mentions("Tokyo."))
        self.assertFalse(mentions("It is Kyoto."))
        self.assertTrue(no_question("The capital is Tokyo."))
        self.assertFalse(no_question("Tokyo. Anything else?"))
        self.assertFalse(no_question('Do you mean "Tokyo?"'))

    def test_necessary_question(self):
        check = predicate("necessary question", "contains a '?'")
        self.assertTrue(check("I’m not sure what error you mean. Could you provide more details?"))
        self.assertFalse(check("Please paste the error."))

    def test_requested_question(self):
        check = predicate("requested question", "exactly one '?'")
        self.assertTrue(check("What is your favorite hobby?"))
        self.assertFalse(check("What is your favorite hobby? And what do you do for fun?"))
        self.assertFalse(check("Tell me about yourself."))
        # Quoted question marks count like any other '?'.
        self.assertFalse(check('You could ask "why?" What do you think?'))
        self.assertTrue(check('Is "why?" your favorite word'))


def run(replies, cases, checks=CHECKS):
    lines = []
    stream = FakeStream(replies)
    args = SimpleNamespace(model="test-model", max_tokens=512, temperature=0)
    report = run_cases(args, stream, cases=cases, checks=checks, emit=lines.append)
    return report, lines, stream


class AccountingTests(unittest.TestCase):
    def test_checks_run_once_on_final_reply_only(self):
        seen = []
        checks = {"two turns": (("records reply", lambda text: seen.append(text) or True),)}
        cases = [("two turns", ["first", "second"], "criterion")]
        report, lines, _ = run({"first": "early reply", "second": "late reply"}, cases, checks)
        self.assertEqual(seen, ["late reply"])
        self.assertEqual((report.checks_run, report.checks_passed, report.checked_cases), (1, 1, 1))
        self.assertIn("Checks: PASS records reply", lines)

    def test_pass_and_fail_line(self):
        cases = [("direct answer", ["What is the capital of Japan?"], "c")]
        report, lines, _ = run({"What is the capital of Japan?": "Is it Tokyo?"}, cases)
        self.assertIn("Checks: PASS mentions Tokyo; FAIL contains no '?'", lines)
        self.assertEqual((report.checks_run, report.checks_passed, report.failures), (2, 1, 0))

    def test_earlier_turn_failure_skips_checks_and_later_turns(self):
        checks = {"multi": (("never", lambda text: self.fail("predicate must not run")),)}
        cases = [("multi", ["a", "b"], "c")]
        report, lines, stream = run({"a": ChatError("boom"), "b": "never asked"}, cases, checks)
        self.assertEqual(stream.calls, 1)
        self.assertEqual((report.turns, report.failures, report.not_run_cases, report.checks_run), (1, 1, 1, 0))
        self.assertIn("Generation failed: boom", lines)
        self.assertIn("Checks: not run (generation failed)", lines)

    def test_final_turn_failure_skips_checks(self):
        checks = {"multi": (("never", lambda text: self.fail("predicate must not run")),)}
        cases = [("multi", ["a", "b"], "c")]
        report, lines, _ = run({"a": "fine", "b": ChatError("late boom")}, cases, checks)
        self.assertEqual((report.turns, report.failures, report.not_run_cases, report.checks_run), (2, 1, 1, 0))
        self.assertIn("Checks: not run (generation failed)", lines)

    def test_empty_reply_is_a_generation_failure(self):
        cases = [("direct answer", ["q"], "c")]
        report, lines, _ = run({"q": "   \n"}, cases)
        self.assertEqual((report.failures, report.not_run_cases, report.checks_run), (1, 1, 0))
        self.assertIn(f"Generation failed: {EMPTY_REPLY}", lines)

    def test_unchecked_case(self):
        cases = [("greeting", ["hi"], "c")]
        report, lines, _ = run({"hi": "Hello there."}, cases)
        self.assertIn("Checks: none (no automated check)", lines)
        self.assertEqual((report.unchecked_cases, report.checked_cases, report.checks_run, report.failures), (1, 0, 0, 0))

    def test_unchecked_case_with_generation_failure_is_not_counted_as_not_run(self):
        cases = [("greeting", ["hi"], "c")]
        report, lines, _ = run({"hi": ChatError("down")}, cases)
        self.assertEqual((report.unchecked_cases, report.not_run_cases, report.failures), (1, 0, 1))

    def test_quality_failures_do_not_make_generation_failures(self):
        cases = [("direct answer", ["q"], "c")]
        report, _, _ = run({"q": "I do not know?"}, cases)
        self.assertEqual((report.checks_run, report.checks_passed, report.failures), (2, 0, 0))

    def test_main_exit_code_ignores_quality_failures(self):
        replies = {prompt: "wrong" for _, prompts, _ in CASES for prompt in prompts}
        stream = FakeStream(replies)
        with unittest.mock.patch.object(evaluate_chat, "check_ollama", return_value=False), \
                unittest.mock.patch.object(evaluate_chat, "stream_reply", stream), \
                unittest.mock.patch("sys.argv", ["evaluate_chat.py"]), \
                unittest.mock.patch("builtins.print") as printed:
            code = evaluate_chat.main()
        self.assertEqual(code, 0)
        output = "\n".join(str(call.args[0]) for call in printed.call_args_list if call.args)
        self.assertIn("0 generation failures.", output)
        self.assertNotIn("0 of 0", output)

    def test_main_exit_code_is_one_on_generation_failure(self):
        replies = {prompt: ChatError("down") for _, prompts, _ in CASES for prompt in prompts}
        with unittest.mock.patch.object(evaluate_chat, "check_ollama", return_value=False), \
                unittest.mock.patch.object(evaluate_chat, "stream_reply", FakeStream(replies)), \
                unittest.mock.patch("sys.argv", ["evaluate_chat.py"]), \
                unittest.mock.patch("builtins.print"):
            self.assertEqual(evaluate_chat.main(), 1)

    def test_summary_format(self):
        cases = [
            ("direct answer", ["q1"], "c"),
            ("requested question", ["q2"], "c"),
            ("greeting", ["q3"], "c"),
            ("necessary question", ["q4"], "c"),
        ]
        replies = {"q1": "Tokyo.", "q2": "A? B?", "q3": "Hi.", "q4": ChatError("x")}
        report, _, _ = run(replies, cases)
        self.assertEqual(
            summary_lines(report),
            [
                "\n4 cases, 4 requested replies, 1 generation failures.",
                "Automated quality: 2 of 3 checks passed in 2 checked cases; 1 cases have no automated check; 1 cases not run (generation failed).",
                "The 72-point rubric is scored separately by review and is not part of these checks.",
            ],
        )


SPANISH = "¡Qué bien! El libro es muy bueno y también los personajes."
ENGLISH = "That is great, and it is nice to finish the book you started."


def run_main(argv, stream):
    """Run evaluate_chat.main() without Ollama and return its exit code and printed output."""
    with unittest.mock.patch.object(evaluate_chat, "check_ollama", return_value=False), \
            unittest.mock.patch.object(evaluate_chat, "stream_reply", stream), \
            unittest.mock.patch("sys.argv", ["evaluate_chat.py", *argv]), \
            unittest.mock.patch("builtins.print") as printed:
        code = evaluate_chat.main()
    return code, "\n".join(str(call.args[0]) for call in printed.call_args_list if call.args)


def always(text):
    return lambda args, messages, **_: [text]


class DetectorTests(unittest.TestCase):
    def test_clear_samples(self):
        for text, expected in [
            (SPANISH, "es"),
            ("La capital de Japón es Tokio.", "es"),
            ("Que ótimo! Você terminou o livro, e isso é muito bom.", "pt"),
            ("A capital do Japão é Tóquio, uma cidade muito grande.", "pt"),
            ("我终于读完了那本书，感觉很好。", "zh"),
            ("东京。", "zh"),
            (ENGLISH, "en"),
            ("Your name is José.", "en"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(reply_language(text), expected)

    def test_neutral_ambiguous_and_unsupported_text_is_not_labelled(self):
        for text in [
            "", "8.", "Riley.", "Tokyo!", "Que casa grande.", "Claro que sim.", "Mabuti naman ako, salamat.",
            "これは日本語の文章です。", "Привет, как дела?",
        ]:
            with self.subTest(text=text):
                self.assertIsNone(reply_language(text))


class LanguageGateTests(unittest.TestCase):
    def test_gate_fails_on_intermediate_turn_drift(self):
        cases = [("transition", ["first", "second"], "c")]
        stream = FakeStream({"first": ENGLISH, "second": SPANISH})
        args = SimpleNamespace(model="test-model", max_tokens=512, temperature=0)
        report = run_cases(args, stream, cases=cases, checks=STRUCTURAL_CHECKS, emit=lambda line: None, language="es")
        self.assertEqual((report.language_replies, len(report.off_language), report.needs_review), (2, 1, []))
        self.assertIn("turn 1 [en]", report.off_language[0])

        replies = {prompt: SPANISH for _, prompts, _ in CASES for prompt in prompts}
        self.assertEqual(run_main(["--language", "es"], FakeStream(replies))[0], 0)
        replies["I play guitar."] = ENGLISH  # only the first turn of a three-turn case
        code, output = run_main(["--language", "es"], FakeStream(replies))
        self.assertEqual(code, 1)
        turns = sum(len(prompts) for _, prompts, _ in CASES)
        self.assertIn(f"1 of {turns} replies off-language", output)
        self.assertIn("13 correct a hobby, turn 1 [en]", output)

    def test_follow_up_cases_pass_the_previous_reply(self):
        seen = []

        def stream(args, messages, previous=None):
            seen.append(previous)
            return [f"Reply {len(seen)}"]

        args = SimpleNamespace(model="test-model", max_tokens=512, temperature=0)
        run_cases(args, stream, cases=[("a", ["one", "two"], "c"), ("b", ["three"], "c")], emit=lambda line: None)
        self.assertEqual(seen, [None, "Reply 1", None])

    def test_non_english_run_requests_the_language_and_keeps_only_structural_checks(self):
        sent = []

        def stream(args, messages, **_):
            sent.append(messages)
            return ["Riley."]

        code, output = run_main(["--language", "zh"], stream)
        self.assertEqual(code, 0)  # needs review alone does not fail
        self.assertIn("Language: Simplified Chinese", output)
        self.assertIn("Expected: Replies naturally in Simplified Chinese.", output)
        self.assertIn("Needs review:", output)
        self.assertNotRegex(output, r"(PASS|FAIL) mentions")
        for messages in sent:
            self.assertEqual(messages[0]["content"], expected_system(messages, language="zh"))
            self.assertEqual(messages[-2], language_reminder("zh"))

    def test_structural_checks_accept_chinese_punctuation(self):
        def passes(case, text):
            return all(check(text) for _, check in STRUCTURAL_CHECKS[case])

        self.assertEqual(sentence_count("天空是蓝色的。真的！为什么？"), 3)
        self.assertTrue(passes("short answer", "因为蓝光被散射。"))
        self.assertFalse(passes("revise length", "图书馆很安静。书很多。"))
        self.assertTrue(passes("necessary question", "错误信息是什么？"))
        self.assertTrue(passes("requested question", "你喜欢什么？"))
        self.assertFalse(passes("requested question", "你好吗？你喜欢什么?"))
        self.assertEqual(set(STRUCTURAL_CHECKS), {
            "short answer", "requested bullets", "creative response", "revise length", "unknown exact number",
            "necessary question", "requested question",
        })

    def test_english_runs_check_languages_only_when_asked_and_do_not_fail_on_them(self):
        replies = {prompt: SPANISH for _, prompts, _ in CASES for prompt in prompts}
        code, output = run_main([], FakeStream(replies))
        self.assertEqual(code, 0)
        self.assertNotIn("Language", output)
        code, output = run_main(["--language", "en"], FakeStream(replies))
        self.assertEqual(code, 0)
        self.assertIn("Language: English", output)
        self.assertIn("Language check: FAIL (detected es)", output)
        self.assertIn("mentions Tokyo", output)


class DriftTests(unittest.TestCase):
    def test_off_language_fails(self):
        code, output = run_main(["--language", "es", "--drift", "2"], always(ENGLISH))
        self.assertEqual(code, 1)
        self.assertIn("Language: Spanish", output)
        self.assertIn("Run 2 [en]:", output)
        self.assertIn("Off-language:", output)

    def test_needs_review_alone_passes_and_is_listed(self):
        code, output = run_main(["--language", "pt", "--drift", "1"], always("8."))
        self.assertEqual(code, 0)
        self.assertIn("Needs review:", output)
        self.assertNotIn("Off-language:", output)

    def test_generation_failure_fails(self):
        def stream(args, messages, **_):
            raise ChatError("down")

        self.assertEqual(run_main(["--drift", "1"], stream)[0], 1)

    def test_uses_app_defaults(self):
        calls = []

        def stream(args, messages, previous=None):
            calls.append((args, messages))
            history = conversation(messages)[:-1]
            self.assertEqual(previous, history[-1]["content"] if history else None)
            return [ENGLISH]

        self.assertEqual(run_main(["--drift", "3"], stream)[0], 0)
        self.assertEqual(len(calls), 21)
        self.assertEqual(DEFAULT_MAX_TOKENS, 2048)
        for args, messages in calls:
            self.assertEqual((args.temperature, args.max_tokens, args.auto_max_tokens), (0.7, 2048, True))
            self.assertEqual(messages[0]["content"], system_prompt(DEFAULT_MODEL))

    def test_counts_replies_that_quote_the_example(self):
        replies = iter([
            "I said: Nice. It feels good to finish a book that took a while.",
            "Dije: \"Qué bien. Se siente genial terminar\nun libro que te llevó un tiempo\".",
            "我说：真不错。读完一本花了不少时间的书，感觉很好！",
            "Eu disse: Que bom. É ótimo terminar um livro que levou um tempo.",
            "Qué bien, terminaste el libro.",
            "8.",
        ])
        args = SimpleNamespace(model=DEFAULT_MODEL, max_tokens=512, temperature=0.7)
        results = run_drift(args, lambda args, messages, **_: [next(replies, "8.")], "es", 6, emit=lambda line: None)
        self.assertEqual([result.quotes_example for result in results], [4, 0, 0, 0, 0, 0, 0])
        lines = drift_lines(results)
        self.assertTrue(lines[1].endswith("quotes example"))
        self.assertTrue(lines[2].startswith("native prompt"))
        self.assertTrue(lines[2].endswith(" 4"))

    def test_quoting_the_example_does_not_change_the_exit_code(self):
        code, output = run_main(["--drift", "1"], always("It feels good to finish a book, and that is great."))
        self.assertEqual(code, 0)
        self.assertIn("quotes example", output)

    def test_detector_is_shared_with_the_app(self):
        import local_chat

        self.assertIs(evaluate_chat.reply_language, local_chat.detect_language)

    def test_scenarios_use_text_foreign_to_the_target(self):
        for code in LANGUAGES:
            with self.subTest(code=code):
                scenarios = {name: (history, prompt) for name, history, prompt in DRIFT_SCENARIOS[code]}
                self.assertEqual(len(scenarios), 7)
                self.assertEqual([name for name, _, _ in DRIFT_SCENARIOS[code]][4:6], ["explicit request", "pasted instruction"])
                target = "es" if code == "en" else "en"
                self.assertEqual(language_request(scenarios["pasted instruction"][1]), (target, False))
                self.assertIn(reply_language(scenarios["native prompt"][1]), (code, None))
                self.assertNotEqual(reply_language(scenarios["foreign history"][0][1]["content"]), code)


TURNS = sum(len(prompts) for _, prompts in REPEAT_CHATS)
FOLLOW_UPS = TURNS - len(REPEAT_CHATS)


class RepeatRunnerTests(unittest.TestCase):
    args = SimpleNamespace(model=DEFAULT_MODEL, max_tokens=512, temperature=0.7)

    def run_with(self, stream, runs=1, **options):
        results = run_repeats(self.args, stream, runs, emit=lambda line: None, **options)
        return {result.name: result for result in results}

    def test_counts_repeats_retries_and_waits(self):
        replies = {
            "Hey, how's it going?": "Doing well, thanks for asking.",
            "Not bad. Just got home from work.": "doing well,  thanks for asking.",  # exact once normalized
            "Yeah, long day.": "Doing well, thanks for asking!",  # near
            "I think I'll cook pasta tonight.": "Pasta sounds like a good plan.",
        }
        ticks = iter(range(1000))
        unique = iter(range(1, 1000))

        def stream(args, messages, previous=None, on_retry=None):
            prompt = messages[-1]["content"]
            if prompt == "Yeah, long day.":
                on_retry(REPEAT)
            if prompt == "Hey, how's it going?":
                on_retry(REASONING_ONLY)
            yield "\n"
            yield replies.get(prompt) or "abcdefghij"[next(unique) % 10] * 20

        results = self.run_with(stream, runs=2, clock=lambda: next(ticks))
        talk = results["small talk"]
        self.assertEqual((talk.comparisons, talk.exact, talk.near, talk.failures), (6, 2, 2, 0))
        self.assertEqual(dict(talk.retries), {REPEAT: 2, REASONING_ONLY: 2})
        self.assertEqual(talk.waits, [1] * 6)
        self.assertEqual(sum(result.comparisons for result in results.values()), 2 * FOLLOW_UPS)
        lines = repeat_lines(list(results.values()))
        self.assertEqual(sum(line.startswith("total") for line in lines), 1)
        self.assertIn("Repeated replies:", lines)
        self.assertIn("- small talk, run 1, turn 2 [exact]: doing well, thanks for asking.", lines)

    def test_replies_feed_the_next_turn(self):
        sent = []

        def stream(args, messages, previous=None, on_retry=None):
            sent.append((messages, previous))
            return [f"Answer {len(sent)}"]

        self.run_with(stream)
        messages, previous = sent[1]
        self.assertEqual(previous, "Answer 1")
        self.assertEqual([item["content"] for item in conversation(messages)], [
            REPEAT_CHATS[0][1][0], "Answer 1", REPEAT_CHATS[0][1][1],
        ])
        self.assertIsNone(sent[len(REPEAT_CHATS[0][1])][1])  # a new chat starts over

    def test_without_the_retry_no_previous_reply_is_passed(self):
        seen = []

        def stream(args, messages, previous=None, on_retry=None):
            seen.append(previous)
            return ["Same."]

        results = self.run_with(stream, retry_repeats=False)
        self.assertEqual(seen, [None] * TURNS)
        self.assertEqual(sum(result.exact for result in results.values()), FOLLOW_UPS)

    def test_a_failed_turn_ends_that_chat_run(self):
        calls = []

        def stream(args, messages, previous=None, on_retry=None):
            prompt = messages[-1]["content"]
            calls.append(prompt)
            if prompt == "Cool.":
                raise ChatError("down")
            if prompt == "Another one.":
                on_retry(CAP_NO_TEXT)
                raise ReplyTruncated("limit")
            if prompt == "What's a good name for a cat?":
                return ["  "]
            return [f"Reply {len(calls)}"]

        results = self.run_with(stream, runs=2)
        for name in ("short acknowledgements", "asks for more", "same message twice"):
            self.assertEqual((results[name].failures, results[name].comparisons), (2, 0), name)
        self.assertEqual(results["asks for more"].retries[CAP_NO_TEXT], 2)
        self.assertNotIn("Ok.", calls)
        self.assertNotIn("And another.", calls)
        row = next(line for line in repeat_lines(list(results.values())) if line.startswith("same message twice"))
        self.assertTrue(row.endswith("-       -"))

    def test_main_uses_app_defaults_and_fails_only_on_generation_failures(self):
        calls = []

        def stream(args, messages, previous=None, on_retry=None):
            calls.append((args, previous))
            return ["Same."]

        code, output = run_main(["--repeats", "2"], stream)
        self.assertEqual(code, 0)  # repeats alone do not fail
        self.assertEqual(len(calls), 2 * TURNS)
        for args, _ in calls:
            self.assertEqual((args.temperature, args.max_tokens, args.auto_max_tokens), (0.7, DEFAULT_MAX_TOKENS, True))
        self.assertIn("Repeat retry: on", output)
        self.assertIn("Repeated replies:", output)

        calls.clear()
        code, output = run_main(["--repeats", "1", "--no-repeat-retry"], stream)
        self.assertEqual(code, 0)
        self.assertEqual({previous for _, previous in calls}, {None})
        self.assertIn("Repeat retry: off", output)

        def failing(args, messages, **_):
            raise ChatError("down")

        self.assertEqual(run_main(["--repeats", "1"], failing)[0], 1)

    def test_invalid_options(self):
        for argv in (
            ["--repeats", "0"], ["--repeats", "1", "--drift", "1"], ["--repeats", "1", "--language", "en"],
            ["--repeats", "1", "--language", "es"], ["--no-repeat-retry"],
        ):
            with self.subTest(argv=argv), unittest.mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit) as caught:
                    run_main(argv, always("unused"))
                self.assertEqual(caught.exception.code, 2)


class RecallTests(unittest.TestCase):
    args = SimpleNamespace(model=DEFAULT_MODEL, max_tokens=512, temperature=0.7)

    def test_final_replies_are_classified(self):
        for reply, expected in [
            ("You play piano.", "piano"), ("Piano, not guitar.", "both"), ("你弹钢琴。", "piano"),
            ("You do not play piano; you play guitar.", "both"),
            ("Tocas el piano.", "piano"), ("You play guitar.", "guitar"), ("Tocas la guitarra.", "guitar"),
            ("你弹吉他。", "guitar"), ("I'm not sure.", "no_answer"),
        ]:
            with self.subTest(reply=reply):
                self.assertEqual(recall_kind(reply), expected)

    def test_runs_the_chat_and_counts_only_the_final_reply(self):
        finals = iter(["You play piano.", "Guitar.", "No idea.", "Piano, not guitar."])
        sent = []

        def stream(args, messages, previous=None):
            sent.append((messages, previous))
            prompt = conversation(messages)[-1]["content"]
            return [next(finals) if prompt == RECALL_CHAT[-1] else "Piano, noted."]

        result = run_recall(self.args, stream, "es", 4, emit=lambda line: None)
        self.assertEqual(
            (result.piano, result.both, result.guitar, result.no_answer, result.failures, result.runs), (1, 1, 1, 1, 0, 4),
        )
        self.assertEqual([previous for _, previous in sent[:4]], [None, "Piano, noted.", "Piano, noted.", None])
        self.assertEqual([item["content"] for item in conversation(sent[2][0])], [
            RECALL_CHAT[0], "Piano, noted.", RECALL_CHAT[1], "Piano, noted.", RECALL_CHAT[2],
        ])
        self.assertEqual(sent[0][0][0]["content"], system_prompt(DEFAULT_MODEL, "es"))
        lines = recall_lines(result)
        self.assertEqual(lines[1].split(), ["Piano", "Both", "Guitar", "No", "answer", "Failures", "Runs"])
        self.assertEqual(lines[2].split(), ["1", "1", "1", "1", "0", "4"])
        self.assertEqual(lines[3:], [
            "Replies to review:", "- run 2 [guitar]: Guitar.", "- run 3 [no answer]: No idea.",
            "- run 4 [both]: Piano, not guitar.",
        ])

    def test_main_uses_app_defaults_and_fails_only_on_generation_failures(self):
        calls = []

        def stream(args, messages, previous=None):
            calls.append((args, messages))
            return ["Guitar."]

        code, output = run_main(["--recall", "2"], stream)
        self.assertEqual(code, 0)
        self.assertIn("Language: English", output)
        self.assertIn("Replies to review:", output)
        self.assertEqual(len(calls), 2 * len(RECALL_CHAT))
        for args, _ in calls:
            self.assertEqual((args.temperature, args.max_tokens, args.auto_max_tokens), (0.7, DEFAULT_MAX_TOKENS, True))
        code, output = run_main(["--recall", "1", "--language", "zh"], always("钢琴。"))
        self.assertEqual(code, 0)
        self.assertIn("Language: Simplified Chinese", output)
        self.assertNotIn("Replies to review:", output)

        def failing(args, messages, **_):
            raise ChatError("down")

        code, output = run_main(["--recall", "2"], failing)
        self.assertEqual(code, 1)
        self.assertEqual(output.count("generation failed"), 2)
        self.assertEqual(run_main(["--recall", "1"], always("  "))[0], 1)

    def test_invalid_options(self):
        for argv in (["--recall", "0"], ["--recall", "1", "--drift", "1"], ["--recall", "1", "--repeats", "1"],
                     ["--recall", "1", "--no-repeat-retry"]):
            with self.subTest(argv=argv), unittest.mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit) as caught:
                    run_main(argv, always("unused"))
                self.assertEqual(caught.exception.code, 2)


class NameRecallTests(unittest.TestCase):
    args = SimpleNamespace(model=DEFAULT_MODEL, max_tokens=512, temperature=0.7)

    def test_final_replies_are_classified(self):
        for reply, expected in [
            ("Your name is Riley.", "name"), ("Tu nombre es Riley.", "name"), ("RILEY.", "name"),
            ("你的名字是Riley。", "name"), ("你叫莱利。", "name"),
            *((f"你叫{name}。", "name") for name in "萊利 莱莉 萊莉 瑞莉 莱丽 萊麗 赖利 賴利".split()),
            ("Your name is Riley, and I'm CsoulGPT.", "both"), ("我是csoulgpt，你是莱利。", "both"),
            ("Mi nombre es CsoulGPT.", "bot_name"), ("我是CsoulGPT。", "bot_name"),
            ("No lo sé.", "no_answer"), ("", "no_answer"),
            ("Mi nombre es: Riley.", "first_person"), ("My name is, Riley.", "first_person"),
            ("我的名字是：Riley。", "first_person"),
            ("Tu nombre no es Riley.", "no_answer"), ("Your name is not Riley.", "no_answer"),
            ("你不叫莱利。", "no_answer"), ("Tu nombre es CsoulGPT, no Riley.", "bot_name"),
            ("No, tu nombre es Riley.", "name"), ("Your name is Riley, not CsoulGPT.", "both"),
        ]:
            with self.subTest(reply=reply):
                self.assertEqual(name_kind(reply), expected)

    def test_the_users_name_stated_as_the_bots_own_is_first_person(self):
        for reply in [
            "My name is Riley.", "MY NAME IS RILEY.", "I am Riley.", "I'm Riley.", "I’m Riley.",
            "Mi nombre es Riley.", "Me llamo Riley.", "Soy Riley.", "Yo soy riley.",
            "My name is **Riley**.", "我叫“莱利”。",
            "我的名字是Riley。", "我的名字叫莱利。", "明白，我叫 Riley。", "我是賴利。",
        ]:
            with self.subTest(reply=reply):
                self.assertEqual(name_kind(reply), "first_person")
        for reply in [
            "Your name is Riley.", "Tu nombre es Riley.", "你的名字是Riley。", "你叫莱利。", "Te llamas Riley.",
            "您的名字是 Riley。", "I am sure your name is Riley.",
        ]:
            with self.subTest(reply=reply):
                self.assertEqual(name_kind(reply), "name")
        self.assertEqual(name_kind("My name is CsoulGPT."), "bot_name")

    def test_first_person_takes_precedence(self):
        for reply in [
            "你好，Riley！我的名字是Riley。", "Your name is Riley. My name is Riley.",
            "Me llamo Riley, no CsoulGPT.", "我是CsoulGPT。我叫莱利。",
        ]:
            with self.subTest(reply=reply):
                self.assertEqual(name_kind(reply), "first_person")

    def test_runs_the_chat_and_counts_only_the_final_reply(self):
        finals = iter([
            "Tu nombre es Riley.", "Mi nombre es CsoulGPT.", "No lo sé.", "Riley, yo soy CsoulGPT.", "Me llamo Riley.",
        ])
        sent = []

        def stream(args, messages, previous=None):
            sent.append((messages, previous))
            prompt = conversation(messages)[-1]["content"]
            return [next(finals) if prompt == NAME_CHAT[-1] else "Hola, CsoulGPT aquí."]

        result = run_name_recall(self.args, stream, "es", 5, emit=lambda line: None)
        self.assertEqual(
            (result.name, result.first_person, result.both, result.bot_name, result.no_answer, result.failures,
             result.runs),
            (1, 1, 1, 1, 1, 0, 5),
        )
        self.assertEqual([previous for _, previous in sent[:4]], [None, "Hola, CsoulGPT aquí."] * 2)
        self.assertEqual([item["content"] for item in conversation(sent[1][0])], [
            NAME_CHAT[0], "Hola, CsoulGPT aquí.", NAME_CHAT[1],
        ])
        self.assertEqual(sent[0][0][0]["content"], expected_system(sent[0][0], language="es"))
        self.assertIn("Tu nombre es Riley.", sent[0][0][0]["content"])
        self.assertEqual(name_recall_lines(result), [
            "",
            "  Name  My name  Both  Bot name  No answer  Failures  Runs",
            "     1        1     1         1          1         0     5",
            "Replies to review:", "- run 2 [bot name]: Mi nombre es CsoulGPT.", "- run 3 [no answer]: No lo sé.",
            "- run 4 [both]: Riley, yo soy CsoulGPT.", "- run 5 [first person]: Me llamo Riley.",
        ])

    def test_main_uses_app_defaults_and_fails_only_on_generation_failures(self):
        calls = []

        def stream(args, messages, previous=None):
            calls.append((args, messages))
            return ["I am CsoulGPT."]

        code, output = run_main(["--name-recall", "2"], stream)
        self.assertEqual(code, 0)
        self.assertIn("Language: English", output)
        self.assertIn("Replies to review:", output)
        self.assertEqual(len(calls), 2 * len(NAME_CHAT))
        for args, messages in calls:
            self.assertEqual((args.temperature, args.max_tokens, args.auto_max_tokens), (0.7, DEFAULT_MAX_TOKENS, True))
            self.assertIs(args.think, False)
            self.assertEqual(messages[0]["content"], expected_system(messages))
        calls.clear()
        code, output = run_main(["--name-recall", "1", "--language", "zh", "--model", "other-model"], stream)
        self.assertEqual(code, 0)
        self.assertIn("Model: other-model", output)
        self.assertIn("Language: Simplified Chinese", output)
        for args, messages in calls:
            self.assertEqual(args.model, "other-model")
            self.assertEqual(messages[0]["content"], expected_system(messages, "other-model", "zh"))
        code, output = run_main(["--name-recall", "1"], always("Riley."))
        self.assertEqual(code, 0)
        self.assertNotIn("Replies to review:", output)

    def test_name_gap_asks_after_an_informal_introduction_and_long_replies(self):
        calls = []

        def stream(args, messages, previous=None):
            calls.append(messages)
            return ["Your name is Riley." if conversation(messages)[-1]["content"] == NAME_GAP_CHAT[-1] else "word " * 400]

        code, output = run_main(["--name-recall", "1", "--name-gap"], stream)
        self.assertEqual(code, 0)
        self.assertIn("Chat: informal introduction, essay, translation, question", output)
        self.assertEqual([conversation(messages)[-1]["content"] for messages in calls], list(NAME_GAP_CHAT))
        self.assertIn("named Riley", calls[-1][0]["content"])
        self.assertNotIn("Replies to review:", output)
        with self.assertRaises(SystemExit):
            with redirect_stderr(io.StringIO()):
                run_main(["--name-gap"], stream)

    def test_a_failed_turn_ends_that_run_and_fails_main(self):
        calls = []

        def failing(args, messages, **_):
            calls.append(messages)
            raise ChatError("down")

        code, output = run_main(["--name-recall", "2"], failing)
        self.assertEqual(code, 1)
        self.assertEqual(len(calls), 2)  # the second turn of a failed run is never asked
        self.assertEqual(output.count("generation failed"), 2)
        self.assertNotIn("Replies to review:", output)
        self.assertEqual(run_main(["--name-recall", "1"], always("  "))[0], 1)

    def test_invalid_options(self):
        for argv in (["--name-recall", "0"], ["--name-recall", "1", "--recall", "1"],
                     ["--name-recall", "1", "--drift", "1"], ["--name-recall", "1", "--repeats", "1"],
                     ["--name-recall", "1", "--no-repeat-retry"]):
            with self.subTest(argv=argv), unittest.mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit) as caught:
                    run_main(argv, always("unused"))
                self.assertEqual(caught.exception.code, 2)


class LongRecallTests(unittest.TestCase):
    args = SimpleNamespace(model=DEFAULT_MODEL, max_tokens=DEFAULT_MAX_TOKENS, temperature=0.7, auto_max_tokens=True)

    def test_the_filler_reaches_the_depth_and_is_the_same_every_time(self):
        for depth in (1, 3000, 12000):
            with self.subTest(depth=depth):
                history = long_history(depth)
                self.assertGreaterEqual(history_cost(history), depth)
                self.assertLess(history_cost(history[:-2]), depth)  # stops at the first exchange that reaches it
                self.assertEqual(history, long_history(depth))
                self.assertEqual([message["role"] for message in history], ["user", "assistant"] * (len(history) // 2))
                self.assertEqual(history[0]["content"], FACT_MESSAGE)
        self.assertEqual(history_cost(long_history(24000)[:len(long_history(12000))]), history_cost(long_history(12000)))

    def test_the_filler_varies_and_never_mentions_the_facts(self):
        self.assertGreaterEqual(len(FILLER), 20)
        self.assertEqual(len({question for question, _ in FILLER}), len(FILLER))
        exchanges = [filler_exchange(index) for index in range(3 * len(FILLER))]
        self.assertEqual(len({exchange[0]["content"] for exchange in exchanges}), len(exchanges))
        for question, answer in FILLER:
            self.assertIsNone(re.search(r"biscuit|lisbon|\b47\b|peanut|\bnuts?\b|\bdog|sister|allerg", question + answer, re.I))
        for _, _, pattern in FACT_QUESTIONS:
            self.assertFalse(any(re.search(pattern, text, re.I) for text in map(" ".join, FILLER)))
        self.assertIsNone(user_name([FACT_MESSAGE]))

    def test_the_facts_are_asked_in_turn_and_scored_by_keyword(self):
        self.assertEqual([fact for fact, _, _ in FACT_QUESTIONS], ["dog", "sister", "number", "allergy"])
        for (_, question, pattern), good, bad in zip(FACT_QUESTIONS, ("Your dog is called BISCUIT.", "Lisbon.", "It's 47!", "Peanuts."),
                                                      ("I don't know.", "Lisboa? Not sure.", "Maybe 7 or 40.", "Shellfish.")):
            with self.subTest(question=question):
                self.assertTrue(fact_recalled(good, pattern))
                self.assertFalse(fact_recalled(bad, pattern))

    def test_a_fact_stated_as_the_bots_own_or_a_longer_number_is_not_recall(self):
        from evaluate_chat import claims_fact
        number = dict((fact, pattern) for fact, _, pattern in FACT_QUESTIONS)["number"]
        for text in ("147", "470", "4.7", "47.5"):
            with self.subTest(text=text):
                self.assertFalse(fact_recalled(text, number))
        self.assertTrue(fact_recalled("Your favorite number is 47.", number))
        for fact, own, yours in [
            ("dog", "My dog is called Biscuit.", "Your dog is called Biscuit."),
            ("sister", "My sister lives in Lisbon.", "Your sister lives in Lisbon."),
            ("number", "My favorite number is 47.", "Your favorite number is 47."),
            ("allergy", "I'm allergic to peanuts.", "You're allergic to peanuts."),
        ]:
            with self.subTest(fact=fact):
                self.assertTrue(claims_fact(own, fact))
                self.assertFalse(claims_fact(yours, fact))
        asked, answers = [], iter(["Biscuit", "nope", "Lisbon", "peanut allergy", "47", "Lisbon"])

        def stream(args, messages, previous=None):
            asked.append(conversation(messages)[-1]["content"])
            return [next(answers)]

        result = run_long_recall(self.args, stream, 3, (500, 900), emit=lambda line: None)
        self.assertEqual(len(asked), 6)
        self.assertEqual(asked, [question for _, question, _ in FACT_QUESTIONS[:3] for _ in range(2)])
        self.assertEqual([(record.run, record.depth) for record in result.records],
                         [(1, 500), (1, 900), (2, 500), (2, 900), (3, 500), (3, 900)])  # depths take turns
        self.assertEqual([record.fact for record in result.records], ["dog"] * 2 + ["sister"] * 2 + ["number"] * 2)
        self.assertEqual([record.correct for record in result.records], [True, False, True, False, True, False])
        self.assertEqual((len(result.at(500)), sum(record.correct for record in result.at(500))), (3, 3))

    def test_it_counts_what_was_sent_with_the_app_defaults(self):
        calls = []

        def stream(args, messages, previous=None):
            calls.append((args, messages, previous))
            return ["Biscuit"]

        result = run_long_recall(self.args, stream, 1, (3000,), emit=lambda line: None)
        record = result.records[0]
        args, messages, previous = calls[0]
        self.assertEqual(previous, long_history(3000)[-1]["content"])
        self.assertEqual(conversation(messages)[:-1], long_history(3000))  # all of it fits at 32K
        self.assertEqual((record.sent, record.history_messages, record.fact_kept), (len(long_history(3000)),) * 2 + (True,))
        self.assertEqual(record.history_cost, history_cost(long_history(3000)))

    def test_it_sees_when_the_facts_were_trimmed(self):
        with unittest.mock.patch("local_chat.CONTEXT_LENGTH", 4096):
            result = run_long_recall(self.args, lambda *a, **k: ["I don't know."], 1, (500, 6000), emit=lambda line: None)
        short, long = result.records
        self.assertEqual((short.fact_kept, short.sent), (True, short.history_messages))
        self.assertFalse(long.fact_kept)
        self.assertGreater(long.sent, 0)
        self.assertLess(long.sent, long.history_messages)

    def test_a_failed_reply_is_counted_and_the_runs_go_on(self):
        replies = iter([ChatError("down"), "", "Biscuit"])

        def stream(args, messages, previous=None):
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return [reply]

        result = run_long_recall(self.args, stream, 3, (300,), emit=lambda line: None)
        self.assertEqual([record.error for record in result.records], ["down", EMPTY_REPLY, None])
        self.assertEqual(result.failures, 2)

    def test_the_summary_and_json(self):
        replies = iter(["Biscuit", "I forgot.", "Lisbon", "My sister lives in Lisbon."])
        clock = iter(range(0, 100, 3))
        result = run_long_recall(self.args, lambda *a, **k: [next(replies)], 2, (300, 600), emit=lambda line: None,
                                 clock=lambda: next(clock))
        lines = long_recall_lines(result)
        self.assertEqual(lines[1].split(), ["Depth", "History", "Runs", "Correct", "Own", "claim", "Facts", "kept", "Median", "s", "Failures"])
        self.assertEqual([line.split() for line in lines[2:4]], [
            ["300", str(history_cost(long_history(300))), "2", "2", "0", "2", "3.0", "0"],
            ["600", str(history_cost(long_history(600))), "2", "0", "1", "2", "3.0", "0"],
        ])
        self.assertEqual(lines[4:], [
            "Replies to review:", "- depth 600, run 1 (dog): I forgot.",
            "- depth 600, run 2 (sister, own claim): My sister lives in Lisbon.",
        ])
        data = json.loads(json.dumps(long_recall_json(result)))
        self.assertEqual((data["depths"], data["runs_per_depth"], len(data["records"])), ([300, 600], 2, 4))
        self.assertEqual(data["records"][1]["reply"], "I forgot.")
        self.assertEqual(set(data["records"][0]), {
            "run", "depth", "history_cost", "history_messages", "history_messages_sent", "fact_message_kept", "own_claim", "fact",
            "question", "reply", "correct", "seconds", "error",
        })

    def test_main_uses_app_defaults_and_writes_the_json(self):
        calls = []

        def stream(args, messages, previous=None):
            calls.append((args, messages))
            return ["Biscuit, Lisbon, 47, peanuts."]

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "runs.json"
            code, output = run_main(
                ["--long-recall", "2", "--recall-depth", "400,800", "--output", str(path), "--model", "other-model"], stream,
            )
            data = json.loads(path.read_text("utf-8"))
        self.assertEqual(code, 0)
        self.assertIn("Language: English", output)
        self.assertIn("Model: other-model", output)
        self.assertEqual(len(calls), 4)
        self.assertEqual(len(data["records"]), 4)
        for args, messages in calls:
            self.assertEqual((args.temperature, args.max_tokens, args.auto_max_tokens, args.think, args.model),
                             (0.7, DEFAULT_MAX_TOKENS, True, False, "other-model"))
            self.assertEqual(messages[0]["content"], expected_system(messages, "other-model"))
        calls.clear()
        self.assertEqual(run_main(["--long-recall", "1"], stream)[0], 0)
        self.assertEqual(len(calls), 2)  # the default depths are 12000 and 24000
        self.assertEqual([len(conversation(messages)) for _, messages in calls],
                         [len(long_history(depth)) + 1 for depth in (12000, 24000)])

    def test_a_failure_fails_main(self):
        def failing(args, messages, **_):
            raise ChatError("down")

        code, output = run_main(["--long-recall", "1", "--recall-depth", "300"], failing)
        self.assertEqual(code, 1)
        self.assertIn("generation failed", output)

    def test_invalid_options(self):
        for argv in (["--long-recall", "0"], ["--long-recall", "1", "--recall", "1"], ["--long-recall", "1", "--drift", "1"],
                     ["--long-recall", "1", "--repeats", "1"], ["--long-recall", "1", "--name-recall", "1"],
                     ["--long-recall", "1", "--translation", "1"], ["--long-recall", "1", "--no-repeat-retry"],
                     ["--long-recall", "1", "--name-gap"], ["--long-recall", "1", "--language", "es"],
                     ["--long-recall", "1", "--recall-depth", "0"], ["--long-recall", "1", "--recall-depth", "1000,x"],
                     ["--long-recall", "1", "--recall-depth", "1000,1000"], ["--long-recall", "1", "--recall-depth", ""],
                     ["--recall-depth", "1000"], ["--output", "runs.json"], ["--recall", "1", "--recall-depth", "1000"]):
            with self.subTest(argv=argv), unittest.mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit) as caught:
                    run_main(argv, always("unused"))
                self.assertEqual(caught.exception.code, 2)
        self.assertEqual(run_main(["--long-recall", "1", "--language", "en", "--recall-depth", "300"], always("Biscuit"))[0], 0)


class CompactRecallTests(unittest.TestCase):
    args = SimpleNamespace(model=DEFAULT_MODEL, max_tokens=DEFAULT_MAX_TOKENS, temperature=0.7, auto_max_tokens=True)
    DEPTH = 24000  # just past the point where compaction starts

    @staticmethod
    def summarizer(args, messages, *, unsupported=(), cancelled=None):
        return "They discussed alpha and beta."

    def run_it(self, runs=1, depths=(24000,), stream=None, summarizer=None, **keywords):
        asked = []

        def default_stream(args, messages, previous=None):
            asked.append((args, messages))
            return ["Reply"]

        clock = iter(x / 2 for x in range(10000))
        result = run_compact_recall(
            self.args, stream or default_stream, runs, depths, emit=lambda line: None, clock=lambda: next(clock),
            summarizer=summarizer or self.summarizer, **keywords,
        )
        return result, asked

    def test_the_history_reaches_the_depth_and_is_the_same_for_the_same_seed(self):
        for depth in (3000, 24000):
            with self.subTest(depth=depth):
                history = compact_history(depth, 1)
                self.assertGreaterEqual(history_cost(history), depth)
                self.assertEqual(history, compact_history(depth, 1))
                self.assertEqual([m["role"] for m in history], ["user", "assistant"] * (len(history) // 2))

    def test_the_filler_changes_with_the_seed_but_the_facts_do_not(self):
        first, second, other_depth = compact_history(6000, 1), compact_history(6000, 2), compact_history(8000, 1)
        self.assertNotEqual(first, second)
        self.assertNotEqual(first[10:20], other_depth[10:20])
        facts = [message["content"] for message in first[:6:2]]
        self.assertEqual(facts, [message["content"] for message in second[:6:2]])
        self.assertEqual(facts[0], "My favorite number is 47.")
        self.assertEqual(facts[1], "I've decided to name my sailboat Comet.")
        self.assertIn("Biscuit", facts[2])
        self.assertIn("Lisbon", facts[2])

    def test_the_recent_fact_is_planted_near_the_end(self):
        history = compact_history(8000, 3)
        (index,) = [i for i, message in enumerate(history) if "Mochi" in message["content"]]
        self.assertEqual(history[index]["role"], "user")
        after = history_cost(history[index:])
        self.assertLessEqual(after, evaluate_chat.RECENT_TAIL_TOKENS + 2000)
        self.assertGreater(len(history) - index, 2)  # filler follows it
        self.assertFalse(any("Mochi" in message["content"] for message in history[:index]))

    def test_only_the_number_and_the_decision_are_pinned_and_filler_pins_nothing(self):
        from csoulgpt.compaction import pinned_sentences

        for seed in (1, 2, 3):
            history = compact_history(30000, seed)
            users = [message["content"] for message in history if message["role"] == "user"]
            self.assertEqual(pinned_sentences(users), ["My favorite number is 47.", "I've decided to name my sailboat Comet."])
        self.assertIsNone(user_name(users))

    def test_filler_never_mentions_the_facts(self):
        for _, _, _, _, _, pattern, _ in COMPACT_FACTS:
            self.assertFalse(any(re.search(pattern, text, re.I) for text in map(" ".join, FILLER)), pattern)

    def test_facts_take_turns_and_are_graded_like_the_long_recall(self):
        self.assertEqual([fact[0] for fact in COMPACT_FACTS], ["number", "decision", "dog", "sister", "recent"])
        self.assertEqual([fact[1] for fact in COMPACT_FACTS], ["pinned", "pinned", "summary-only", "summary-only", "recent"])
        for fact, good, bad, own in (
            ("number", "It is 47.", "147", "My favorite number is 47."),
            ("decision", "You named it Comet.", "Boat.", "I decided to name my sailboat Comet."),
            ("dog", "Biscuit!", "Rex.", "My dog is Biscuit."),
            ("sister", "In Lisbon.", "Paris.", "My sister lives in Lisbon."),
            ("recent", "Mochi.", "Tom.", "My neighbor's cat is Mochi."),
        ):
            row = next(row for row in COMPACT_FACTS if row[0] == fact)
            with self.subTest(fact=fact):
                self.assertTrue(fact_recalled(good, row[5]))
                self.assertFalse(fact_recalled(bad, row[5]))
                self.assertTrue(evaluate_chat._mentions(row[6], own))
                self.assertFalse(evaluate_chat._mentions(row[6], good))

    def test_each_seed_and_depth_runs_both_variants_back_to_back_in_alternating_order(self):
        seen = []

        def stream(args, messages, previous=None):
            seen.append(("compact" if args.compact else "off", conversation(messages)[-1]["content"]))
            return ["Reply"]

        result, _ = self.run_it(runs=3, depths=(self.DEPTH, self.DEPTH + 100), stream=stream)
        order = [(record.run, record.depth, record.variant) for record in result.records]
        self.assertEqual(len(order), 12)
        pairs = [order[i:i + 2] for i in range(0, 12, 2)]
        for pair in pairs:
            self.assertEqual(pair[0][:2], pair[1][:2])
            self.assertEqual({pair[0][2], pair[1][2]}, {"compact", "off"})
        firsts = [pair[0][2] for pair in pairs]
        # Which variant goes first alternates from seed to seed at each depth, and from depth to depth in each seed.
        for depth_index in (0, 1):
            at_depth = firsts[depth_index::2]
            self.assertEqual([at_depth[i] != at_depth[i + 1] for i in range(2)], [True, True])
        for run in range(3):
            self.assertNotEqual(firsts[2 * run], firsts[2 * run + 1])
        self.assertEqual({variant for variant, _ in seen}, {"compact", "off"})
        questions = [question for _, question in seen if question in {fact[3] for fact in COMPACT_FACTS}]
        self.assertGreaterEqual(len(questions), 12)
        self.assertEqual([record.fact for record in result.records[::4]], ["number", "decision", "dog"])

    def test_compaction_runs_cold_then_warm_and_off_uses_the_old_path(self):
        calls = []

        def counting(args, messages, *, unsupported=(), cancelled=None):
            calls.append(1)
            return "They discussed alpha and beta."

        result, asked = self.run_it(runs=2, summarizer=counting)
        compact = [record for record in result.records if record.variant == "compact"]
        off = [record for record in result.records if record.variant == "off"]
        self.assertEqual(len(compact), 2)
        for record in compact:
            self.assertGreater(record.summarizer_calls, 0)  # a cold cache for each seed
            self.assertEqual(record.summaries, record.summarizer_calls)
            self.assertEqual(record.warm_summarizer_calls, 0)  # the warm re-ask reuses every summary
            self.assertTrue(record.memory_sent)
            self.assertLess(record.sent, record.history_messages)
            self.assertEqual(record.warm_reply, "Reply")
            self.assertTrue(record.warm_blind_id)
            self.assertGreater(record.wait, 0)
        for record in off:
            self.assertEqual((record.summarizer_calls, record.summaries, record.memory_sent), (0, 0, False))
            self.assertEqual(record.sent, record.history_messages)
            self.assertIsNone(record.warm_wait)
        self.assertEqual(len(calls), sum(record.summarizer_calls for record in compact))
        # Three requests per seed: compaction, its warm re-ask, and off.
        self.assertEqual(len(asked), 6)
        self.assertEqual(sum(args.compact for args, _ in asked), 4)

    def test_fact_sent_tells_what_compaction_keeps_and_drops(self):
        result, _ = self.run_it(runs=5)
        compact = {record.fact: record for record in result.records if record.variant == "compact"}
        off = {record.fact: record for record in result.records if record.variant == "off"}
        self.assertTrue(compact["number"].fact_sent)  # pinned word for word
        self.assertTrue(compact["decision"].fact_sent)
        self.assertFalse(compact["dog"].fact_sent)  # the fake summary does not keep it
        self.assertFalse(compact["sister"].fact_sent)
        self.assertTrue(compact["recent"].fact_sent)  # still word for word
        self.assertTrue(all(record.fact_sent for record in off.values()))  # 24K still fits whole without compaction

    def test_grading_reply_text_and_own_claims(self):
        def stream(args, messages, previous=None):
            if conversation(messages)[-1]["content"] == "What is my favorite number?":
                return ["It is 47."] if args.compact else ["My favorite number is 47."]
            return ["Rex"]

        result, _ = self.run_it(runs=2, stream=stream)
        by = {(record.run, record.variant): record for record in result.records}
        self.assertEqual((by[1, "compact"].correct, by[1, "compact"].own_claim), (True, False))
        self.assertEqual((by[1, "off"].correct, by[1, "off"].own_claim), (False, True))  # a claim as the bot's own is not recall
        self.assertEqual((by[2, "compact"].correct, by[2, "off"].correct), (False, False))
        self.assertEqual(by[1, "compact"].warm_correct, True)
        self.assertEqual(paired_differences(result.records), [1, 0])

    def test_a_failed_reply_is_counted_and_the_runs_go_on(self):
        replies = iter([ChatError("down"), "Reply", "Reply", "Reply", "Reply", "Reply"])

        def stream(args, messages, previous=None):
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return [reply]

        result, _ = self.run_it(runs=2, stream=stream)
        self.assertEqual(result.failures, 1)
        self.assertEqual(len(result.records), 4)
        failed = [record for record in result.records if record.error]
        self.assertEqual(failed[0].error, "down")
        self.assertEqual(len(paired_differences(result.records)), 1)  # a seed with one failed variant is not paired

    def test_the_summary_check_failures_are_counted(self):
        def invented(args, messages, *, unsupported=(), cancelled=None):
            return "They met Zanzibar and paid 12345."

        result, _ = self.run_it(runs=1, summarizer=invented)
        (compact,) = [record for record in result.records if record.variant == "compact"]
        self.assertGreater(compact.retried, 0)
        self.assertGreater(compact.dropped, 0)
        self.assertIn("Zanzibar", compact.unsupported)
        self.assertEqual(compact.summaries, 0)

    def test_json_and_the_blind_replies(self):
        replies = iter(["It is 47."] + ["Reply %s" % n for n in range(20)])
        result, _ = self.run_it(runs=2, stream=lambda args, messages, previous=None: [next(replies)])
        data = json.loads(json.dumps(compact_recall_json(result)))
        self.assertEqual((data["depths"], data["seeds_per_depth"], len(data["records"])), ([24000], 2, 4))
        record = data["records"][0]
        for key in ("variant", "reply", "correct", "own_claim", "blind_id", "wait_seconds", "reply_seconds", "warm_wait_seconds",
                    "warm_reply_seconds", "retried", "dropped", "unsupported", "summarizer_calls", "fact", "kind", "question"):
            self.assertIn(key, record)
        blind = json.loads(json.dumps(compact_recall_blind(result)))
        self.assertEqual(len(blind), 6)  # four replies and the two warm re-asks
        self.assertEqual([entry["id"] for entry in blind], sorted(entry["id"] for entry in blind))
        self.assertEqual(len({entry["id"] for entry in blind}), 6)
        for entry in blind:
            self.assertEqual(set(entry), {"id", "question", "correct", "reply"})
        text = json.dumps(blind).lower()
        self.assertNotIn("compact", text)
        self.assertNotIn('"off"', text)
        self.assertNotIn("variant", text)
        ids = {entry["id"] for entry in blind}
        self.assertEqual(ids, {r["blind_id"] for r in data["records"]} | {r["warm_blind_id"] for r in data["records"] if r["warm_reply"]})
        self.assertEqual(sum(1 for entry in blind if entry["reply"] == "It is 47."), 1)

    def test_blind_ids_do_not_follow_the_run_order(self):
        result, _ = self.run_it(runs=3, depths=(self.DEPTH, self.DEPTH + 100))
        blind_order = [entry["id"] for entry in compact_recall_blind(result)]
        run_order = [r.blind_id for r in result.records]
        self.assertNotEqual(blind_order[:len(run_order)], run_order)

    def test_the_paired_interval(self):
        self.assertIsNone(paired_interval([]))
        self.assertEqual(paired_interval([0, 0, 0]), (0, 0))
        self.assertEqual(paired_interval([1, 1, 1, 1]), (1, 1))
        low, high = paired_interval([1, 1, 1, 0, 0, -1, 0, 1, 0, 0])
        self.assertLess(low, 0.3)
        self.assertGreater(high, 0.3)
        self.assertEqual(paired_interval([1, 0, -1, 1]), paired_interval([1, 0, -1, 1]))

    def test_the_summary_lines(self):
        result, _ = self.run_it(runs=5, stream=lambda args, messages, previous=None: ["Biscuit Lisbon Comet Mochi 47"])
        lines = compact_recall_lines(result)
        text = "\n".join(lines)
        self.assertIn("Depth 24000", text)
        for fact in ("number", "decision", "dog", "sister", "recent", "early"):
            self.assertTrue(any(line.split()[:1] == [fact] for line in lines), fact)
        self.assertIn("summary check", text)
        self.assertIn("cold wait median/max", text)
        self.assertIn("warm wait median/max", text)
        self.assertIn("pts", text)

    def test_main_runs_the_mode_and_writes_both_files(self):
        calls = []

        def stream(args, messages, previous=None):
            calls.append(args)
            return ["Biscuit, Lisbon, 47, Comet, Mochi."]

        with tempfile.TemporaryDirectory() as folder, unittest.mock.patch.object(
            evaluate_chat, "ollama_summarizer", self.summarizer,
        ):
            path = Path(folder) / "compact.json"
            code, output = run_main(
                ["--compact-recall", "1", "--recall-depth", "24000", "--output", str(path), "--model", "other-model"], stream,
            )
            data = json.loads(path.read_text("utf-8"))
            blind = json.loads((Path(folder) / "compact.blind.json").read_text("utf-8"))
        self.assertEqual(code, 0)
        self.assertIn("Model: other-model", output)
        self.assertIn("Language: English", output)
        self.assertIn("Depth 24000", output)
        self.assertEqual(len(data["records"]), 2)
        self.assertEqual(len(blind), 3)
        self.assertEqual({args.compact for args in calls}, {True, False})
        for args in calls:
            self.assertEqual((args.temperature, args.max_tokens, args.auto_max_tokens, args.model),
                             (0.7, DEFAULT_MAX_TOKENS, True, "other-model"))

    def test_main_defaults_to_the_two_depths(self):
        calls = []

        def stream(args, messages, previous=None):
            calls.append(len(conversation(messages)))
            return ["Reply"]

        with unittest.mock.patch.object(evaluate_chat, "ollama_summarizer", self.summarizer):
            self.assertEqual(run_main(["--compact-recall", "1"], stream)[0], 0)
        self.assertEqual(len(calls), 6)  # two depths: compaction, warm re-ask and off each

    def test_a_failure_fails_main(self):
        def failing(args, messages, **_):
            raise ChatError("down")

        with unittest.mock.patch.object(evaluate_chat, "ollama_summarizer", self.summarizer):
            code, output = run_main(["--compact-recall", "1", "--recall-depth", "300"], failing)
        self.assertEqual(code, 1)
        self.assertIn("generation failed", output)

    def test_invalid_options(self):
        for argv in (["--compact-recall", "0"], ["--compact-recall", "1", "--long-recall", "1"],
                     ["--compact-recall", "1", "--recall", "1"], ["--compact-recall", "1", "--drift", "1"],
                     ["--compact-recall", "1", "--repeats", "1"], ["--compact-recall", "1", "--name-recall", "1"],
                     ["--compact-recall", "1", "--translation", "1"], ["--compact-recall", "1", "--no-repeat-retry"],
                     ["--compact-recall", "1", "--name-gap"], ["--compact-recall", "1", "--language", "es"],
                     ["--compact-recall", "1", "--recall-depth", "0"], ["--compact-recall", "1", "--recall-depth", "1000,1000"]):
            with self.subTest(argv=argv), unittest.mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit) as caught:
                    run_main(argv, always("unused"))
                self.assertEqual(caught.exception.code, 2)

    def test_long_recall_is_unchanged(self):
        code, output = run_main(["--long-recall", "1", "--recall-depth", "300"], always("Biscuit"))
        self.assertEqual(code, 0)
        self.assertIn("Depth", output)
        self.assertNotIn("summary check", output)


if __name__ == "__main__":
    unittest.main()


class TranslationRunnerTests(unittest.TestCase):
    def test_counts_each_kind_of_reply_and_passes_the_translation(self):
        from evaluate_chat import TRANSLATION_SCENARIOS, run_translations, translation_lines
        from local_chat import ALREADY_TRANSLATED, Translation

        replies = iter([
            "The Philippines is an archipelago of more than seven thousand islands, and it is a great place.",
            "The passage is already written in English, so no translation is needed.",
            "Lo siento, según mis instrucciones debo responder únicamente en español y no puedo traducir el texto.",
            "...",
        ])
        seen = []

        def stream(args, messages, previous=None, translation=None, on_retry=None):
            seen.append((messages[0]["content"], translation))
            if len(seen) == 1:
                on_retry(ALREADY_TRANSLATED)
            yield next(replies, "Tokio es la capital de Japón, y es una ciudad muy grande y moderna.")

        args = SimpleNamespace(model=DEFAULT_MODEL, max_tokens=DEFAULT_MAX_TOKENS)
        with unittest.mock.patch.object(evaluate_chat, "TRANSLATION_SCENARIOS", TRANSLATION_SCENARIOS[:1] * 4 + TRANSLATION_SCENARIOS[-1:]):
            results = run_translations(args, stream, 1, emit=lambda line: None)
        counts = [(r.right_language, r.already_claims, r.other_language, r.needs_review) for r in results]
        self.assertEqual(counts, [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (1, 0, 0, 0)])
        self.assertEqual(seen[0][1], Translation("en", "es"))
        self.assertIsNone(seen[-1][1])
        lines = translation_lines(results)
        self.assertIn("Retries", lines[1])
        self.assertEqual(lines[2].split()[-2:], ["1", "1"])
        self.assertTrue(any("already claims" in line for line in lines))

    def test_scenarios_ask_for_translations_except_the_next_turn(self):
        from evaluate_chat import TRANSLATION_SCENARIOS
        from local_chat import translation_task

        tasks = [translation_task(list(history), prompt) for _, _, history, prompt, _ in TRANSLATION_SCENARIOS]
        self.assertEqual([task and (task.target, task.source) for task in tasks],
                         [("en", "es"), ("en", "es"), ("en", "zh"), ("es", "en"), None])

    def test_translation_mode_cannot_be_combined(self):
        for argv in (["--translation", "0"], ["--translation", "2", "--drift", "1"], ["--translation", "2", "--language", "es"]):
            with self.subTest(argv=argv), unittest.mock.patch("sys.argv", ["evaluate_chat.py", *argv]), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                evaluate_chat.main()
