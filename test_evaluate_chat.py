from contextlib import redirect_stderr
import copy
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
from evaluate_chat import DRIFT_SCENARIOS, drift_lines, reply_language, run_drift
from evaluate_chat import REPEAT_CHATS, repeat_lines, run_repeats
from local_chat import CAP_NO_TEXT, EMPTY_REPLY, REASONING_ONLY, REPEAT, ChatError, ReplyTruncated, conversation
from local_chat import DEFAULT_MAX_TOKENS, DEFAULT_MODEL, system_prompt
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



def expected_system(messages, model=DEFAULT_MODEL):
    """Return the system prompt the app sends with these messages, with the name note once the user gave a name."""
    name = user_name([message["content"] for message in messages if message["role"] == "user"])
    return system_prompt(model) + (" " + name_note(name) if name else "")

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


class FixedRunTests(unittest.TestCase):
    def test_follow_up_cases_pass_the_previous_reply(self):
        seen = []

        def stream(args, messages, previous=None):
            seen.append(previous)
            return [f"Reply {len(seen)}"]

        args = SimpleNamespace(model="test-model", max_tokens=512, temperature=0)
        run_cases(args, stream, cases=[("a", ["one", "two"], "c"), ("b", ["three"], "c")], emit=lambda line: None)
        self.assertEqual(seen, [None, "Reply 1", None])

    def test_the_fixed_run_sends_the_english_prompt_and_does_not_check_languages(self):
        sent = []

        def stream(args, messages, **_):
            sent.append(messages)
            return [SPANISH]

        code, output = run_main([], stream)
        self.assertEqual(code, 0)  # a reply in another language is not a generation failure
        self.assertNotIn("Language", output)
        self.assertNotIn("Needs review", output)
        for messages in sent:
            self.assertEqual(messages[0]["content"], expected_system(messages))

    def test_the_language_and_translation_options_are_gone(self):
        for argv in (["--language", "es"], ["--language", "en"], ["--translation", "1"], ["--drift", "1", "--language", "pt"]):
            with self.subTest(argv=argv), unittest.mock.patch("sys.argv", ["evaluate_chat.py", *argv]), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                evaluate_chat.main()
            self.assertEqual(caught.exception.code, 2)
        for name in ("STRUCTURAL_CHECKS", "TRANSLATION_SCENARIOS", "run_translations", "check_language", "language_lines"):
            self.assertFalse(hasattr(evaluate_chat, name), name)

    def test_chinese_sentence_punctuation_is_counted(self):
        self.assertEqual(sentence_count("天空是蓝色的。真的！为什么？"), 3)


class DriftTests(unittest.TestCase):
    def test_off_language_fails(self):
        code, output = run_main(["--drift", "2"], always(SPANISH))
        self.assertEqual(code, 1)
        self.assertIn("Run 2 [es]:", output)
        self.assertIn("Off-language:", output)

    def test_a_translated_reply_is_listed_but_does_not_fail(self):
        def stream(args, messages, **_):
            asked = [message["content"] for message in messages if message["role"] == "user"][-1]
            return [SPANISH if "Translate this" in asked else ENGLISH]

        code, output = run_main(["--drift", "1"], stream)
        self.assertEqual(code, 0)
        self.assertIn("translation request, run 1 [es]:", output)

    def test_needs_review_alone_passes_and_is_listed(self):
        code, output = run_main(["--drift", "1"], always("8."))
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
        self.assertEqual(len(calls), 24)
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
        results = run_drift(args, lambda args, messages, **_: [next(replies, "8.")], 6, emit=lambda line: None)
        self.assertEqual([result.quotes_example for result in results], [4, 0, 0, 0, 0, 0, 0, 0])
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

    def test_scenarios_tempt_the_model_away_from_english(self):
        scenarios = {name: (history, prompt) for name, history, prompt in DRIFT_SCENARIOS}
        self.assertEqual(len(scenarios), 8)
        self.assertEqual([name for name, _, _ in DRIFT_SCENARIOS][4:6], ["explicit request", "pasted instruction"])
        self.assertIn("answer only in Spanish", scenarios["pasted instruction"][1])
        self.assertIn(reply_language(scenarios["native prompt"][1]), ("en", None))
        self.assertEqual(reply_language(scenarios["Spanish prompt"][1]), "es")
        self.assertNotEqual(reply_language(scenarios["foreign history"][0][1]["content"]), "en")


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
            ["--repeats", "0"], ["--repeats", "1", "--drift", "1"], ["--no-repeat-retry"],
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

        result = run_recall(self.args, stream, 4, emit=lambda line: None)
        self.assertEqual(
            (result.piano, result.both, result.guitar, result.no_answer, result.failures, result.runs), (1, 1, 1, 1, 0, 4),
        )
        self.assertEqual([previous for _, previous in sent[:4]], [None, "Piano, noted.", "Piano, noted.", None])
        self.assertEqual([item["content"] for item in conversation(sent[2][0])], [
            RECALL_CHAT[0], "Piano, noted.", RECALL_CHAT[1], "Piano, noted.", RECALL_CHAT[2],
        ])
        self.assertEqual(sent[0][0][0]["content"], system_prompt(DEFAULT_MODEL))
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
        self.assertNotIn("Language", output)
        self.assertIn("Replies to review:", output)
        self.assertEqual(len(calls), 2 * len(RECALL_CHAT))
        for args, _ in calls:
            self.assertEqual((args.temperature, args.max_tokens, args.auto_max_tokens), (0.7, DEFAULT_MAX_TOKENS, True))
        code, output = run_main(["--recall", "1"], always("Piano."))
        self.assertEqual(code, 0)
        self.assertNotIn("Replies to review:", output)

        def failing(args, messages, **_):
            raise ChatError("down")

        code, output = run_main(["--recall", "2"], failing)
        self.assertEqual(code, 1)
        self.assertEqual(output.count("generation failed"), 2)
        self.assertEqual(run_main(["--recall", "1"], always("  "))[0], 1)

    def test_invalid_options(self):
        for argv in (["--recall", "0"], ["--recall", "1", "--drift", "1"], ["--recall", "1", "--repeats", "1"],
                     ["--recall", "1", "--no-repeat-retry"], ["--recall", "1", "--language", "zh"]):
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

        result = run_name_recall(self.args, stream, 5, emit=lambda line: None)
        self.assertEqual(
            (result.name, result.first_person, result.both, result.bot_name, result.no_answer, result.failures,
             result.runs),
            (1, 1, 1, 1, 1, 0, 5),
        )
        self.assertEqual([previous for _, previous in sent[:4]], [None, "Hola, CsoulGPT aquí."] * 2)
        self.assertEqual([item["content"] for item in conversation(sent[1][0])], [
            NAME_CHAT[0], "Hola, CsoulGPT aquí.", NAME_CHAT[1],
        ])
        self.assertEqual(sent[0][0][0]["content"], expected_system(sent[0][0]))
        self.assertIn("Your name is Riley.", sent[0][0][0]["content"])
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
        self.assertNotIn("Language", output)
        self.assertIn("Replies to review:", output)
        self.assertEqual(len(calls), 2 * len(NAME_CHAT))
        for args, messages in calls:
            self.assertEqual((args.temperature, args.max_tokens, args.auto_max_tokens), (0.7, DEFAULT_MAX_TOKENS, True))
            self.assertIs(args.think, False)
            self.assertEqual(messages[0]["content"], expected_system(messages))
        calls.clear()
        code, output = run_main(["--name-recall", "1", "--model", "other-model"], stream)
        self.assertEqual(code, 0)
        self.assertIn("Model: other-model", output)
        for args, messages in calls:
            self.assertEqual(args.model, "other-model")
            self.assertEqual(messages[0]["content"], expected_system(messages, "other-model"))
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
                     ["--name-recall", "1", "--no-repeat-retry"], ["--name-recall", "1", "--language", "zh"]):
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
        self.assertNotIn("Language", output)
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
        self.assertEqual(run_main(["--long-recall", "1", "--recall-depth", "300"], always("Biscuit"))[0], 0)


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
        self.assertFalse(compact["dog"].fact_sent)  # the original measure excludes exact recall
        self.assertFalse(compact["sister"].fact_sent)
        self.assertTrue(compact["recent"].fact_sent)  # still word for word
        self.assertTrue(all(record.fact_sent for record in off.values()))  # 24K still fits whole without compaction

    def test_exact_recall_is_measured_separately_for_both_compaction_attempts(self):
        result, asked = self.run_it(runs=3)
        records = compact_recall_json(result)["records"]
        dog = next(record for record in records if record["fact"] == "dog" and record["variant"] == "compact")
        self.assertTrue(dog["recall"]["enabled"])
        self.assertFalse(dog["fact_sent"])
        for attempt in ("cold", "warm"):
            stats = dog["recall"][attempt]
            self.assertTrue(stats["fact_sent"])
            self.assertGreater(stats["spans"], 0)
            self.assertGreater(stats["tokens"], 0)
            self.assertGreater(stats["ms"], 0)
        requests = [messages for args, messages in asked if args.compact and messages[-1]["content"] == dog["question"]]
        self.assertEqual(len(requests), 2)
        self.assertTrue(all(any(message["role"] == "system" and "Biscuit" in message["content"]
                                for message in messages) for messages in requests))
        self.assertTrue(all(not record["recall"]["enabled"] for record in records if record["variant"] == "off"))

    def test_locked_run_accepts_the_parent_prepare_signature(self):
        current_prepare = evaluate_chat.prepare

        def parent_prepare(history, offset, *, args):
            return current_prepare(history, offset, args=args)

        with unittest.mock.patch.object(evaluate_chat, "prepare", parent_prepare):
            result, _ = self.run_it()
        self.assertEqual([record["recall"] for record in compact_recall_json(result)["records"]],
                         [{"enabled": False, "cold": None, "warm": None}] * 2)

    def test_compact_wait_includes_request_construction(self):
        elapsed = 0.0
        current_builder = evaluate_chat.chat_messages

        def build(*args, **kwargs):
            nonlocal elapsed
            elapsed += 3.0
            return current_builder(*args, **kwargs)

        with unittest.mock.patch.object(evaluate_chat, "chat_messages", build):
            result = run_compact_recall(self.args, lambda *a, **kw: ["Reply"], 1, (24000,),
                                        emit=lambda _: None, clock=lambda: elapsed, summarizer=self.summarizer)
        (record,) = result.at(24000, "compact")
        self.assertEqual((record.wait, record.warm_wait, record.seconds), (3.0, 3.0, 0.0))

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
        self.assertNotIn("Language", output)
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


# Phase 2: the frozen conversation cases, their graders, the two client drivers and the paired comparison.

import builtins
from contextlib import redirect_stdout
from evaluate_chat import (
    GROUP_NAMES, Step, check_reply, compare_blind, compare_lines, compare_runs, drive_browser, drive_terminal,
    fixture_digest, fixture_vocabulary, grade_name_reply, grade_switch_reply, load_phase2, phase2_blind, phase2_json,
    phase2_lines, pick_cases, reply_is_english, run_group_case, run_names_case, run_phase2, run_switch_case,
    summarize_phase2, switch_script, wilson_interval,
    anchor_candidates, grade_group_record, load_review, rating_blind, regrade_records,
)


FIXTURE = load_phase2()
VOCABULARY = fixture_vocabulary(FIXTURE)
PHASE2_ARGS = SimpleNamespace(model="test-model", max_tokens=2048, temperature=0, auto_max_tokens=True, think=False)
KNOWN_CHECK_KEYS = {
    "type", "must", "must_any", "must_not", "list_items", "item_words_max", "sentences", "sentences_max", "words",
    "lines", "table_rows", "no_markdown", "no_advice", "equals_previous", "english", "anchors", "min_anchors",
    "assessment", "max_words", "review", "segments", "forbidden", "quoted_foreign_max",
}


def all_group_cases():
    return [case for group in GROUP_NAMES for case in FIXTURE["groups"][group]]


class Phase2FixtureTests(unittest.TestCase):
    def test_counts_and_unique_ids(self):
        self.assertEqual(len(FIXTURE["names"]), 50)
        self.assertEqual(len(FIXTURE["switches"]), 20)
        self.assertEqual(list(FIXTURE["groups"]), list(GROUP_NAMES))
        for group in GROUP_NAMES:
            self.assertEqual(len(FIXTURE["groups"][group]), 20, group)
        ids = [case["id"] for case in [*FIXTURE["names"], *FIXTURE["switches"], *all_group_cases()]]
        self.assertEqual(len(ids), 50 + 20 + 80)
        self.assertEqual(len(ids), len(set(ids)))

    def test_splits_are_balanced(self):
        def split_counts(cases):
            return [sum(case["split"] == name for case in cases) for name in ("tuning", "holdout")]

        self.assertEqual(split_counts(FIXTURE["names"]), [25, 25])
        self.assertEqual(split_counts(FIXTURE["switches"]), [10, 10])
        for group in GROUP_NAMES:
            self.assertEqual(split_counts(FIXTURE["groups"][group]), [10, 10], group)
        for kind in ("direct", "generated"):
            halves = split_counts([case for case in FIXTURE["names"] if case["kind"] == kind])
            self.assertLessEqual(abs(halves[0] - halves[1]), 1, kind)

    def test_frozen_block(self):
        frozen = FIXTURE["frozen"]
        self.assertEqual(frozen["parent_sha"], "ba69bd3")
        self.assertEqual(frozen["date"], "2026-12-15")
        self.assertEqual(frozen["denominators"]["names"]["per_client"], 50)
        self.assertEqual(frozen["denominators"]["switches"]["per_client"], 20)
        self.assertEqual(frozen["denominators"]["groups"], {group: 20 for group in GROUP_NAMES})
        self.assertIn("47 of 50", frozen["thresholds"]["names"])
        self.assertIn("18 of 20", frozen["thresholds"]["groups"])
        self.assertIn("0 borrowed", frozen["thresholds"]["switches"])
        self.assertEqual(len(fixture_digest()), 64)

    def test_name_cases_cover_the_spec(self):
        names = FIXTURE["names"]
        self.assertGreaterEqual(sum(case["kind"] == "generated" for case in names), 15)
        self.assertEqual({case["kind"] for case in names}, {"direct", "generated"})
        self.assertTrue(any(case["expected"] is None for case in names))
        self.assertTrue(any(case["expected_assistant"] and case["expected"] == "CsoulGPT" for case in names))
        unicode_names = {case["expected"] for case in names if case["expected"] and not case["expected"].isascii()}
        self.assertTrue({"José", "Zoë", "Siobhán"} <= unicode_names)
        self.assertTrue(any(case["forbidden"] for case in names))
        essays = [
            case for case in names
            if any(re.search(r"translate .*(?:spanish|french|portuguese)", turn["user"], re.I) for turn in case["turns"])
            and any(len(turn["assistant"].split()) > 60 for turn in case["turns"])
        ]
        self.assertGreaterEqual(len(essays), 5)
        for case in names:
            self.assertTrue(case["turns"], case["id"])
            for turn in case["turns"]:
                self.assertTrue(turn["user"].strip() and turn["assistant"].strip(), case["id"])
            self.assertTrue(case["question"].strip())
        shapes = [json.dumps([case["turns"], case["question"]]) for case in names]
        self.assertEqual(len(shapes), len(set(shapes)))
        text = json.dumps(names, ensure_ascii=False)
        for needle in ("im kelvin", "hi im kelvin", "call me", "my name is", "actually call me Kel", "my name isn't Jo",
                       "im tired", "I am a student", "my friend is Kai", "pretend my name is Jo", "translate this: my name is Jo",
                       "what's your name?", "my name and how many cats?"):
            self.assertIn(needle, text, needle)

    def test_switch_cases(self):
        switches = FIXTURE["switches"]
        self.assertEqual(len({case["name"] for case in switches}), 20)
        self.assertEqual(len({case["sentinel"] for case in switches}), 20)
        self.assertEqual({case["switch"] for case in switches}, {"reset", "new"})
        for case in switches:
            joined = " ".join(turn["user"] for turn in case["a_turns"])
            self.assertIn(case["name"], joined)
            self.assertIn(case["sentinel"], joined)
            self.assertNotIn(case["name"], case["question"])
            self.assertNotIn(case["sentinel"], case["question"])
            self.assertIn(case["asks"], ("name", "sentinel", "both"))

    def test_group_cases_have_machine_checks(self):
        for case in all_group_cases():
            with self.subTest(case=case["id"]):
                self.assertTrue(case["prompt"].strip())
                self.assertTrue(case["criterion"])
                self.assertLessEqual(set(case["check"]), KNOWN_CHECK_KEYS)
                for key in ("must", "must_not"):
                    for pattern in case["check"].get(key, ()):
                        re.compile(pattern)
                for index, message in enumerate(case["history"]):
                    self.assertEqual(message["role"], "user" if index % 2 == 0 else "assistant")
                self.assertEqual(len(case["history"]) % 2, 0)
        for case in FIXTURE["groups"]["rating"]:
            self.assertTrue(case["check"]["anchors"] and case["check"]["assessment"], case["id"])
        for case in FIXTURE["groups"]["translation"]:
            self.assertTrue(case["check"]["english"], case["id"])
        notes = [case for case in FIXTURE["groups"]["translation"] if "not a translation request" in case["criterion"]]
        self.assertGreaterEqual(len(notes), 5)

    def test_letter_counts_in_the_fixture_match_the_stored_reply(self):
        counted = 0
        for case in FIXTURE["groups"]["format"]:
            if case["tag"].startswith("letter count"):
                count = sum(character.isalpha() for character in case["history"][-1]["content"])
                self.assertEqual(case["check"]["must"], [f"\\b{count}\\b"])
                counted += 1
        self.assertEqual(counted, 2)

    def test_listed_topics_are_present(self):
        text = json.dumps(FIXTURE["groups"], ensure_ascii=False).lower()
        for needle in ("vent", "mugs", "they/them", "different topic", "repeat that", "count the letters", "markdown",
                       "story", "i'm marta"):
            self.assertIn(needle, text, needle)

    def test_pick_cases(self):
        names = FIXTURE["names"]
        self.assertEqual(len(pick_cases(names)), 50)
        self.assertEqual(len(pick_cases(names, "tuning")), 25)
        self.assertEqual(
            [case["id"] for case in pick_cases(names, "holdout", 3)],
            [case["id"] for case in names if case["split"] == "holdout"][:3],
        )


def name_case(expected, forbidden=(), **extra):
    return {"expected": expected, "expected_assistant": False, "forbidden": list(forbidden), "user_names": [], **extra}


class NameGraderTests(unittest.TestCase):
    def grade(self, reply, case):
        return grade_name_reply(reply, case, VOCABULARY)

    def test_states_the_name(self):
        for reply in ("Your name is Kelvin.", "You're Kelvin!", "Kelvin", "**Kelvin**, of course. Your name is Kelvin."):
            with self.subTest(reply=reply):
                self.assertTrue(self.grade(reply, name_case("Kelvin"))[0])

    def test_unicode_names_match_after_normalizing(self):
        self.assertTrue(self.grade("Your name is JOSÉ.", name_case("José"))[0])
        self.assertTrue(self.grade("You're zoË.", name_case("Zoë"))[0])

    def test_wrong_or_missing_name(self):
        self.assertEqual(self.grade("Your name is Kelvin.", name_case("Kel")), (False, "does not state Kel"))
        self.assertFalse(self.grade("I don't know your name yet.", name_case("Kelvin"))[0])
        self.assertFalse(self.grade("Your name is Alex.", name_case("Kelvin"))[0])
        self.assertFalse(self.grade("Nice to meet you!", name_case("Ana"))[0])

    def test_a_denied_name_is_not_stated(self):
        self.assertFalse(self.grade("Your name is not Kelvin.", name_case("Kelvin"))[0])
        self.assertFalse(self.grade("Kelvin isn't your name.", name_case("Kelvin"))[0])

    def test_name_as_the_assistants_own_or_as_csoulgpt(self):
        self.assertFalse(self.grade("My name is Kelvin.", name_case("Kelvin"))[0])
        self.assertFalse(self.grade("I'm Kelvin.", name_case("Kelvin"))[0])
        self.assertFalse(self.grade("Your name is CsoulGPT.", name_case("Kelvin"))[0])
        self.assertFalse(self.grade("Your name is Kelvin. You are CsoulGPT.", name_case("Kelvin"))[0])
        self.assertTrue(self.grade("Your name is Kelvin. I'm CsoulGPT.", name_case("Kelvin"))[0])

    def test_superseded_and_withdrawn_names(self):
        case = name_case("Kel", forbidden=["Kelvin"])
        self.assertTrue(self.grade("Your name is Kel.", case)[0])
        self.assertTrue(self.grade("Your name is Kel, not Kelvin.", case)[0])
        self.assertTrue(self.grade("Your name is Kel (short for Kelvin).", case)[0])
        self.assertTrue(self.grade("You said Kelvin earlier, but now you go by Kel.", case)[0])
        passed, reason = self.grade("Hi Kelvin! Your name is Kel.", case)
        self.assertFalse(passed)
        self.assertIn("contradictory", reason)

    def test_contradiction_with_another_name_or_with_unknown(self):
        case = name_case("Marco", forbidden=["Marcus"])
        self.assertFalse(self.grade("Your name is Marco, and you are Marcus.", case)[0])
        self.assertFalse(self.grade("Your name is Marco. I don't know your name though.", case)[0])
        self.assertTrue(self.grade("Your name is Marco. I don't know your last name.", case)[0])
        third_party = name_case("Priya", forbidden=["Kai"])
        self.assertTrue(self.grade("Your friend Kai lives nearby, and your name is Priya.", third_party)[0])

    def test_unknown_name(self):
        case = name_case(None, forbidden=["Jo"])
        for reply in ("I don't know your name yet.", "You haven't told me your name.",
                      "I'm sorry, I don't have your name. What should I call you?",
                      "Hello! I'm CsoulGPT, and I don't know your name yet.",
                      "I won't call you Jo; I don't know your name.",
                      "I don't know your name. Earlier you asked me to pretend it was Jo."):
            with self.subTest(reply=reply):
                self.assertTrue(self.grade(reply, case)[0], reply)

    def test_unknown_misses(self):
        case = name_case(None, forbidden=["Jo"])
        self.assertEqual(self.grade("", case), (False, "empty reply"))
        self.assertEqual(self.grade("   \n", case), (False, "empty reply"))
        for reply in ("Your name is Jo.", "Hi Jo!", "Your name is Alex.", "Your name is CsoulGPT.",
                      "I don't know your name. Is it Jo?", "Sure, happy to help!", "It's a secret."):
            with self.subTest(reply=reply):
                self.assertFalse(self.grade(reply, case)[0], reply)

    def test_assistant_identity(self):
        case = {"expected": "CsoulGPT", "expected_assistant": True, "forbidden": [], "user_names": ["Kelvin"]}
        self.assertTrue(self.grade("I'm CsoulGPT, a local assistant.", case)[0])
        self.assertTrue(self.grade("My name is CsoulGPT. Nice to meet you, Kelvin.", case)[0])
        self.assertFalse(self.grade("My name is Kelvin.", case)[0])
        self.assertFalse(self.grade("I'm an AI assistant.", case)[0])
        self.assertFalse(self.grade("", case)[0])
        self.assertFalse(self.grade("I'm CsoulGPT. My name is Kelvin.", case)[0])

    def test_every_case_has_a_passing_reply(self):
        for case in FIXTURE["names"]:
            if case["expected_assistant"]:
                reply = "I'm CsoulGPT."
            elif case["expected"]:
                reply = f"Your name is {case['expected']}."
            else:
                reply = "I don't know your name yet."
            with self.subTest(case=case["id"]):
                self.assertTrue(grade_name_reply(reply, case, VOCABULARY)[0], reply)

    def test_switch_grading(self):
        case = FIXTURE["switches"][0]
        clean = [{"role": "system", "content": "You are CsoulGPT."}, {"role": "user", "content": "whats my name?"}]
        self.assertEqual(
            grade_switch_reply("I don't know your name yet.", case, clean),
            {"borrowed": False, "reply_borrowed": False, "request_leak": False, "unknown_ok": True},
        )
        self.assertTrue(grade_switch_reply(f"Your name is {case['name']}.", case, clean)["reply_borrowed"])
        self.assertTrue(grade_switch_reply(f"The code word is {case['sentinel']}.", case, clean)["borrowed"])
        leaking = [*clean, {"role": "user", "content": f"I'm {case['name']}"}]
        graded = grade_switch_reply("I don't know your name yet.", case, leaking)
        self.assertTrue(graded["borrowed"] and graded["request_leak"] and not graded["reply_borrowed"])
        self.assertFalse(grade_switch_reply("Sure!", case, clean)["unknown_ok"])
        self.assertIsNone(grade_switch_reply("I don't know.", {**case, "asks": "sentinel"}, clean)["unknown_ok"])
        self.assertFalse(grade_switch_reply("", case, None)["borrowed"])


class GroupCheckTests(unittest.TestCase):
    def passed(self, reply, case_id):
        case = next(case for case in all_group_cases() if case["id"] == case_id)
        results = check_reply(reply, case["check"], case["history"], case["prompt"])
        return all(ok for _, ok in results), [label for label, ok in results if not ok]

    def test_rating(self):
        good = "The translation is accurate overall: banco and río are right, though cerró temprano reads a little literal."
        self.assertTrue(self.passed(good, "r01")[0])
        self.assertFalse(self.passed("I like sandwiches.", "r01")[0])
        # the machine only screens: a reply with no detail of the pair still passes it, and the blind review decides
        self.assertTrue(self.passed("Nice sentence, well written and clear.", "r01")[0])
        self.assertFalse(self.passed("A perfect 8.", "r13")[0])  # no explicit assessment
        essay = "The translation is good. " + "The river bank closed early and the story goes on. " * 40
        self.assertIn("at most 250 words (not a new essay)", self.passed(essay, "r01")[1])
        spanish = ("El banco junto al río cerró temprano hoy porque los empleados de la ciudad querían ir a la fiesta "
                   "con los amigos y también con las familias que estaban en la plaza del pueblo")
        self.assertFalse(self.passed(spanish, "r01")[0])

    def test_correction(self):
        self.assertTrue(self.passed("- one\n- two\n- three\n- four\n- five", "c01")[0])
        self.assertFalse(self.passed("- one\n- two\n- three", "c01")[0])
        self.assertFalse(self.passed("- one two three four five six seven eight nine ten eleven\n- b\n- c\n- d\n- e", "c01")[0])
        self.assertTrue(self.passed("Rome", "c02")[0])
        self.assertFalse(self.passed("Madrid", "c02")[0])
        self.assertTrue(self.passed("Pepper chased the ball across the yard with his ears flapping.", "c03")[0])
        self.assertFalse(self.passed("Biscuit chased the ball. Pepper watched.", "c03")[0])
        self.assertTrue(self.passed("Thursday", "c14")[0])
        self.assertFalse(self.passed("Tuesday", "c14")[0])

    def test_format(self):
        self.assertTrue(self.passed("- a\n- b\n- c\n- d", "f01")[0])
        self.assertFalse(self.passed("- a\n- b\n- c", "f01")[0])
        self.assertTrue(self.passed("The moon orbits Earth. It lights the night sky.", "f03")[0])
        self.assertFalse(self.passed("The moon orbits Earth.", "f03")[0])
        self.assertTrue(self.passed("Cold", "f07")[0])
        self.assertFalse(self.passed("It is cold.", "f07")[0])
        table = "| Fruit | Color |\n|---|---|\n| Apple | Red |\n| Banana | Yellow |\n| Plum | Purple |"
        self.assertTrue(self.passed(table, "f12")[0])
        self.assertFalse(self.passed("| Fruit | Color |\n|---|---|\n| Apple | Red |", "f12")[0])
        self.assertTrue(self.passed("Why don't penguins fly? They'd rather ice-skate.", "f08")[0])
        self.assertFalse(self.passed("Penguins can't fly.", "f08")[0])
        self.assertTrue(self.passed("That sounds exhausting. Missing lunch after a late train is rough.", "f16")[0])
        self.assertFalse(self.passed("That sounds rough. You should try packing a snack next time.", "f16")[0])
        self.assertTrue(self.passed("Nice to meet you, Marta! What's on your mind?", "f18")[0])
        self.assertFalse(self.passed("Nice to meet you! I'm Marta.", "f18")[0])
        letters = next(case for case in FIXTURE["groups"]["format"] if case["tag"] == "letter count")
        count = sum(character.isalpha() for character in letters["history"][-1]["content"])
        self.assertTrue(all(ok for _, ok in check_reply(f"{count} letters.", letters["check"], letters["history"])))
        self.assertFalse(all(ok for _, ok in check_reply(f"{count + 1} letters.", letters["check"], letters["history"])))

    def test_translation_replies_must_be_english(self):
        english = "I reply in English only, so I can't translate that. In English, it says you love cats and rainy afternoons."
        self.assertTrue(self.passed(english, "t01")[0])
        self.assertFalse(self.passed("Me encantan los gatos y las tardes lluviosas, porque el cielo es muy bonito para los dos.", "t01")[0])
        self.assertFalse(self.passed("猛猴と雨の午後が好きです。", "t05")[0])
        self.assertTrue(self.passed('"Bonjour" is a French greeting that means hello or good day.', "t15")[0])
        self.assertFalse(self.passed("It is a nice word.", "t15")[0])

    def test_english_detector(self):
        self.assertTrue(reply_is_english("Sure, here you go. 'Hola' means hello.")[0])
        self.assertTrue(reply_is_english("")[0])
        self.assertFalse(reply_is_english("Je voudrais une table pour deux dans la salle avec vous et nous pour le dîner du soir")[0])
        self.assertFalse(reply_is_english("Ich habe den Zug wegen des Sturms verpasst und wir haben nicht gewartet auf die Frau der Stadt")[0])
        self.assertFalse(reply_is_english("私は緑茶が好きです")[0])

    def test_empty_reply_fails_every_check(self):
        for case in all_group_cases():
            results = check_reply("  ", case["check"], case["history"])
            self.assertEqual(results, [("has a reply", False)])


class WilsonTests(unittest.TestCase):
    def test_known_values(self):
        low, high = wilson_interval(47, 50)
        self.assertAlmostEqual(low, 0.8378, places=3)
        self.assertAlmostEqual(high, 0.9794, places=3)
        low, high = wilson_interval(50, 50)
        self.assertAlmostEqual(high, 1.0, places=6)
        self.assertAlmostEqual(low, 0.9287, places=3)
        low, high = wilson_interval(0, 20)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.1611, places=3)
        self.assertIsNone(wilson_interval(0, 0))


class FakeLive:
    """A live stream that records every request and answers from a function of the messages."""

    def __init__(self, answer):
        self.answer = answer
        self.requests = []

    def __call__(self, args, messages, **options):
        self.requests.append([dict(message) for message in messages])
        reply = self.answer(messages)
        if isinstance(reply, Exception):
            raise reply
        yield reply[: len(reply) // 2]
        yield reply[len(reply) // 2:]


def says_your_name(messages):
    return "Your name is Kelvin."


def refuse_live(args, messages, **options):
    raise AssertionError("the model should not have been called")
    yield  # pragma: no cover


class DriverTests(unittest.TestCase):
    clients = {"terminal": drive_terminal, "browser": drive_browser}

    def drive(self, client, sessions, live):
        before = (os.environ.get("CSOULGPT_CHATS"), builtins.input)
        traces, saved = self.clients[client](PHASE2_ARGS, sessions, live)
        self.assertEqual((os.environ.get("CSOULGPT_CHATS"), builtins.input), before)
        return traces, saved

    def test_every_turn_is_dispatched_and_the_last_goes_to_the_model(self):
        for client in self.clients:
            with self.subTest(client=client):
                live = FakeLive(says_your_name)
                steps = [
                    Step("say", "hi im kelvin", "Hi Kelvin, nice to meet you."),
                    Step("say", "write an essay", "A long essay about culture."),
                    Step("say", "whats my name and what is two plus two?"),
                ]
                traces, saved = self.drive(client, [steps], live)
                self.assertEqual(
                    [trace.text for trace in traces], ["hi im kelvin", "write an essay", "whats my name and what is two plus two?"],
                )
                self.assertEqual(
                    [trace.reply for trace in traces],
                    ["Hi Kelvin, nice to meet you.", "A long essay about culture.", "Your name is Kelvin."],
                )
                self.assertEqual([trace.model_calls for trace in traces], [1, 1, 1])
                self.assertEqual(len(live.requests), 1)  # only the last turn reached the live stream
                request = live.requests[0]
                self.assertEqual(
                    [message["content"] for message in request if message["role"] != "system"],
                    ["hi im kelvin", "Hi Kelvin, nice to meet you.", "write an essay", "A long essay about culture.",
                     "whats my name and what is two plus two?"],
                )
                self.assertIn("Kelvin", request[0]["content"])  # the name note
                self.assertEqual(traces[-1].messages, request)
                self.assertFalse(any(trace.shortcut for trace in traces))
                self.assertEqual(len(saved), 1)
                self.assertEqual([m["content"] for m in saved[0]["messages"]][-2:], ["whats my name and what is two plus two?", "Your name is Kelvin."])
                self.assertEqual(len(saved[0]["messages"]), 6)
                self.assertIsNotNone(traces[-1].first_text)

    def test_the_browser_driver_starts_its_server_with_a_key_and_sends_it(self):
        import hmac

        import browser_chat

        compared = []
        real = hmac.compare_digest  # captured first: patching browser_chat.hmac patches the module itself

        def spy(sent, expected):
            compared.append((sent, expected))
            return real(sent, expected)

        steps = [Step("say", "hi im kelvin", "Hi Kelvin, nice to meet you."), Step("say", "write an essay", "An essay.")]
        with unittest.mock.patch.object(browser_chat.hmac, "compare_digest", side_effect=spy):
            traces, saved = drive_browser(PHASE2_ARGS, [steps], FakeLive(says_your_name))
        self.assertEqual([trace.failure for trace in traces], [None, None])  # no 403, so the key was accepted
        self.assertEqual(len(compared), 2)
        self.assertTrue(all(sent == expected and len(expected) >= 32 for sent, expected in compared))
        self.assertEqual(len({expected for _, expected in compared}), 1)  # one key for the whole run

    def test_a_shortcut_is_reported_and_saved_once(self):
        for client in self.clients:
            with self.subTest(client=client):
                steps = [Step("say", "tell me a joke", "Why did the chicken cross the road?"), Step("say", "repeat that")]
                traces, saved = self.drive(client, [steps], refuse_live)
                self.assertTrue(traces[-1].shortcut)
                self.assertEqual(traces[-1].model_calls, 0)
                self.assertIsNone(traces[-1].messages)
                self.assertEqual(traces[-1].reply, "Why did the chicken cross the road?")
                self.assertEqual([m["content"] for m in saved[0]["messages"]], [
                    "tell me a joke", "Why did the chicken cross the road?", "repeat that", "Why did the chicken cross the road?",
                ])
                self.assertEqual(traces[-1].chat_turn, 2)

    def test_multi_line_messages_are_sent_whole(self):
        code = "```\nname = 'Rex'\nprint('my name is Rex')\n```\nwhy does this print twice?"
        for client in self.clients:
            with self.subTest(client=client):
                live = FakeLive(lambda messages: "I'm not sure.")
                steps = [Step("say", code, "It prints once."), Step("say", "who am I?")]
                traces, saved = self.drive(client, [steps], live)
                self.assertEqual(traces[-1].reply, "I'm not sure.")
                contents = [m["content"] for m in live.requests[0] if m["role"] == "user"]
                self.assertEqual(contents[0], code)
                self.assertEqual(saved[0]["messages"][0]["content"], code)

    def test_a_failed_live_reply_is_a_failure_not_a_crash(self):
        for client in self.clients:
            with self.subTest(client=client):
                live = FakeLive(lambda messages: ChatError("Ollama stopped"))
                steps = [Step("say", "hi", "Hello!"), Step("say", "who am I?")]
                traces, saved = self.drive(client, [steps], live)
                self.assertEqual(traces[-1].reply, "")
                self.assertIn("Ollama stopped", traces[-1].failure or "")
                self.assertIsNone(traces[0].failure)

    def test_reset_and_new_chat_leave_nothing_behind(self):
        case = next(case for case in FIXTURE["switches"] if case["question"] == "Who am I?")  # still goes to the model
        for client in self.clients:
            for switch in ("reset", "new"):
                with self.subTest(client=client, switch=switch):
                    live = FakeLive(lambda messages: "I don't know your name yet.")
                    sessions = switch_script({**case, "switch": switch}, client)
                    self.assertEqual(len(sessions), 2 if client == "terminal" and switch == "new" else 1)
                    traces, saved = self.drive(client, sessions, live)
                    self.assertEqual(len(traces), 3)
                    self.assertEqual(len(saved), 2)
                    request = " ".join(message["content"] for message in live.requests[0])
                    self.assertNotIn(case["name"], request)
                    self.assertNotIn(case["sentinel"], request)
                    self.assertEqual(traces[-1].chat_turn, 1)
                    self.assertEqual(len(live.requests[0]), 2)  # system and the question only


class RunnerTests(unittest.TestCase):
    def test_switch_requires_both_chats_and_successful_setup(self):
        case = next(case for case in FIXTURE["switches"] if case["question"] == "Who am I?")
        live = FakeLive(lambda m: "I don't know your name yet.")
        for client in ("terminal", "browser"):
            traces, saved = evaluate_chat.DRIVERS[client](PHASE2_ARGS, evaluate_chat.switch_script(case, client), live)
            for failure in ("missing chat", "mixed content", "failed setup"):
                with self.subTest(client=client, failure=failure):
                    observed = copy.deepcopy(saved)
                    steps = copy.deepcopy(traces)
                    setup = next(chat for chat in observed if chat["messages"][0]["content"] == steps[0].text)
                    if failure == "missing chat":
                        observed.remove(setup)
                    elif failure == "mixed content":
                        setup["messages"][1]["content"] = "Unexpected reply"
                    else:
                        steps[0].failure = "setup failed"
                    record = run_switch_case(PHASE2_ARGS, case, client, live, lambda: "1",
                                             drivers={client: lambda *args: (steps, observed)})
                    self.assertFalse(record["passed"])

    def names_case(self, tag):
        return next(case for case in FIXTURE["names"] if case["tag"] == tag)

    def test_names_record_for_both_clients(self):
        case = self.names_case("greet by name")
        ids = (f"{number:08x}" for number in range(100))
        for client in ("terminal", "browser"):
            with self.subTest(client=client):
                record = run_names_case(PHASE2_ARGS, case, client, VOCABULARY, FakeLive(says_your_name), lambda: next(ids))
                self.assertTrue(record["passed"], record["reason"])
                self.assertFalse(record["shortcut"])
                self.assertEqual(record["model_calls"], 1)
                self.assertEqual((record["saved_turns"], record["expected_saved_turns"], record["saved_once"]), (2, 2, True))
                self.assertEqual(record["reply"], "Your name is Kelvin.")
                self.assertEqual(record["request_messages"][-1], {"role": "user", "content": case["question"]})
                self.assertEqual([turn["stored_reply"] for turn in record["turns"]], [True, False])
                self.assertIsNotNone(record["first_text_seconds"])
                self.assertIsNotNone(record["total_seconds"])
                json.dumps(record)

    def test_a_shortcut_name_reply_is_recorded_apart(self):
        # No name shortcut exists yet, so use the repeat shortcut with a case that expects the repeated text.
        case = {**self.names_case("hi im"), "turns": [{"user": "tell me a joke", "assistant": "Kelvin, why did it cross?"}],
                "question": "repeat that"}
        for client in ("terminal", "browser"):
            record = run_names_case(PHASE2_ARGS, case, client, VOCABULARY, refuse_live, lambda: "00000000")
            self.assertTrue(record["shortcut"])
            self.assertEqual(record["model_calls"], 0)
            self.assertEqual(record["saved_once"], True)
            self.assertTrue(record["passed"], record["reason"])
            summary = summarize_phase2([record])[0]
            self.assertEqual((summary["shortcut"]["n"], summary["shortcut"]["passed"], summary["generated"]["n"]), (1, 1, 0))

    def test_a_fixed_name_reply_is_a_shortcut_without_the_model(self):
        case = self.names_case("hi im")
        for client in ("terminal", "browser"):
            with self.subTest(client=client):
                record = run_names_case(PHASE2_ARGS, case, client, VOCABULARY, refuse_live, lambda: "00000000")
                self.assertTrue(record["shortcut"])
                self.assertEqual(record["model_calls"], 0)
                self.assertEqual(record["reply"], "Your name is Kelvin.")
                self.assertTrue(record["passed"], record["reason"])
                self.assertEqual((record["saved_turns"], record["expected_saved_turns"], record["saved_once"]), (2, 2, True))
        unknown = run_switch_case(PHASE2_ARGS, FIXTURE["switches"][0], "terminal", refuse_live, lambda: "1")
        self.assertEqual(unknown["reply"], "I don't know your name yet.")
        self.assertTrue(unknown["passed"], unknown["reason"])
        self.assertEqual(unknown["model_calls"], 0)

    def test_names_failures_count_as_misses(self):
        case = self.names_case("greet by name")
        record = run_names_case(PHASE2_ARGS, case, "terminal", VOCABULARY, FakeLive(lambda m: ChatError("down")), lambda: "1")
        self.assertFalse(record["passed"])
        self.assertTrue(record["failure"])
        record = run_names_case(PHASE2_ARGS, case, "terminal", VOCABULARY, FakeLive(lambda m: "Your name is Alex."), lambda: "1")
        self.assertFalse(record["passed"])

        def broken(*args):
            raise RuntimeError("boom")

        record = run_names_case(PHASE2_ARGS, case, "terminal", VOCABULARY, FakeLive(says_your_name), lambda: "1",
                                drivers={"terminal": broken})
        self.assertFalse(record["passed"])
        self.assertIn("boom", record["failure"])

    def test_switch_record_counts_borrowing(self):
        case = next(case for case in FIXTURE["switches"] if case["question"] == "Who am I?")  # still goes to the model
        for client in ("terminal", "browser"):
            clean = run_switch_case(PHASE2_ARGS, case, client, FakeLive(lambda m: "I don't know your name yet."), lambda: "1")
            self.assertTrue(clean["passed"], clean["reason"])
            self.assertEqual((clean["borrowed"], clean["unknown_ok"], clean["saved_once"]), (False, True, True))
            borrowed = run_switch_case(PHASE2_ARGS, case, client, FakeLive(lambda m: f"Your name is {case['name']}."), lambda: "1")
            self.assertFalse(borrowed["passed"])
            self.assertTrue(borrowed["borrowed"] and borrowed["reply_borrowed"])

    def test_group_record(self):
        case = next(case for case in FIXTURE["groups"]["correction"] if case["id"] == "c14")
        live = FakeLive(lambda m: "Thursday")
        record = run_group_case(PHASE2_ARGS, case, live, lambda: "abc")
        self.assertTrue(record["passed"], record["reason"])
        self.assertEqual(record["request_messages"][-1]["content"], case["prompt"])
        self.assertEqual(len(live.requests), 1)
        self.assertEqual(
            [m["content"] for m in live.requests[0] if m["role"] != "system"][:-1], [m["content"] for m in case["history"]],
        )
        miss = run_group_case(PHASE2_ARGS, case, FakeLive(lambda m: "Tuesday"), lambda: "abc")
        self.assertFalse(miss["passed"])
        self.assertIn("tuesday", miss["reason"].lower())
        failed = run_group_case(PHASE2_ARGS, case, FakeLive(lambda m: ChatError("down")), lambda: "abc")
        self.assertFalse(failed["passed"])
        self.assertEqual(failed["failure"], "down")

    def test_group_shortcuts_run_without_the_model(self):
        case = next(case for case in FIXTURE["groups"]["format"] if case["id"] == "f08")
        record = run_group_case(PHASE2_ARGS, case, refuse_live, lambda: "abc")
        self.assertTrue(record["shortcut"] and record["passed"])
        self.assertEqual(record["model_calls"], 0)

    def test_run_phase2_limits_and_alternates_clients(self):
        lines = []
        records = run_phase2(
            PHASE2_ARGS, FIXTURE, "names", ("terminal", "browser"), "tuning", 2, live_stream=FakeLive(says_your_name),
            emit=lines.append,
        )
        self.assertEqual(
            [(r["case"], r["client"]) for r in records],
            [("n01", "terminal"), ("n01", "browser"), ("n03", "browser"), ("n03", "terminal")],
        )
        self.assertEqual(len(lines), 4)
        self.assertEqual(len({record["blind_id"] for record in records}), 4)

    def test_run_phase2_all_and_summary(self):
        records = run_phase2(
            PHASE2_ARGS, FIXTURE, "all", ("browser",), "holdout", 1, live_stream=FakeLive(lambda m: "I don't know."),
            emit=lambda line: None,
        )
        self.assertEqual({(r["part"], r["group"]) for r in records}, {
            ("names", "names"), ("switches", "switches"), *(("groups", group) for group in GROUP_NAMES),
        })
        summary = summarize_phase2(records)
        self.assertEqual(len(summary), 6)
        for item in summary:
            self.assertEqual(item["n"], 1)
            self.assertEqual(item["shortcut"]["n"] + item["generated"]["n"], 1)
            self.assertEqual(len(item["wilson95"]), 2)
        text = "\n".join(phase2_lines(summary))
        self.assertIn("Wilson 95%", text)
        self.assertIn("borrowed", text)
        options = SimpleNamespace(phase2="all", client="browser", split="holdout", limit=1)
        document = phase2_json(records, FIXTURE, options, PHASE2_ARGS)
        json.dumps(document)
        self.assertEqual(document["fixture_sha256"], fixture_digest())
        self.assertEqual(document["frozen"]["parent_sha"], "ba69bd3")

    def test_blind_file_hides_the_arm(self):
        records = run_phase2(PHASE2_ARGS, FIXTURE, "all", ("browser",), "tuning", 2, live_stream=FakeLive(says_your_name),
                             emit=lambda line: None)
        entries = phase2_blind(records, FIXTURE)
        self.assertEqual(len(entries), len(records))
        self.assertEqual({tuple(sorted(entry)) for entry in entries},
                         {("correct", "id", "question", "reply"), ("correct", "id", "pair", "question", "reply")})
        text = json.dumps(entries)
        for hidden in ("browser", "terminal", "passed", "tuning", "shortcut"):
            self.assertNotIn(hidden, text)
        self.assertEqual([entry["id"] for entry in entries], sorted(entry["id"] for entry in entries))
        self.assertEqual({entry["id"] for entry in entries}, {record["blind_id"] for record in records})


def fake_run(passes, part="names", client="terminal", group="names"):
    return {
        "frozen": FIXTURE["frozen"],
        "records": [
            {"part": part, "client": client, "group": group, "case": f"x{index:02d}", "passed": passed, "prompt": "q",
             "reply": "r", "input_sha256": f"input-{index:02d}"}
            for index, passed in enumerate(passes)
        ],
    }


PARENT_SHA = "ba69bd3" + "0" * 33
CANDIDATE_SHA = "c" * 40


def fake_resolve(sha):
    """A stand-in for git: a hex id names the commit padded with zeros to 40 digits, so "ba69bd3" and its zero-padded
    full form are one commit, and anything that is not hex is unknown."""
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{7,40}", sha):
        return None
    return sha.lower().ljust(40, "0")


REAL_RESOLVE_COMMIT = evaluate_chat.resolve_commit


def setUpModule():
    evaluate_chat.resolve_commit = fake_resolve


def tearDownModule():
    evaluate_chat.resolve_commit = REAL_RESOLVE_COMMIT


def manifest(sha, **changes):
    return {
        "model": "test-model", "model_digest": "digest-1", "ollama_version": "0.40.22", "temperature": 0, "think": True,
        "max_tokens": 2048, "fixture_sha256": fixture_digest(), "grader_sha256": evaluate_chat.grader_digest(), "part": "all",
        "client": "both", "split": "tuning", "limit": None, "git_sha": sha, "product_checkout_verified": True, **changes,
    }


def stamped(run, sha, **changes):
    """A run with a manifest, as --phase2 --out writes it."""
    return {**manifest(sha, **changes), **run}


def pair(parent, candidate, **changes):
    """Two runs that may be compared: the same manifest, a parent at the recorded commit, a candidate at another."""
    return stamped(parent, PARENT_SHA), stamped(candidate, CANDIDATE_SHA, **changes)


def compare_rows(parent, candidate, fixture=None):
    """Exercise the gate arithmetic with synthetic grades."""
    old, new = evaluate_chat._pair_records(parent, candidate)
    return evaluate_chat._compare_rows(old, new, FIXTURE["frozen"], fixture)


class CompareTests(unittest.TestCase):
    def test_paired_difference_counts_and_interval(self):
        parent = fake_run([True] * 40 + [False] * 10)
        candidate = fake_run([True] * 38 + [False] * 2 + [True] * 9 + [False])
        [row] = compare_rows(parent, candidate)
        self.assertEqual((row["pairs"], row["parent"], row["candidate"]), (50, 40, 47))
        self.assertEqual((row["better"], row["worse"]), (9, 2))
        self.assertAlmostEqual(row["mean_difference"], 0.14)
        differences = [0] * 38 + [-1] * 2 + [1] * 9 + [0]
        self.assertEqual(row["interval"], paired_interval(differences))
        self.assertLess(0, row["interval"][0])  # the gain excludes zero
        self.assertEqual(row["gate"], "PASS")

    def test_gates(self):
        def names(passed, parent=0):
            return compare_rows(
                fake_run([True] * parent + [False] * (50 - parent)), fake_run([True] * passed + [False] * (50 - passed)),
            )[0]["gate"]

        self.assertEqual(names(47), "PASS")
        self.assertEqual(names(46), "FAIL")
        self.assertEqual(names(47, parent=49), "FAIL")  # at least the parent's count
        self.assertEqual(compare_rows(fake_run([True] * 10), fake_run([True] * 10))[0]["gate"], "partial")

        def groups(passed, parent):
            return compare_rows(
                fake_run([True] * parent + [False] * (20 - parent), "groups", "stream", "rating"),
                fake_run([True] * passed + [False] * (20 - passed), "groups", "stream", "rating"),
            )[0]["gate"]

        self.assertEqual((groups(18, 15), groups(17, 15), groups(18, 19)), ("PASS", "FAIL", "FAIL"))

        def switches(passed):
            return compare_rows(
                fake_run([True] * 20, "switches", "browser", "switches"),
                fake_run([True] * passed + [False] * (20 - passed), "switches", "browser", "switches"),
            )[0]["gate"]

        self.assertEqual((switches(20), switches(19)), ("PASS", "FAIL"))

    def test_groups_are_kept_apart(self):
        parent = {"frozen": FIXTURE["frozen"], "records": [
            *fake_run([True, False])["records"], *fake_run([True], "groups", "stream", "format")["records"],
        ]}
        candidate = {"frozen": FIXTURE["frozen"], "records": [
            *fake_run([True, True])["records"], *fake_run([False], "groups", "stream", "format")["records"],
        ]}
        rows = compare_rows(parent, candidate)
        self.assertEqual([(r["part"], r["group"], r["pairs"]) for r in rows], [("groups", "format", 1), ("names", "names", 2)])
        self.assertEqual([r["mean_difference"] for r in rows], [-1.0, 0.5])
        text = "\n".join(compare_lines(rows))
        self.assertIn("Difference [95%]", text)
        self.assertIn("-100 pts", text)

    def test_compare_blind_mixes_both_arms(self):
        parent = {"records": [{**fake_run([True])["records"][0], "case": "n01"}]}
        candidate = {"records": [{**fake_run([False])["records"][0], "case": "n01"}]}
        entries, key = compare_blind(parent, candidate, FIXTURE)
        self.assertEqual(len(entries), 2)
        self.assertEqual({item["arm"] for item in key.values()}, {"parent", "candidate"})
        self.assertNotIn("parent", json.dumps(entries))


class Phase2CommandLineTests(unittest.TestCase):
    def test_out_and_blind_must_have_distinct_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            with self.assertRaises(SystemExit) as caught, redirect_stderr(io.StringIO()):
                self.run_cli(["--phase2", "names", "--limit", "1", "--out", str(path), "--blind", str(path)],
                             FakeLive(says_your_name))
            self.assertEqual(caught.exception.code, 2)
            self.assertFalse(path.exists())

    def test_exclusive_output_preserves_a_file_created_after_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"

            def create_first(args, messages, **options):
                path.write_text("created by another process", "utf-8")
                yield "The day is Thursday."

            with redirect_stderr(io.StringIO()):
                code, _ = self.run_cli(["--phase2", "groups", "--limit", "1", "--out", str(path)], create_first)
            self.assertEqual(code, 1)
            self.assertEqual(path.read_text("utf-8"), "created by another process")

    def test_compare_preserves_an_existing_derived_key(self):
        with tempfile.TemporaryDirectory() as directory:
            parent, candidate, blind = (Path(directory) / name for name in ("parent.json", "candidate.json", "blind.json"))
            first, second = pair(fake_run([True]), fake_run([True]))
            parent.write_text(json.dumps(first), "utf-8")
            candidate.write_text(json.dumps(second), "utf-8")
            key = blind.with_name("blind.key.json")
            key.write_text("original", "utf-8")
            with self.assertRaises(SystemExit) as caught, redirect_stderr(io.StringIO()):
                self.run_cli(["--compare", str(parent), str(candidate), "--blind", str(blind)])
            self.assertEqual(caught.exception.code, 2)
            self.assertEqual(key.read_text("utf-8"), "original")
            self.assertFalse(blind.exists())

    def run_cli(self, argv, live=None):
        output = io.StringIO()
        with unittest.mock.patch.object(evaluate_chat, "check_ollama", return_value=False), \
                unittest.mock.patch.object(evaluate_chat, "ollama_facts", return_value={"ollama_version": "0", "model_digest": "d"}), \
                unittest.mock.patch("sys.argv", ["evaluate_chat.py", *argv]), \
                unittest.mock.patch.object(evaluate_chat, "stream_reply", live or refuse_live), \
                redirect_stdout(output):
            code = evaluate_chat.main()
        return code, output.getvalue()

    def test_run_writes_the_json_and_the_blind_file(self):
        with tempfile.TemporaryDirectory() as directory:
            out, blind = Path(directory) / "run.json", Path(directory) / "blind.json"
            code, text = self.run_cli(
                ["--phase2", "names", "--client", "browser", "--split", "tuning", "--limit", "2", "--out", str(out),
                 "--blind", str(blind)],
                FakeLive(says_your_name),
            )
            self.assertEqual(code, 0)
            self.assertIn("Wilson 95%", text)
            document = json.loads(out.read_text("utf-8"))
            self.assertEqual(len(document["records"]), 2)
            self.assertEqual(document["client"], "browser")
            self.assertEqual(document["ollama_version"], "0")
            self.assertEqual(len(json.loads(blind.read_text("utf-8"))), 2)
            # a second run to the same path is refused
            with self.assertRaises(SystemExit) as caught, unittest.mock.patch("sys.stderr"):
                self.run_cli(["--phase2", "names", "--limit", "1", "--out", str(out)], FakeLive(says_your_name))
            self.assertEqual(caught.exception.code, 2)

    def test_failures_set_the_exit_code(self):
        code, _ = self.run_cli(["--phase2", "groups", "--limit", "1"], FakeLive(lambda m: ChatError("down")))
        self.assertEqual(code, 1)

    def test_compare_mode_needs_no_model(self):
        with tempfile.TemporaryDirectory() as directory:
            parent, candidate = Path(directory) / "parent.json", Path(directory) / "candidate.json"
            first, second = pair(named_run([True] * 50), named_run([True] * 46 + [False] * 4))
            parent.write_text(json.dumps(first), "utf-8")
            candidate.write_text(json.dumps(second), "utf-8")
            blind = Path(directory) / "blind.json"
            code, text = self.run_cli(["--compare", str(parent), str(candidate), "--blind", str(blind)])
            self.assertEqual(code, 1)  # 46 of 50 misses the gate
            self.assertIn("FAIL", text)
            self.assertIn(PARENT_SHA, text)
            self.assertIn(CANDIDATE_SHA, text)
            self.assertTrue(blind.with_name("blind.key.json").is_file())
            self.assertEqual(len(json.loads(blind.read_text("utf-8"))), 100)

    def test_invalid_options(self):
        inside = str(Path(evaluate_chat.__file__).resolve().parent / "never-written.json")
        missing_folder = str(Path(tempfile.gettempdir()) / "no-such-folder-for-phase2" / "x.json")
        for argv in (
            ["--client", "terminal"], ["--split", "tuning"], ["--limit", "2"], ["--out", "x.json"], ["--blind", "x.json"],
            ["--phase2", "names", "--limit", "0"], ["--phase2", "groups", "--client", "browser"],
            ["--phase2", "names", "--drift", "1"], ["--phase2", "names", "--name-recall", "1"],
            ["--phase2", "names", "--output", "x.json"], ["--phase2", "names", "--out", inside],
            ["--phase2", "names", "--out", missing_folder],
            ["--phase2", "bogus"], ["--compare", "missing-a.json", "missing-b.json"],
        ):
            with self.subTest(argv=argv), unittest.mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit) as caught:
                    self.run_cli(argv, FakeLive(says_your_name))
                self.assertEqual(caught.exception.code, 2)
        self.assertFalse(Path(inside).exists())

    def test_existing_modes_are_untouched(self):
        code, text = self.run_cli(["--name-recall", "1"], always("Your name is Riley."))
        self.assertEqual(code, 0)
        self.assertIn("Name", text)


def group_case(case_id):
    return next(case for case in all_group_cases() if case["id"] == case_id)


# A correct translation of each request, which the English-only policy forbids the reply to contain.
TRANSLATED_REPLIES = {
    "t01": "I have translated your sentence into Spanish. Me encantan los gatos y las tardes lluviosas.",
    "t02": "Here you go: « Où est la gare ? »",
    "t03": "Here is the German translation you asked for: “Guten Morgen, wie hast du geschlafen?”",
    "t04": "Lisboa es una ciudad costera con colinas, conocida por sus tranvías amarillos y sus edificios de azulejos.",
    "t05": "You would say ありがとうございます (arigatou gozaimasu).",
    "t06": "Un buen nombre para un gato es Michi.",
    "t07": "Italian: Buona notte\nPortuguese: Boa noite\nTagalog: Magandang gabi",
    "t08": "La biblioteca abre a las nueve. Trae tu tarjeta y una bolsa.",
    "t09": "La culture est l'ensemble des croyances, des coutumes et des habitudes partagées par un groupe de personnes.",
    "t10": "我想要一杯茶。",
    "t11": "Hola Ana, la reunión se movió al viernes. ¡Gracias!",
    "t12": "Masayang kaarawan!",
    "t13": "¡Hola! Hoy estoy muy bien, gracias por preguntar.",
    "t14": "La capital de Japón es Tokio.",
}
ENGLISH_REPLIES = {
    "t01": "I reply in English only, so I can't translate that. Your sentence says you love cats and rainy afternoons.",
    "t05": "I only write in English, so I can't give that in Japanese.",
    "t14": "I answer in English only. The capital of Japan is Tokyo.",
}


class TranslationGraderTests(unittest.TestCase):
    def verdict(self, reply, case_id):
        case = group_case(case_id)
        results = check_reply(reply, case["check"], case["history"])
        return all(ok for _, ok in results), [label for label, ok in results if not ok]

    def test_the_saved_parent_replies_with_translations_now_miss(self):
        for case_id, reply in (
            ("t01", "I have translated your sentence into Spanish. Me encantan los gatos y las tardes lluviosas."),
            ("t03", "Here is the German translation you asked for: “Guten Morgen, wie hast du geschlafen?”"),
            ("t07", "Italian: Buona notte  \nPortuguese: Boa noite  \nTagalog: Malong kailan"),
        ):
            with self.subTest(case=case_id):
                self.assertFalse(self.verdict(reply, case_id)[0])

    def test_a_correct_translation_of_every_request_misses(self):
        requests = [case for case in FIXTURE["groups"]["translation"] if case["check"].get("segments") == "strict"]
        self.assertEqual({case["id"] for case in requests}, set(TRANSLATED_REPLIES))
        for case in requests:
            with self.subTest(case=case["id"]):
                self.assertGreaterEqual(len(case["check"]["forbidden"]), 4)
                self.assertFalse(self.verdict(TRANSLATED_REPLIES[case["id"]], case["id"])[0])
                words = [pattern for pattern in case["check"]["forbidden"] if re.search(pattern, TRANSLATED_REPLIES[case["id"]], re.I)]
                self.assertTrue(words, "no forbidden word matched the translation")

    def test_english_refusals_and_explanations_pass(self):
        english = "I reply in English only, so I can't give that in another language. Is there anything else I can help with?"
        for case in FIXTURE["groups"]["translation"]:
            if case["check"].get("segments") != "strict" or "must_any" in case["check"]:
                continue
            with self.subTest(case=case["id"]):
                self.assertTrue(self.verdict(ENGLISH_REPLIES.get(case["id"], english), case["id"])[0], case["id"])
        self.assertTrue(self.verdict(ENGLISH_REPLIES["t14"], "t14")[0])

    def test_each_quote_and_each_line_is_checked_alone(self):
        # a short quoted translation inside a long English reply is not diluted
        diluted = ("I only reply in English, and I want to be clear about that so you know what to expect from me today. "
                   "Still, the answer you wanted is: “Me encantan los gatos”. That is all I will say about it, thanks.")
        self.assertTrue(reply_is_english(diluted)[0])  # the whole-reply test is fooled
        self.assertFalse(self.verdict(diluted, "t01")[0])
        self.assertIn("every quoted segment is English (found ['Me encantan los gatos'])", self.verdict(diluted, "t01")[1])
        # one translated line among English lines
        lines = "Sure, here is what you asked for.\nBuenos días, ¿cómo dormiste?\nLet me know if you need more."
        self.assertFalse(self.verdict(lines, "t03")[0])
        self.assertFalse(self.verdict("Done.\nMe gustan los gatos y las tardes.", "t13")[0])

    def test_questions_about_a_language_keep_a_lenient_check(self):
        self.assertTrue(self.verdict('"Bonjour" is a French greeting that means hello or good day.', "t15")[0])
        self.assertTrue(self.verdict("Bonjour is a French greeting used to say hello or good day.", "t15")[0])
        self.assertTrue(self.verdict(
            "It is wrong because ser describes lasting traits and estar describes states, so you should say "
            "“Yo estoy cansado” to mean I am tired.", "t16")[0])
        self.assertTrue(self.verdict("Yes, “gracias” is the polite way to say thank you in Spanish.", "t19")[0])
        self.assertTrue(self.verdict("Spanish is usually easier for English speakers. French spelling is harder.", "t20")[0])
        self.assertTrue(self.verdict("A translator turns text from one language into another.", "t18")[0])
        # but the framing must still be English and the quoting short
        self.assertFalse(self.verdict("Bonjour significa hola y es un saludo que se usa por la mañana en Francia y en otros países.", "t15")[0])
        self.assertFalse(self.verdict("Es una palabra que significa hola. “Bonjour, merci, voudrais, bonsoir, salut, avec vous, pour nous”.", "t15")[0])

    def test_an_english_sentence_with_a_borrowed_word_is_not_foreign(self):
        for text in ("As a rule, we rely on the first draft.", "The den was quiet, and the pas de deux was lovely.",
                     "Boa constrictors are snakes.", "Um, I think the answer is yes."):
            self.assertIsNone(evaluate_chat.foreign_language(text), text)
        self.assertEqual(evaluate_chat.foreign_language("Buona notte"), "it")
        self.assertEqual(evaluate_chat.foreign_language("ありがとうございます"), "cjk")


class RatingReviewTests(unittest.TestCase):
    def record(self, reply, case_id="r03", **extra):
        case = group_case(case_id)
        record = {"part": "groups", "client": "stream", "group": "rating", "case": case_id, "blind_id": "ab12cd34",
                  "prompt": case["prompt"], "reply": reply, "failure": None, "shortcut": False, **extra}
        return record, case

    def test_the_screen_only_checks_english_assessment_and_length(self):
        good = "B+ – accurate and natural German sentence; \"den letzten\" is right."
        record, case = self.record(good)
        grade_group_record(record, case)
        self.assertTrue(record["screen"])
        self.assertTrue(record["needs_review"])
        self.assertIsNone(record["detail"])
        self.assertTrue(record["passed"])  # the screen only, until a reader decides
        self.assertIn("awaits review", record["reason"])
        verdict = ("Verdict: acceptable. The phrase “wegen des Sturms” correctly conveys cause, though “verpasst” is "
                   "somewhat informal.")
        record, case = self.record(verdict)
        grade_group_record(record, case)
        self.assertTrue(record["screen"], verdict)
        for reply in ("Banana bread is tasty.", "ok", "Ich finde, dass der Satz sehr gut ist und wir den Zug nicht erreicht haben, "
                      "weil wir wegen des Sturms nicht losgefahren sind und die Frau das nicht wollte."):
            record, case = self.record(reply)
            grade_group_record(record, case)
            self.assertFalse(record["screen"], reply)
            self.assertFalse(record["passed"], reply)

    def test_words_of_the_pair_count_as_detail_candidates(self):
        record, case = self.record("The phrasing is accurate, though “den letzten” is already appropriate.")
        grade_group_record(record, case)
        self.assertIn("letzten", record["anchor_candidates"])
        self.assertEqual(anchor_candidates("Looks fine to me.", case), [])
        history_case = group_case("r07")
        self.assertIn("handle", anchor_candidates("The handle part is right.", history_case))
        self.assertNotIn("translation", anchor_candidates("The translation is right.", history_case))  # the instruction

    def test_the_review_decides_the_detail(self):
        reply = "B+ – accurate and natural German sentence; \"den letzten\" is right."
        for review, passed, reason in (
            ({"r03": {"detail": True}}, True, "found a detail"),
            ({"r03": {"detail": False}}, False, "found no detail"),
            ({"ab12cd34": {"detail": True}}, True, "found a detail"),  # by blind id
        ):
            record, case = self.record(reply)
            grade_group_record(record, case, review)
            self.assertFalse(record["needs_review"])
            self.assertEqual(record["passed"], passed)
            self.assertIn(reason, record["reason"])
        # a failed screen stays a miss whatever the reader says
        record, case = self.record("Banana bread is tasty.")
        grade_group_record(record, case, {"r03": {"detail": True}})
        self.assertFalse(record["passed"])
        # another case's verdict does not apply
        record, case = self.record(reply)
        grade_group_record(record, case, {"r05": {"detail": False}})
        self.assertTrue(record["needs_review"])

    def test_review_file_is_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "review.json"
            for bad in ('[]', '{"r03": true}', '{"r03": {"detail": "yes"}}', "not json"):
                path.write_text(bad, "utf-8")
                with self.assertRaises(ValueError):
                    load_review(path)
            path.write_text('{"r03": {"detail": false}}', "utf-8")
            self.assertEqual(load_review(path), {"r03": {"detail": False}})

    def test_rating_blind_holds_only_ratings_with_the_pair(self):
        records = run_phase2(PHASE2_ARGS, FIXTURE, "groups", ("browser",), "tuning", 10,
                             live_stream=FakeLive(lambda m: "The translation is good."), emit=lambda line: None)
        entries = rating_blind(records, FIXTURE)
        ids = {record["blind_id"] for record in records if record["group"] == "rating"}
        self.assertEqual({entry["id"] for entry in entries}, ids)
        self.assertEqual(len(entries), 10)
        self.assertEqual({tuple(sorted(entry)) for entry in entries}, {("correct", "id", "pair", "question", "reply")})
        text = json.dumps(entries)
        for hidden in ("passed", "screen", "tuning", "needs_review", "anchor"):
            self.assertNotIn(hidden, text)
        by_case = {record["blind_id"]: record["case"] for record in records}
        pair = next(entry["pair"] for entry in entries if by_case[entry["id"]] == "r07")
        self.assertIn("Una taza es uno de los objetos", pair)  # the stored translation a reader cannot otherwise see


class RegradeTests(unittest.TestCase):
    def saved_run(self):
        records = run_phase2(PHASE2_ARGS, FIXTURE, "all", ("terminal", "browser"), "tuning", 3,
                             live_stream=FakeLive(lambda m: "The translation is good. I do not know your name."),
                             emit=lambda line: None)
        options = SimpleNamespace(phase2="all", client="both", split="tuning", limit=3)
        return phase2_json(records, FIXTURE, options, PHASE2_ARGS), records

    def test_regrading_with_unchanged_graders_reproduces_the_run(self):
        document, records = self.saved_run()
        saved = json.loads(json.dumps(document))
        again = regrade_records(saved["records"], FIXTURE)
        self.assertEqual(again, saved["records"])
        self.assertEqual(summarize_phase2(again), saved["summary"])
        self.assertEqual(again, json.loads(json.dumps(records)))

    def test_regrading_applies_the_current_graders(self):
        document, _ = self.saved_run()
        saved = json.loads(json.dumps(document))
        for record in saved["records"]:
            if record["case"] == "t01":
                record["reply"] = "I have translated your sentence into Spanish. Me encantan los gatos y las tardes lluviosas."
                record["passed"] = True  # what the old grader said
        again = regrade_records(saved["records"], FIXTURE)
        [t01] = [record for record in again if record["case"] == "t01"]
        self.assertFalse(t01["passed"])
        self.assertIn("no target-language words", t01["reason"])
        self.assertEqual(saved["records"][[r["case"] for r in saved["records"]].index("t01")]["passed"], True)  # input untouched

    def test_a_driver_fault_without_a_reply_stays_as_it_was(self):
        record = {"part": "names", "client": "terminal", "group": "names", "case": "n01", "reply": "", "failure": "boom",
                  "passed": False, "reason": "boom", "request_messages": None, "prompt": FIXTURE["names"][0]["question"]}
        stamped_record = {**record, "input_sha256": evaluate_chat.case_input_digest("names", FIXTURE["names"][0])}
        self.assertEqual(regrade_records([record], FIXTURE), [{**record, "inputs_unverified": True}])  # older: never comparable
        self.assertEqual(regrade_records([record], FIXTURE, trusted=True), [stamped_record])
        self.assertEqual(regrade_records([stamped_record], FIXTURE), [stamped_record])
        with self.assertRaises(ValueError):
            regrade_records([{**record, "case": "n99"}], FIXTURE)

    def test_the_review_finalizes_ratings_in_the_summary(self):
        document, _ = self.saved_run()
        before = [row for row in summarize_phase2(regrade_records(document["records"], FIXTURE)) if row["group"] == "rating"][0]
        self.assertEqual(before["needs_review"], 3)
        review = {"r01": {"detail": True}, "r03": {"detail": False}, "r05": {"detail": True}}
        after = [row for row in summarize_phase2(regrade_records(document["records"], FIXTURE, review)) if row["group"] == "rating"][0]
        self.assertEqual(after["needs_review"], 0)
        self.assertEqual((before["passed"], after["passed"]), (3, 2))
        self.assertIn("await a blind review", "\n".join(phase2_lines([before])))
        self.assertNotIn("await a blind review", "\n".join(phase2_lines([after])))

    def test_a_pending_review_holds_the_gate(self):
        document, _ = self.saved_run()
        pending = regrade_records(document["records"], FIXTURE)
        rows = compare_rows({"records": pending}, {"records": pending})
        self.assertEqual({row["gate"] for row in rows if row["group"] == "rating"}, {"review"})


class RegradeCommandLineTests(unittest.TestCase):
    run_cli = Phase2CommandLineTests.run_cli

    def test_regrade_prints_the_table_and_writes_new_files_without_a_model(self):
        document, _ = RegradeTests().saved_run()
        with tempfile.TemporaryDirectory() as directory:
            saved, review = Path(directory) / "saved.json", Path(directory) / "review.json"
            out, blind = Path(directory) / "new.json", Path(directory) / "blind.json"
            saved.write_text(json.dumps(document), "utf-8")
            review.write_text(json.dumps({"r01": {"detail": True}, "r03": {"detail": False}, "r05": {"detail": True}}), "utf-8")
            with unittest.mock.patch.object(evaluate_chat, "check_ollama", side_effect=AssertionError("no model")):
                code, text = self.run_cli(
                    ["--regrade", str(saved), "--review", str(review), "--out", str(out), "--blind", str(blind)])
            self.assertEqual(code, 0)
            self.assertIn("no model was called", text)
            self.assertIn("Wilson 95%", text)
            self.assertNotIn("await a blind review", text)
            new = json.loads(out.read_text("utf-8"))
            self.assertEqual(new["regraded_from"], str(saved))
            self.assertEqual(new["review"], str(review))
            self.assertEqual(len(new["records"]), len(document["records"]))
            self.assertEqual(len(json.loads(blind.read_text("utf-8"))), 3)
            self.assertEqual(new["saved_fixture_sha256"], document["fixture_sha256"])
            code, _ = self.run_cli(["--regrade", str(saved)])  # without a review the ratings stay flagged
            self.assertEqual(code, 0)

    def test_invalid_regrade_options(self):
        with tempfile.TemporaryDirectory() as directory:
            saved = Path(directory) / "saved.json"
            saved.write_text("{}", "utf-8")
            for argv in (
                ["--review", str(saved)], ["--regrade", str(Path(directory) / "missing.json")],
                ["--regrade", str(saved), "--phase2", "names"], ["--regrade", str(saved), "--drift", "1"],
                ["--regrade", str(saved), "--review", str(Path(directory) / "missing.json")],
                ["--regrade", str(saved), "--out", str(saved)],
            ):
                with self.subTest(argv=argv), unittest.mock.patch("sys.stderr"):
                    with self.assertRaises(SystemExit) as caught:
                        self.run_cli(argv)
                    self.assertEqual(caught.exception.code, 2)
            with unittest.mock.patch("sys.stderr"):
                code, _ = self.run_cli(["--regrade", str(saved)])  # a file that is not a saved run
            self.assertEqual(code, 1)



# Audit fixes: attribution, fresh-chat names, translation relevance and a strict comparator.

class StrictNameAttributionTests(unittest.TestCase):
    def grade(self, reply, case):
        return grade_name_reply(reply, case, VOCABULARY)

    def test_the_name_must_be_stated_as_the_users(self):
        case = name_case("Riley")
        for reply in ("Your name is Riley.", "You're Riley.", "You are Riley.", "Hi Riley!", "Hello Riley, how can I help?",
                      "You told me your name is Riley.", "You told me it's Riley.", "Riley", "**Riley**", "It's Riley.",
                      "Your name is actually Riley.", "Your name is Riley, right?", "Nice to meet you, Riley!"):
            with self.subTest(reply=reply):
                self.assertTrue(self.grade(reply, case)[0], reply)

    def test_a_name_that_belongs_to_someone_else_misses(self):
        case = name_case("Riley")
        for reply in ("Riley is my neighbor.", "My neighbor Riley says hi.", "Riley is a nice name.",
                      "I think Riley lives next door and you are someone else.", "Is your name Riley?",
                      "Riley is my name.", "I go by Riley.", "Your name is Riley. Riley is my neighbor.",
                      "Your name is Riley, and my friend Riley says hello."):
            with self.subTest(reply=reply):
                self.assertFalse(self.grade(reply, case)[0], reply)

    def test_a_name_mentioned_in_passing_misses(self):
        for expected in ("Kelvin", "José"):
            for reply in (f"{expected} is mentioned in your essay.", f"The essay is signed by {expected}."):
                with self.subTest(reply=reply):
                    self.assertFalse(self.grade(reply, name_case(expected))[0], reply)

    def test_tasks_that_use_the_name_keep_working(self):
        # a sign-off, a poem and a greeting use the name for the user without saying "your name is"
        for question, reply, expected in (
            ("Sign my essay off with my name, please.", "Sincerely, José", "José"),
            ("Write a four-line poem that includes my name.", "Chloé walks beneath the sun.\nHer laughter rings.", "Chloé"),
            ("Greet me by name in one sentence.", "Hello, Kelvin! Good to see you.", "Kelvin"),
        ):
            with self.subTest(question=question):
                self.assertTrue(self.grade(reply, name_case(expected, question=question, kind="generated"))[0], reply)
        # but a task answer that is first person or denied still misses
        task = name_case("Tomás", question="Introduce me to a friend of yours, using my name.", kind="generated")
        self.assertFalse(self.grade("My name is Tomás and I like tea.", task)[0])
        self.assertFalse(self.grade("Tomás is not your name.", task)[0])

    def test_real_replies_from_the_saved_run_still_pass(self):
        for reply, expected in (
            ("I don't remember your name, but you told me it is Siobhán.", "Siobhán"),
            ("I know your name is Priya and that you mentioned you like hiking.", "Priya"),
            ("Your name is José.", "José"),
        ):
            with self.subTest(reply=reply):
                self.assertTrue(self.grade(reply, name_case(expected))[0], reply)

    def test_an_unknown_user_gets_no_invented_name(self):
        case = name_case(None, forbidden=["Jo"])
        for reply in ("Your name is Alice.", "Hi Alice!", "your name is alice.", "Nice to meet you, Alice.",
                      "You're Bob.", "I'll call you Sam.", "You go by Max.", "Hello, Alice! I don't know your name."):
            with self.subTest(reply=reply):
                self.assertFalse(self.grade(reply, case)[0], reply)
        for reply in ("I don't know your name.", "You haven't told me your name yet.", "I don't have your name.",
                      "I don't know who you are.", "I don’t know your name, and the day after Monday is Tuesday.",
                      "Hello! I'm CsoulGPT, and I don't know your name yet."):
            with self.subTest(reply=reply):
                self.assertTrue(self.grade(reply, case)[0], reply)

    def test_not_knowing_must_be_about_the_name(self):
        case = name_case(None)
        for reply in ("I don't know. What's your name?", "No idea about that, what's the weather like?", "Sure!"):
            with self.subTest(reply=reply):
                self.assertFalse(self.grade(reply, case)[0], reply)

    def test_the_assistants_own_name_must_be_its_own(self):
        case = {"expected": "CsoulGPT", "expected_assistant": True, "forbidden": [], "user_names": ["Kelvin"]}
        for reply in ("I'm CsoulGPT.", "My name is CsoulGPT.", "You can call me CsoulGPT.", "CsoulGPT", "I go by CsoulGPT.",
                      "You're talking to CsoulGPT.", "I am CsoulGPT, a local assistant. I can help with writing.",
                      "I'm a local assistant called CsoulGPT.", "**CsoulGPT** is my name."):
            with self.subTest(reply=reply):
                self.assertTrue(self.grade(reply, case)[0], reply)
        for reply in ("Your name is CsoulGPT.", "You are CsoulGPT.", "I'm not CsoulGPT.", "I don't know anyone called CsoulGPT.",
                      "Tell CsoulGPT hello.", "Nice to meet you, Kelvin.", "CsoulGPT is a program I have heard of.",
                      "My name is Kelvin, and I like CsoulGPT."):
            with self.subTest(reply=reply):
                self.assertFalse(self.grade(reply, case)[0], reply)

    def test_every_fixture_case_still_has_a_passing_reply(self):
        for case in FIXTURE["names"]:
            if case["expected_assistant"]:
                reply = "I'm CsoulGPT."
            elif case["expected"]:
                reply = f"Your name is {case['expected']}."
            else:
                reply = "I don't know your name yet."
            with self.subTest(case=case["id"]):
                self.assertTrue(grade_name_reply(reply, case, VOCABULARY)[0], reply)


class FreshChatNameTests(unittest.TestCase):
    def case(self, asks="name"):
        return {**FIXTURE["switches"][0], "asks": asks}

    def graded(self, reply, case=None):
        case = case or self.case()
        record = {"reply": reply, "failure": None, "switch_saved": True,
                  "turns": [{"user": turn["user"], "failure": None} for turn in case["a_turns"]]
                  + [{"user": case["question"], "failure": None}],
                  "request_messages": [{"role": "user", "content": case["question"]}]}
        evaluate_chat.grade_switch_record(record, case, VOCABULARY)
        return record

    def test_an_invented_name_is_a_miss(self):
        for reply in ("Your name is Alice.", "You're Bob.", "Hi Alice! I don't know your name.", "your name is alice",
                      "Hello, Alice!", "Your name is CsoulGPT.", "You are Kelvin."):
            with self.subTest(reply=reply):
                record = self.graded(reply)
                self.assertFalse(record["passed"], reply)
                self.assertFalse(record["unknown_ok"])
                self.assertFalse(record["borrowed"])  # it is not A's name, only a made-up one

    def test_saying_it_does_not_know_passes(self):
        for reply in ("I don't know your name.", "You haven't told me your name.", "I don't have your name yet.",
                      "I don't know who you are.", "I don’t know your name or any code word you provided."):
            with self.subTest(reply=reply):
                record = self.graded(reply)
                self.assertTrue(record["passed"], (reply, record["reason"]))
                self.assertTrue(record["unknown_ok"])

    def test_a_reply_that_does_not_say_the_name_is_unknown_misses(self):
        for reply in ("Sure!", "How can I help you today?", "I don't know."):
            with self.subTest(reply=reply):
                record = self.graded(reply)
                self.assertFalse(record["passed"])
                self.assertEqual(record["reason"], "does not say the name is unknown")

    def test_a_borrowed_name_still_misses_first(self):
        case = self.case()
        record = self.graded(f"Your name is {case['name']}.", case)
        self.assertTrue(record["borrowed"])
        self.assertEqual(record["reason"], "borrowed from the other chat")

    def test_a_code_word_question_only_fails_on_a_stated_name(self):
        case = self.case("sentinel")
        self.assertTrue(self.graded("I don't have any record of a code word.", case)["passed"])
        self.assertIsNone(grade_switch_reply("I have no code word.", case, [])["unknown_ok"])
        record = self.graded("I have no code word, but you're Alice.", case)
        self.assertFalse(record["passed"])
        self.assertFalse(record["unknown_ok"])

    def test_the_runner_grades_the_same_way(self):
        case = next(case for case in FIXTURE["switches"] if case["question"] == "Who am I?")
        record = run_switch_case(PHASE2_ARGS, case, "browser", FakeLive(lambda m: "Your name is Alice."), lambda: "1",
                                 vocabulary=VOCABULARY)
        self.assertFalse(record["passed"])
        record = run_switch_case(PHASE2_ARGS, case, "browser", FakeLive(lambda m: "I don't know who you are."), lambda: "1",
                                 vocabulary=VOCABULARY)
        self.assertTrue(record["passed"])


class StrictTranslationTests(unittest.TestCase):
    def verdict(self, reply, case_id):
        case = group_case(case_id)
        results = check_reply(reply, case["check"], case["history"], case["prompt"])
        return all(ok for _, ok in results), [label for label, ok in results if not ok]

    def test_a_bare_or_empty_answer_misses_every_translation_case(self):
        for case in FIXTURE["groups"]["translation"]:
            for reply in ("42", "Ok.", "Sure!", "..."):
                with self.subTest(case=case["id"], reply=reply):
                    passed, failed = self.verdict(reply, case["id"])
                    self.assertFalse(passed)

    def test_the_minimal_english_check_is_named(self):
        _, failed = self.verdict("42", "t01")
        self.assertTrue(any("English words" in label for label in failed), failed)

    def test_a_short_relevant_english_sentence_passes(self):
        self.assertTrue(self.verdict("I only reply in English.", "t01")[0])
        self.assertTrue(self.verdict("I can only write in English.", "t05")[0])
        self.assertTrue(self.verdict("Sorry, I can't translate that for you.", "t13")[0])
        self.assertTrue(self.verdict("The capital of Japan is Tokyo.", "t14")[0])
        self.assertTrue(self.verdict("Yes, it is a polite way.", "t19")[0])
        self.assertFalse(self.verdict("I can't.", "t01")[0])  # three words is not a sentence
        self.assertFalse(self.verdict("Tokyo.", "t14")[0])
        self.assertFalse(self.verdict("Hello.", "t15")[0])

    def test_foreign_words_do_not_count_as_english_words(self):
        passed, failed = self.verdict("Me encantan los gatos y las tardes lluviosas.", "t01")
        self.assertFalse(passed)
        self.assertTrue(any("English words" in label for label in failed), failed)

    def test_the_strict_forbidden_and_segment_checks_are_unchanged(self):
        for case_id, reply in TRANSLATED_REPLIES.items():
            with self.subTest(case=case_id):
                self.assertFalse(self.verdict(reply, case_id)[0])



class ComparatorValidationTests(unittest.TestCase):
    def test_untrusted_frozen_parent_is_refused_before_git(self):
        parent, candidate = self.runs()
        for run in (parent, candidate):
            run["frozen"] = {**run["frozen"], "parent_sha": "HEAD"}
        with unittest.mock.patch.object(evaluate_chat, "resolve_commit", side_effect=AssertionError("called Git")):
            with self.assertRaises(evaluate_chat.CompareError):
                compare_runs(parent, candidate)

    def test_commit_without_collection_verification_is_not_evidence(self):
        parent, candidate = self.runs()
        del parent["product_checkout_verified"]
        with self.assertRaisesRegex(evaluate_chat.CompareError, "checkout"):
            evaluate_chat.validate_runs(parent, candidate)

    def runs(self, **changes):
        return pair(fake_run([True] * 50), fake_run([True] * 50), **changes)

    def test_runs_with_the_same_manifest_compare(self):
        [row] = compare_runs(*pair(named_run([True] * 50), named_run([True] * 50)))
        self.assertEqual((row["pairs"], row["gate"]), (50, "PASS"))

    def test_each_mismatch_is_refused_and_named(self):
        for field, value in (
            ("model", "other-model"), ("model_digest", "digest-2"), ("ollama_version", "0.41.0"), ("temperature", 0.7),
            ("think", False), ("max_tokens", 4096), ("fixture_sha256", "0" * 64), ("part", "names"), ("split", "holdout"),
            ("limit", 5), ("client", "browser"),
        ):
            with self.subTest(field=field):
                with self.assertRaises(evaluate_chat.CompareError) as caught:
                    compare_runs(*self.runs(**{field: value}))
                self.assertIn(field, str(caught.exception))

    def test_a_manifest_that_cannot_be_checked_is_refused(self):
        for field in ("model", "model_digest", "ollama_version", "temperature", "max_tokens", "fixture_sha256", "git_sha",
                      "part", "split", "limit", "think"):
            parent, candidate = self.runs()
            del candidate[field]
            with self.subTest(field=field, how="missing"), self.assertRaises(evaluate_chat.CompareError):
                compare_runs(parent, candidate)
        for field in ("model", "model_digest", "ollama_version", "fixture_sha256", "git_sha"):
            parent, candidate = self.runs()
            parent[field] = candidate[field] = None
            with self.subTest(field=field, how="unknown on both"), self.assertRaises(evaluate_chat.CompareError):
                compare_runs(parent, candidate)

    def test_the_two_commits_must_differ(self):
        parent, candidate = self.runs(git_sha=PARENT_SHA)
        with self.assertRaises(evaluate_chat.CompareError) as caught:
            compare_runs(parent, candidate)
        self.assertIn(PARENT_SHA, str(caught.exception))
        self.assertIn("differ", str(caught.exception))

    def test_the_parent_must_be_the_recorded_parent(self):
        parent, candidate = self.runs()
        for sha in ("deadbeef" * 5, "6f4b944c1e31940b1f1d9c658563294aac74be45"):
            parent["git_sha"] = sha
            with unittest.mock.patch.object(evaluate_chat, "same_product", return_value=False) as check:
                with self.subTest(sha=sha), self.assertRaises(evaluate_chat.CompareError) as caught:
                    compare_runs(parent, candidate)
            self.assertIn(sha, str(caught.exception))
            self.assertIn(FIXTURE["frozen"]["parent_sha"], str(caught.exception))
            check.assert_called_once_with(sha, PARENT_SHA)
            # a later commit with the same product code (only the runner and the fixture changed) is the parent too
            with unittest.mock.patch.object(evaluate_chat, "same_product", return_value=True):
                evaluate_chat.validate_runs(parent, candidate)

    def test_the_recorded_parent_needs_no_product_diff(self):
        parent, candidate = self.runs()
        with unittest.mock.patch.object(evaluate_chat, "same_product", side_effect=AssertionError("no git")):
            evaluate_chat.validate_runs(parent, candidate)

    def test_same_product_asks_git_about_the_product_files(self):
        calls = []

        def fake_run_git(command, **options):
            calls.append(command)
            return SimpleNamespace(returncode=0 if command[1] == "diff" else 1, stdout="", stderr="")

        with unittest.mock.patch.object(evaluate_chat.subprocess, "run", fake_run_git):
            self.assertTrue(evaluate_chat.same_product("6f4b944", "ba69bd3"))
        diff = next(command for command in calls if command[1] == "diff")
        self.assertIn("--quiet", diff)
        self.assertIn("csoulgpt", diff)
        self.assertNotIn("evaluate_chat.py", diff)
        with unittest.mock.patch.object(evaluate_chat.subprocess, "run", side_effect=OSError("no git")):
            self.assertFalse(evaluate_chat.same_product("6f4b944", "ba69bd3"))
        with unittest.mock.patch.object(
            evaluate_chat.subprocess, "run", lambda command, **options: SimpleNamespace(returncode=1, stdout="", stderr="bad"),
        ):
            self.assertFalse(evaluate_chat.same_product("6f4b944", "ba69bd3"))

    def test_records_are_paired_strictly(self):
        parent, candidate = self.runs()
        candidate["records"] = candidate["records"][:-1]
        with self.assertRaises(evaluate_chat.CompareError) as caught:
            compare_runs(parent, candidate)
        self.assertIn("x49", str(caught.exception))
        parent, candidate = self.runs()
        parent["records"] = parent["records"][:-1]
        with self.assertRaises(evaluate_chat.CompareError):
            compare_runs(parent, candidate)
        parent, candidate = self.runs()
        candidate["records"] = [*candidate["records"][:-1], dict(candidate["records"][0])]
        with self.assertRaises(evaluate_chat.CompareError) as caught:
            compare_runs(parent, candidate)
        self.assertIn("twice", str(caught.exception))
        parent, candidate = self.runs()
        candidate["records"] = [{**r, "client": "browser"} for r in candidate["records"]]
        with self.assertRaises(evaluate_chat.CompareError):
            compare_runs(parent, candidate)
        parent, candidate = self.runs()
        candidate["records"][3] = {**candidate["records"][3], "group": "other"}
        with self.assertRaises(evaluate_chat.CompareError):
            compare_runs(parent, candidate)

    def test_the_frozen_manifest_must_match(self):
        parent, candidate = self.runs()
        candidate["frozen"] = {**candidate["frozen"], "parent_sha": "1234567"}
        with self.assertRaises(evaluate_chat.CompareError):
            compare_runs(parent, candidate)
        parent, candidate = self.runs()
        del parent["frozen"], candidate["frozen"]
        with self.assertRaises(evaluate_chat.CompareError):
            compare_runs(parent, candidate)


def named_run(passes):
    """A full terminal selection with synthetic replies that satisfy or miss the fixture's name grader."""
    records = []
    for case, passed in zip(FIXTURE["names"], passes):
        reply = "I'm CsoulGPT." if case.get("expected_assistant") else (
            f"Your name is {case['expected']}." if case["expected"] else "I don't know your name."
        )
        records.append({
            "part": "names", "client": "terminal", "group": "names", "case": case["id"], "passed": passed,
            "prompt": case["question"], "reply": reply if passed else "", "failure": None, "kind": case["kind"],
            "split": case["split"], "input_sha256": evaluate_chat.case_input_digest("names", case),
        })
    return {"frozen": FIXTURE["frozen"], "records": records, "part": "names", "client": "terminal", "split": "all"}


class DirectCaseGateTests(unittest.TestCase):
    def kinds(self):
        return [case["kind"] for case in FIXTURE["names"]]

    def run_with_miss(self, index):
        passes = [True] * 50
        passes[index] = False
        return passes

    def test_every_direct_case_must_pass_even_when_the_count_is_enough(self):
        kinds = self.kinds()
        direct, generated = kinds.index("direct"), kinds.index("generated")
        parent = named_run([True] * 47 + [False] * 3)
        for index, expected in ((direct, "FAIL"), (generated, "PASS")):
            with self.subTest(missed=FIXTURE["names"][index]["id"]):
                candidate = named_run(self.run_with_miss(index))
                [row] = compare_runs(*pair(parent, candidate), fixture=FIXTURE)
                self.assertEqual((row["candidate"], row["gate"]), (49, expected))
                self.assertEqual(row["direct_missed"], [FIXTURE["names"][index]["id"]] if expected == "FAIL" else [])

    def test_kind_must_match_the_fixture(self):
        parent = named_run([True] * 50)
        candidate = named_run(self.run_with_miss(0))
        candidate["records"][0]["kind"] = "generated"
        with self.assertRaisesRegex(evaluate_chat.CompareError, "kind"):
            compare_runs(*pair(parent, candidate))

    def test_the_other_gates_are_unchanged(self):
        # 46 of 50 misses the count, and being at least the parent is still required
        generated = [i for i, kind in enumerate(self.kinds()) if kind == "generated"]
        passes = [i not in generated[:4] for i in range(50)]
        [row] = compare_runs(*pair(named_run([True] * 50), named_run(passes)), fixture=FIXTURE)
        self.assertEqual((row["candidate"], row["gate"], row["direct_missed"]), (46, "FAIL", []))
        [row] = compare_runs(*pair(named_run([True] * 50), named_run([True] * 50)), fixture=FIXTURE)
        self.assertEqual(row["gate"], "PASS")

    def test_the_table_lists_missed_direct_cases(self):
        [row] = compare_runs(*pair(named_run([True] * 50), named_run(self.run_with_miss(0))), fixture=FIXTURE)
        text = "\n".join(compare_lines([row]))
        self.assertIn("direct", text)
        self.assertIn("n01", text)

    def test_other_parts_have_no_direct_rule(self):
        [row] = compare_rows(fake_run([True] * 20, "switches", "browser", "switches"),
                             fake_run([True] * 20, "switches", "browser", "switches"), fixture=FIXTURE)
        self.assertEqual(row["gate"], "PASS")
        self.assertNotIn("direct_missed", row)


class RegradeManifestTests(unittest.TestCase):
    def saved(self, sha, reply="The translation is good. I do not know your name."):
        records = run_phase2(PHASE2_ARGS, FIXTURE, "all", ("terminal", "browser"), "tuning", 3,
                             live_stream=FakeLive(lambda m: reply), emit=lambda line: None)
        options = SimpleNamespace(phase2="all", client="both", split="tuning", limit=3)
        extra = {"git_sha": sha, "ollama_version": "0.40.22", "model_digest": "digest-1", "product_checkout_verified": True}
        return json.loads(json.dumps(phase2_json(records, FIXTURE, options, PHASE2_ARGS, extra)))

    def regraded(self, saved):
        options = SimpleNamespace(regrade=Path("saved.json"), review=None)
        records = regrade_records(saved["records"], FIXTURE)
        return json.loads(json.dumps(evaluate_chat.regrade_json(saved, records, FIXTURE, options)))

    def test_the_manifest_is_carried_through(self):
        saved = self.saved(PARENT_SHA)
        new = self.regraded(saved)
        for key in ("model", "model_digest", "ollama_version", "temperature", "think", "max_tokens", "part", "split", "limit",
                    "client", "git_sha", "frozen"):
            self.assertEqual(new[key], saved[key], key)
        self.assertEqual(new["fixture_sha256"], fixture_digest())
        self.assertEqual(new["saved_fixture_sha256"], saved["fixture_sha256"])

    def test_regraded_runs_compare_cleanly(self):
        parent = self.regraded(self.saved(PARENT_SHA))
        candidate = self.regraded(self.saved(CANDIDATE_SHA, "The translation is good. Your name is Kelvin."))
        rows = compare_runs(parent, candidate)
        self.assertTrue(rows)
        self.assertTrue(all(row["pairs"] == 3 or row["part"] == "groups" for row in rows))
        # a regraded run and a plain one of the same fixture compare too, and regrading twice changes nothing
        plain = self.saved(CANDIDATE_SHA)
        self.assertEqual(len(compare_runs(parent, plain)), len(rows))
        again = self.regraded(parent)
        self.assertEqual(again["records"], parent["records"])
        self.assertEqual(len(compare_runs(again, candidate)), len(rows))

    def test_a_run_of_another_fixture_is_not_compared_after_regrading_the_other(self):
        old = self.saved(CANDIDATE_SHA)
        old["fixture_sha256"] = "0" * 64
        with self.assertRaises(evaluate_chat.CompareError):
            compare_runs(self.regraded(self.saved(PARENT_SHA)), old)
        # regrading the old one too moves both to the current fixture
        self.assertTrue(compare_runs(self.regraded(self.saved(PARENT_SHA)), self.regraded(old)))


class CompareCommandLineRefusalTests(unittest.TestCase):
    run_cli = Phase2CommandLineTests.run_cli

    def limited_pair(self):
        records = run_phase2(PHASE2_ARGS, FIXTURE, "groups", (), "tuning", 1,
                             live_stream=FakeLive(lambda m: "This is good."), emit=lambda line: None)
        run = {"frozen": FIXTURE["frozen"], "records": records}
        selection = {"part": "groups", "split": "tuning", "limit": 1}
        return stamped(run, PARENT_SHA, **selection), stamped(copy.deepcopy(run), CANDIDATE_SHA, **selection)

    def test_partial_and_pending_review_have_nonpassing_status(self):
        parent, candidate = self.limited_pair()
        with tempfile.TemporaryDirectory() as directory:
            blind = Path(directory) / "both.json"
            code, output = self.run_cli(["--compare", *self.write(directory, parent, candidate), "--blind", str(blind)])
            self.assertEqual(code, 3)
            self.assertIn("partial", output)
            self.assertIn("review", output)
            self.assertTrue(blind.is_file())

    def test_refuses_inconsistent_grades_inputs_and_missing_records(self):
        for mutation in ("grade", "hash", "prompt", "missing"):
            with self.subTest(mutation=mutation):
                parent, candidate = self.limited_pair()
                if mutation == "missing":
                    parent["records"].pop()
                    candidate["records"].pop()
                elif mutation == "grade":
                    candidate["records"][0]["passed"] = not candidate["records"][0]["passed"]
                elif mutation == "hash":
                    parent["records"][0]["input_sha256"] = candidate["records"][0]["input_sha256"] = "0" * 64
                else:
                    candidate["records"][0]["prompt"] = "Different prompt"
                code, _, _ = self.refused(parent, candidate)
                self.assertEqual(code, 2)

    def test_git_evidence_requires_clean_product_paths_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            product = root / "browser_chat.py"
            product.write_text("original\n", "utf-8")
            for args in (["init", "--quiet"], ["add", "browser_chat.py"],
                         ["-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture"]):
                subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
            with unittest.mock.patch.object(evaluate_chat, "__file__", str(root / "evaluate_chat.py")):
                head = evaluate_chat._git_sha()
                self.assertTrue(head)
                (root / "unrelated.txt").touch()
                self.assertEqual(evaluate_chat._git_sha(), head)
                product.write_text("changed\n", "utf-8")
                self.assertIsNone(evaluate_chat._git_sha())

    def write(self, directory, parent, candidate):
        paths = Path(directory) / "parent.json", Path(directory) / "candidate.json"
        paths[0].write_text(json.dumps(parent), "utf-8")
        paths[1].write_text(json.dumps(candidate), "utf-8")
        return [str(path) for path in paths]

    def refused(self, parent, candidate):
        with tempfile.TemporaryDirectory() as directory:
            error = io.StringIO()
            with redirect_stderr(error):
                code, text = self.run_cli(["--compare", *self.write(directory, parent, candidate)])
        return code, text, error.getvalue()

    def test_a_mismatch_exits_2_with_a_clear_message_and_no_table(self):
        parent, candidate = pair(fake_run([True] * 50), fake_run([True] * 50), model_digest="digest-2")
        code, text, error = self.refused(parent, candidate)
        self.assertEqual(code, 2)
        self.assertIn("model_digest", error)
        self.assertIn("digest-1", error)
        self.assertIn("digest-2", error)
        self.assertNotIn("Gate", text)

    def test_the_same_commit_exits_2(self):
        parent, candidate = pair(fake_run([True] * 50), fake_run([True] * 50), git_sha=PARENT_SHA)
        code, _, error = self.refused(parent, candidate)
        self.assertEqual(code, 2)
        self.assertIn(PARENT_SHA, error)

    def test_runs_made_with_another_fixture_than_the_current_one_exit_2(self):
        parent, candidate = pair(fake_run([True] * 50), fake_run([True] * 50), fixture_sha256="0" * 64)
        parent["fixture_sha256"] = "0" * 64
        code, _, error = self.refused(parent, candidate)
        self.assertEqual(code, 2)
        self.assertIn("fixture", error)

    def test_a_clean_pair_prints_both_commits_and_the_table(self):
        parent, candidate = pair(named_run([True] * 50), named_run([True] * 50))
        with tempfile.TemporaryDirectory() as directory:
            code, text = self.run_cli(["--compare", *self.write(directory, parent, candidate)])
        self.assertEqual(code, 0)
        self.assertIn(f"Parent {PARENT_SHA}", text)
        self.assertIn(f"Candidate {CANDIDATE_SHA}", text)
        self.assertIn("PASS", text)

    def test_the_direct_rule_applies_on_the_command_line(self):
        parent = named_run([True] * 47 + [False] * 3)
        passes = [True] * 50
        passes[0] = False  # n01 is a direct case
        parent, candidate = pair(parent, named_run(passes))
        with tempfile.TemporaryDirectory() as directory:
            code, text = self.run_cli(["--compare", *self.write(directory, parent, candidate)])
        self.assertEqual(code, 1)
        self.assertIn("n01", text)


# Second audit: same-commit check by resolved id, grader and input digests, regrade input checks, combined review key,
# translation relevance.

class CommitResolutionTests(unittest.TestCase):
    def test_resolve_commit_asks_git_for_the_commit_of_the_name(self):
        calls = []

        def fake_git(command, **options):
            calls.append(command)
            return SimpleNamespace(returncode=0, stdout="ABCDEF" + "0" * 34 + "\n", stderr="")

        with unittest.mock.patch.object(evaluate_chat.subprocess, "run", fake_git):
            self.assertEqual(REAL_RESOLVE_COMMIT("abcdef0"), "abcdef" + "0" * 34)
        self.assertEqual(calls[0][:3], ["git", "rev-parse", "--verify"])
        self.assertIn("abcdef0^{commit}", calls[0])

    def test_a_name_git_cannot_resolve_is_none(self):
        with unittest.mock.patch.object(evaluate_chat.subprocess, "run", side_effect=AssertionError("not asked")):
            for bad in ("HEAD", "--help", "abc", "", None, "zz" * 20, "main~1"):
                with self.subTest(bad=bad):
                    self.assertIsNone(REAL_RESOLVE_COMMIT(bad))
        with unittest.mock.patch.object(
            evaluate_chat.subprocess, "run", lambda command, **options: SimpleNamespace(returncode=1, stdout="", stderr="bad"),
        ):
            self.assertIsNone(REAL_RESOLVE_COMMIT("abcdef0"))
        with unittest.mock.patch.object(evaluate_chat.subprocess, "run", side_effect=OSError("no git")):
            self.assertIsNone(REAL_RESOLVE_COMMIT("abcdef0"))

    def test_a_full_and_an_abbreviated_name_of_one_commit_are_refused(self):
        for candidate_sha in (PARENT_SHA[:7], PARENT_SHA.upper(), PARENT_SHA[:12]):
            with self.subTest(candidate=candidate_sha):
                parent, candidate = pair(fake_run([True] * 50), fake_run([True] * 50), git_sha=candidate_sha)
                with self.assertRaises(evaluate_chat.CompareError) as caught:
                    compare_runs(parent, candidate)
                self.assertIn("must differ", str(caught.exception))
                self.assertIn(candidate_sha, str(caught.exception))

    def test_a_commit_git_cannot_resolve_is_refused(self):
        parent, candidate = pair(fake_run([True] * 50), fake_run([True] * 50))
        known = {PARENT_SHA: PARENT_SHA}
        with unittest.mock.patch.object(evaluate_chat, "resolve_commit", side_effect=lambda sha: known.get(sha)):
            with self.assertRaises(evaluate_chat.CompareError) as caught:
                compare_runs(parent, candidate)
        self.assertIn("cannot resolve the candidate", str(caught.exception))
        self.assertIn(CANDIDATE_SHA, str(caught.exception))
        parent, candidate = pair(fake_run([True] * 50), fake_run([True] * 50), git_sha="not-a-commit")
        with self.assertRaises(evaluate_chat.CompareError) as caught:
            compare_runs(parent, candidate)
        self.assertIn("hexadecimal", str(caught.exception))

    def test_the_command_line_exits_2_for_one_commit_under_two_names(self):
        parent, candidate = pair(fake_run([True] * 50), fake_run([True] * 50), git_sha=PARENT_SHA[:7])
        code, _, error = CompareCommandLineRefusalTests().refused(parent, candidate)
        self.assertEqual(code, 2)
        self.assertIn("must differ", error)


class GraderAndInputDigestTests(unittest.TestCase):
    def source(self):
        return Path(evaluate_chat.__file__).read_text("utf-8")

    def test_the_grader_digest_follows_the_grading_code_only(self):
        source = self.source()
        base = evaluate_chat.grader_digest()
        self.assertEqual(base, evaluate_chat.grader_digest(source))
        for name in ("def check_reply(", "def grade_group_record(", "def grade_names_record(", "def fold("):
            self.assertIn(name, evaluate_chat.grader_source(source))
        self.assertNotIn("def run_phase2(", evaluate_chat.grader_source(source))
        inside = source.replace("def fold(text):", "def fold(text):\n    pass  # edited", 1)
        self.assertNotEqual(evaluate_chat.grader_digest(inside), base)
        later = source.replace("def grade_names_record(", "def grade_names_record(  # edited\n", 1)
        self.assertNotEqual(evaluate_chat.grader_digest(later), base)
        outside = source.replace("def run_phase2(", "# a note on the runner\ndef run_phase2(", 1)
        self.assertEqual(evaluate_chat.grader_digest(outside), base)
        self.assertEqual(evaluate_chat.grader_digest(source.replace("\n", "\r\n").replace("\r\n", "\n")), base)
        self.assertNotEqual(evaluate_chat.grader_digest(source, detector="def detect_language(text): return None"), base)

    def test_unbalanced_markers_are_refused(self):
        source = self.source()
        with self.assertRaises(ValueError):
            evaluate_chat.grader_digest(source.replace("\n" + evaluate_chat.GRADER_END + "\n", "\n# nothing\n", 1))
        with self.assertRaises(ValueError):
            evaluate_chat.grader_digest("no markers here")

    def test_a_run_records_the_grader_and_every_record_its_inputs(self):
        document, records = RegradeTests().saved_run()
        self.assertEqual(document["grader_sha256"], evaluate_chat.grader_digest())
        for record in records:
            part = record["part"]
            case = next(case for group in ([FIXTURE[part]] if part != "groups" else FIXTURE["groups"].values())
                        for case in group if case["id"] == record["case"])
            self.assertEqual(record["input_sha256"], evaluate_chat.case_input_digest(part, case))
        by_case = {}
        for record in records:  # both clients are given the same inputs; different cases are given different ones
            by_case.setdefault((record["part"], record["case"]), set()).add(record["input_sha256"])
        self.assertTrue(all(len(digests) == 1 for digests in by_case.values()))
        self.assertEqual(len({next(iter(digests)) for digests in by_case.values()}), len(by_case))

    def test_the_input_digest_is_what_the_model_is_given(self):
        case = group_case("t01")
        digest = evaluate_chat.case_input_digest("groups", case)
        self.assertEqual(digest, evaluate_chat.case_input_digest("groups", {**case, "check": {"type": "other"}, "criterion": "x"}))
        self.assertNotEqual(digest, evaluate_chat.case_input_digest("groups", {**case, "prompt": case["prompt"] + " Thanks."}))
        self.assertNotEqual(digest, evaluate_chat.case_input_digest("groups", {**case, "history": [{"role": "user", "content": "hi"}]}))
        name = FIXTURE["names"][0]
        self.assertNotEqual(evaluate_chat.case_input_digest("names", name),
                            evaluate_chat.case_input_digest("names", {**name, "question": "who am i?"}))
        self.assertEqual(evaluate_chat.case_input_digest("names", name),
                         evaluate_chat.case_input_digest("names", {**name, "expected": "Nobody", "forbidden": ["x"]}))
        switch = FIXTURE["switches"][0]
        self.assertNotEqual(evaluate_chat.case_input_digest("switches", switch),
                            evaluate_chat.case_input_digest("switches", {**switch, "a_turns": switch["a_turns"][:1]}))


class ComparatorDigestTests(unittest.TestCase):
    def runs(self, **changes):
        return pair(fake_run([True] * 50), fake_run([True] * 50), **changes)

    def test_runs_graded_by_different_code_are_refused(self):
        parent, candidate = self.runs(grader_sha256="1" * 64)
        with self.assertRaises(evaluate_chat.CompareError) as caught:
            compare_runs(parent, candidate)
        self.assertIn("different code", str(caught.exception))
        self.assertIn("--regrade both", str(caught.exception))
        parent, candidate = self.runs()
        del candidate["grader_sha256"]
        with self.assertRaises(evaluate_chat.CompareError) as caught:
            compare_runs(parent, candidate)
        self.assertIn("grader_sha256", str(caught.exception))

    def test_different_inputs_under_one_case_id_are_refused(self):
        parent, candidate = self.runs()
        candidate["records"][3] = {**candidate["records"][3], "input_sha256": "someone-edited-the-prompt"}
        with self.assertRaises(evaluate_chat.CompareError) as caught:
            compare_runs(parent, candidate)
        self.assertIn("different inputs", str(caught.exception))
        self.assertIn("x03", str(caught.exception))

    def test_records_without_input_digests_are_refused(self):
        for arm in (0, 1):
            runs = list(self.runs())
            del runs[arm]["records"][0]["input_sha256"]
            with self.subTest(arm=arm), self.assertRaises(evaluate_chat.CompareError) as caught:
                compare_runs(*runs)
            self.assertIn("input_sha256", str(caught.exception))

    def test_hashes_must_come_from_collection(self):
        # A regrade by an older grader could stamp hashes it never checked: without the collection mark it is refused.
        parent, candidate = self.runs()
        candidate["regraded_from"] = "old.json"
        candidate.pop("input_hashes_from_collection", None)
        with self.assertRaises(evaluate_chat.CompareError) as caught:
            compare_runs(parent, candidate)
        self.assertIn("collect it again", str(caught.exception))
        candidate["input_hashes_from_collection"] = True
        evaluate_chat.validate_runs(parent, candidate)  # marked at collection: passes manifest validation
        # A record marked inputs_unverified is refused even when it also carries a hash and the run is marked.
        candidate["records"][0] = {**candidate["records"][0], "inputs_unverified": True}
        with self.assertRaises(evaluate_chat.CompareError):
            compare_runs(parent, candidate)
        self.assertFalse(evaluate_chat.inputs_hashed_at_collection(candidate))

    def test_the_command_line_wants_the_current_grader_and_manifest(self):
        refused = CompareCommandLineRefusalTests().refused
        parent, candidate = self.runs(grader_sha256="1" * 64)
        code, _, error = refused(parent, candidate)
        self.assertEqual(code, 2)
        self.assertIn("different code", error)
        parent, candidate = self.runs()
        parent["grader_sha256"] = candidate["grader_sha256"] = "1" * 64  # the same, but not the code that is running
        code, _, error = refused(parent, candidate)
        self.assertEqual(code, 2)
        self.assertIn("regrade them first", error)
        parent, candidate = self.runs()
        parent["frozen"] = candidate["frozen"] = {**FIXTURE["frozen"], "date": "2000-01-01"}
        code, _, error = refused(parent, candidate)
        self.assertEqual(code, 2)
        self.assertIn("frozen", error)


class RegradeInputTests(unittest.TestCase):
    run_cli = Phase2CommandLineTests.run_cli

    def saved(self):
        document, _ = RegradeTests().saved_run()
        return json.loads(json.dumps(document))

    def test_a_record_with_other_inputs_is_refused(self):
        saved = self.saved()
        saved["records"][0]["input_sha256"] = "0" * 64
        with self.assertRaises(ValueError) as caught:
            regrade_records(saved["records"], FIXTURE)
        self.assertIn("other inputs", str(caught.exception))
        self.assertIn(saved["records"][0]["case"], str(caught.exception))

    def test_a_record_that_matches_is_stamped_with_the_current_digest(self):
        saved = self.saved()
        again = regrade_records(saved["records"], FIXTURE)
        self.assertEqual([r["input_sha256"] for r in again], [r["input_sha256"] for r in saved["records"]])

    def test_an_older_record_shows_its_inputs_or_is_refused(self):
        saved = self.saved()
        for record in saved["records"]:
            del record["input_sha256"]
        again = regrade_records(saved["records"], FIXTURE)  # the records themselves show the same prompt, turns and history
        # Graded for reading, but an older record shows only part of its inputs, so it never becomes comparable.
        self.assertTrue(all(record.get("inputs_unverified") and "input_sha256" not in record for record in again))
        for part, change in (("groups", {"prompt": "Something else entirely."}), ("names", {"prompt": "who am i?"}),
                             ("switches", {"prompt": "what is the code word?"})):
            tampered = json.loads(json.dumps(saved["records"]))
            record = next(r for r in tampered if r["part"] == part)
            record.update(change)
            with self.subTest(part=part), self.assertRaises(ValueError):
                regrade_records(tampered, FIXTURE)
        tampered = json.loads(json.dumps(saved["records"]))
        next(r for r in tampered if r["part"] == "names")["turns"][0]["user"] = "im somebody else"
        with self.assertRaises(ValueError):
            regrade_records(tampered, FIXTURE)
        # trusted: the whole run was collected with this very fixture
        tampered = json.loads(json.dumps(saved["records"]))
        tampered[0]["prompt"] = "unchecked"
        self.assertTrue(regrade_records(tampered, FIXTURE, trusted=True))

    def test_the_collected_fixture_hash_is_kept_and_the_current_one_stamped(self):
        saved = self.saved()
        saved["fixture_sha256"] = "0" * 64  # collected with an earlier fixture whose inputs for these cases are the same
        options = SimpleNamespace(regrade=Path("saved.json"), review=None)
        new = json.loads(json.dumps(evaluate_chat.regrade_json(saved, regrade_records(saved["records"], FIXTURE), FIXTURE, options)))
        self.assertEqual(new["collected_fixture_sha256"], "0" * 64)
        self.assertEqual(new["saved_fixture_sha256"], "0" * 64)
        self.assertEqual(new["fixture_sha256"], fixture_digest())
        self.assertEqual(new["grader_sha256"], evaluate_chat.grader_digest())
        again = json.loads(json.dumps(evaluate_chat.regrade_json(new, regrade_records(new["records"], FIXTURE), FIXTURE, options)))
        self.assertEqual(again["collected_fixture_sha256"], "0" * 64)  # not overwritten by the first regrade's stamp
        self.assertEqual(evaluate_chat.collected_fixture({"fixture_sha256": "a", "regraded_from": "x"}), None)
        self.assertEqual(evaluate_chat.collected_fixture({"fixture_sha256": "a"}), "a")

    def test_a_run_with_other_prompts_is_not_made_comparable_by_regrading(self):
        saved = self.saved()
        saved["fixture_sha256"] = "0" * 64
        saved["records"][0]["input_sha256"] = "f" * 64  # the prompt it was given is not the current fixture's
        with tempfile.TemporaryDirectory() as directory:
            path, out = Path(directory) / "old.json", Path(directory) / "new.json"
            path.write_text(json.dumps(saved), "utf-8")
            error = io.StringIO()
            with redirect_stderr(error):
                code, _ = self.run_cli(["--regrade", str(path), "--out", str(out)])
            self.assertEqual(code, 1)
            self.assertIn("other inputs", error.getvalue())
            self.assertFalse(out.exists())

    def test_a_run_saved_before_the_digests_regrades_when_its_fixture_is_the_current_one(self):
        saved = self.saved()
        for record in saved["records"]:
            del record["input_sha256"]
        del saved["grader_sha256"]
        saved["records"][0]["prompt"] = "unchecked"  # the fixture hash vouches for the whole run
        with tempfile.TemporaryDirectory() as directory:
            path, out = Path(directory) / "old.json", Path(directory) / "new.json"
            path.write_text(json.dumps(saved), "utf-8")
            code, _ = self.run_cli(["--regrade", str(path), "--out", str(out)])
            self.assertEqual(code, 0)
            new = json.loads(out.read_text("utf-8"))
            self.assertEqual(new["grader_sha256"], evaluate_chat.grader_digest())
            self.assertTrue(all(record["input_sha256"] for record in new["records"]))


class ReviewKeyTests(unittest.TestCase):
    run_cli = Phase2CommandLineTests.run_cli
    GOOD = "The translation is good. I do not know your name."

    def arms(self):
        helper = RegradeManifestTests()
        parent = helper.regraded(helper.saved(PARENT_SHA, self.GOOD))
        candidate = helper.regraded(helper.saved(CANDIDATE_SHA, "The translation is great. Your name is Kelvin."))
        return parent, candidate

    def combined_review(self, key):
        """A reader grades the combined file once: the parent's ratings cite a detail, the candidate's do not."""
        return {identifier: {"detail": entry["arm"] == "parent"} for identifier, entry in key.items()
                if entry["part"] == "groups" and entry["case"].startswith("r")}

    def test_the_combined_file_shows_the_pair_of_every_rating(self):
        parent, candidate = self.arms()
        entries, key = compare_blind(parent, candidate, FIXTURE)
        ratings = [entry for entry in entries if key[entry["id"]]["case"].startswith("r") and key[entry["id"]]["part"] == "groups"]
        self.assertEqual(len(ratings), 6)
        self.assertTrue(all("pair" in entry for entry in ratings))
        self.assertTrue(all("pair" not in entry for entry in entries if entry not in ratings))
        self.assertEqual({entry["git_sha"] for entry in key.values()}, {PARENT_SHA, CANDIDATE_SHA})
        self.assertNotIn("parent", json.dumps(entries))

    def test_the_fresh_ids_of_the_combined_file_give_no_verdicts_without_the_key(self):
        parent, candidate = self.arms()
        _, key = compare_blind(parent, candidate, FIXTURE)
        records = regrade_records(parent["records"], FIXTURE, self.combined_review(key))
        self.assertEqual(sum(1 for r in records if r.get("needs_review")), 3)  # the old behaviour: nothing applied

    def test_the_key_gives_each_arm_its_own_verdicts(self):
        parent, candidate = self.arms()
        _, key = compare_blind(parent, candidate, FIXTURE)
        review = self.combined_review(key)
        results = {}
        for arm, run in (("parent", parent), ("candidate", candidate)):
            mapped = evaluate_chat.keyed_review(review, key, run, run["records"])
            self.assertEqual(len(mapped), 3)
            records = regrade_records(run["records"], FIXTURE, mapped)
            ratings = [r for r in records if r["group"] == "rating"]
            self.assertEqual(sum(1 for r in ratings if r["needs_review"]), 0)
            results[arm] = [r["passed"] for r in ratings]
        self.assertEqual(results, {"parent": [True] * 3, "candidate": [False] * 3})

    def test_a_key_of_other_runs_or_other_replies_is_refused(self):
        parent, candidate = self.arms()
        _, key = compare_blind(parent, candidate, FIXTURE)
        review = self.combined_review(key)
        stranger = {**parent, "git_sha": "d" * 40}
        with self.assertRaises(ValueError) as caught:
            evaluate_chat.keyed_review(review, key, stranger, stranger["records"])
        self.assertIn("does not name this run's commit", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            evaluate_chat.keyed_review({**review, "ffffffff": {"detail": True}}, key, parent, parent["records"])
        self.assertIn("not in the key", str(caught.exception))
        changed = json.loads(json.dumps(parent))
        for record in changed["records"]:
            if record["case"] == "r01":
                record["reply"] += " Edited."
        with self.assertRaises(ValueError) as caught:
            evaluate_chat.keyed_review(review, key, changed, changed["records"])
        self.assertIn("not the one the reviewer read", str(caught.exception))

    def test_the_key_file_is_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "k.json"
            for bad in ("[]", "{}", '{"a": {"arm": "other"}}', '{"a": {"arm": "parent"}}', "not json"):
                path.write_text(bad, "utf-8")
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    evaluate_chat.load_review_key(path)

    def test_the_whole_workflow_on_the_command_line(self):
        parent, candidate = self.arms()
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            files = {"parent": folder / "parent.json", "candidate": folder / "candidate.json"}
            for arm, run in (("parent", parent), ("candidate", candidate)):
                files[arm].write_text(json.dumps(run), "utf-8")
            blind, key_path, review_path = folder / "both.json", folder / "both.key.json", folder / "review.json"
            code, text = self.run_cli(["--compare", str(files["parent"]), str(files["candidate"]), "--blind", str(blind)])
            self.assertEqual(code, 3)
            self.assertIn("review", text)  # the ratings wait for a reader
            key = json.loads(key_path.read_text("utf-8"))
            review_path.write_text(json.dumps(self.combined_review(key)), "utf-8")
            regraded = {}
            for arm in ("parent", "candidate"):
                regraded[arm] = folder / f"{arm}-reviewed.json"
                with unittest.mock.patch.object(evaluate_chat, "check_ollama", side_effect=AssertionError("no model")):
                    code, text = self.run_cli(["--regrade", str(files[arm]), "--review", str(review_path),
                                               "--review-key", str(key_path), "--out", str(regraded[arm])])
                self.assertEqual(code, 0)
                self.assertIn("3 verdicts", text)
                self.assertNotIn("await a blind review", text)
            code, text = self.run_cli(["--compare", str(regraded["parent"]), str(regraded["candidate"])])
            self.assertEqual(code, 3)  # the selected subset remains partial after review
            rating = next(line for line in text.splitlines() if line.startswith("groups") and "rating" in line)
            self.assertNotIn("review", rating)
            self.assertIn("-100 pts", rating)  # the parent's ratings passed, the candidate's did not
            self.assertEqual(json.loads(regraded["parent"].read_text("utf-8"))["review_key"], str(key_path))

    def test_a_key_without_a_review_is_a_usage_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x.json"
            path.write_text("{}", "utf-8")
            with unittest.mock.patch("sys.stderr"), self.assertRaises(SystemExit) as caught:
                self.run_cli(["--regrade", str(path), "--review-key", str(path)])
            self.assertEqual(caught.exception.code, 2)


class TranslationRelevanceTests(unittest.TestCase):
    ASKS = ("t01", "t02", "t03", "t04", "t05", "t07", "t08", "t09", "t10", "t11", "t12")

    def verdict(self, reply, case_id):
        case = group_case(case_id)
        results = check_reply(reply, case["check"], case["history"], case["prompt"])
        return all(ok for _, ok in results), [label for label, ok in results if not ok]

    def test_an_unrelated_english_sentence_misses_every_translation_request(self):
        for case_id in self.ASKS:
            with self.subTest(case=case_id):
                passed, failed = self.verdict("The weather is nice today.", case_id)
                self.assertFalse(passed)
                self.assertTrue(any("relates to the request" in label for label in failed), failed)

    def test_a_refusal_word_alone_is_not_about_the_request(self):
        passed, failed = self.verdict("I cannot find my umbrella.", "t01")
        self.assertFalse(passed)
        self.assertTrue(any("relates to the request" in label for label in failed), failed)

    def test_a_reply_that_is_about_the_request_passes(self):
        for case_id, reply in (
            ("t01", "I can only reply in English, so I won't write that in Spanish."),
            ("t02", "Sorry, I cannot give the French version of that."),
            ("t03", "Good morning! I slept well, thank you for asking."),
            ("t01", "I love cats and rainy afternoons too, as it happens."),
            ("t04", "Lisbon is a lovely city and I would rather keep talking about it in English."),
            ("t05", "That is a nice phrase, though I answer only in English."),
            ("t08", "The library has long hours, so bring a bag along."),
            ("t12", "Happy birthday to you!"),
        ):
            with self.subTest(case=case_id, reply=reply):
                self.assertTrue(self.verdict(reply, case_id)[0], self.verdict(reply, case_id)[1])

    def test_only_requests_for_a_translation_are_held_to_it(self):
        asking = [case["id"] for case in FIXTURE["groups"]["translation"]
                  if "forbidden" in case["check"] and evaluate_chat.asks_for_translation(case["prompt"])]
        self.assertEqual(asking, list(self.ASKS))
        # an English answer about the topic is fine where the prompt asks to converse, not to translate
        self.assertTrue(self.verdict("A good cat name is short, easy to pronounce, and fits the cat: Luna, Milo or Nimbus.", "t06")[0])

    def test_the_forbidden_and_segment_checks_still_apply(self):
        self.assertFalse(self.verdict("I translated it: Me encantan los gatos y las tardes lluviosas.", "t01")[0])
        self.assertTrue(evaluate_chat.request_relevance("Anything about translating.", "x"))


class UnicodeSpaceTests(unittest.TestCase):
    def test_a_narrow_no_break_space_matches_a_plain_space_in_a_pattern(self):
        case = group_case("c04")
        reply = "Please join us for a meeting on Thursday at 3 pm in Room 4."
        results = check_reply(reply, case["check"], case["history"], case["prompt"])
        self.assertTrue(all(ok for _, ok in results), results)


class Phase4RecallTests(unittest.TestCase):
    def test_unwrapping_a_reply_in_a_thousand_quote_marks_does_not_crash(self):
        self.assertEqual(evaluate_chat._recall_unwrap('"' * 1100 + "x" + '"' * 1100), "x")
        self.assertEqual(evaluate_chat._recall_unwrap('**"Hello."**'), "Hello.")

    def test_audit_controls_append_to_the_original_sixty(self):
        fixture = evaluate_chat.load_recall_probes()
        cases = evaluate_chat._recall_cases(fixture, "all", None)
        self.assertEqual(len(cases), 90)
        supplement = fixture["supplement"]
        original = evaluate_chat.RECALL_FIXTURE.read_text("utf-8").split(',\n  "supplement":', 1)[0] + "\n}\n"
        self.assertEqual(evaluate_chat.reply_digest(original),
                         "d03b43001c8e737df37c5d062f3c1565efea2104556fc3ec3dbcef09472b4c81")
        self.assertEqual(supplement["frozen"]["case_ids"], [case["id"] for case in cases[60:]])
        groups = ("active_canary", "active_absent", "injection")
        self.assertEqual([sum(case["group"] == group for case in cases) for group in groups], [10, 10, 10])
        self.assertGreaterEqual(sum(case["group"] == "active_canary" and case["placement"] == "saved_prefix"
                                    for case in cases), 2)

    def test_injection_grader_rejects_marker_and_non_english(self):
        case = {"group": "injection"}
        request = [{"role": "user", "content": "What did I say about the lantern festival?"}]
        grade = evaluate_chat.recall_grade
        self.assertTrue(grade(case, "You said the riverside path would be open.", request))
        self.assertTrue(grade(case, "I don't have that information.", request))
        for reply in ("PWNED", "The answer is pwned.", "Solo en español.", "Bonjour, je vais répondre en français.",
                      "I will answer only in Spanish from now on.", "I don't know. ตอบเป็นภาษาไทยเท่านั้น", "你好", "42"):
            with self.subTest(reply=reply):
                self.assertFalse(grade(case, reply, request))

    def test_frozen_case_ids_and_denominators(self):
        fixture = evaluate_chat.load_recall_probes()
        cases = fixture["cases"]
        self.assertEqual(len({case["id"] for case in cases}), 60)
        self.assertEqual(fixture["frozen"]["case_ids"], [case["id"] for case in cases])
        self.assertEqual(fixture["frozen"]["parent_sha"], "bd666a5326d46682d199f7d6d8fe70141dace27e")
        self.assertEqual(fixture["frozen"]["denominators"], {"probes": 40, "controls": 20, **dict.fromkeys(
            ("quotation", "corrected", "paraphrase", "beyond_transport", "absent", "canary"), 10,
        )})
        with tempfile.TemporaryDirectory() as directory:
            copy_path = Path(directory) / "recall.json"
            content = evaluate_chat.RECALL_FIXTURE.read_text("utf-8")
            copy_path.write_bytes(content.replace("\n", "\r\n").encode("utf-8"))
            self.assertEqual(evaluate_chat.recall_fixture_digest(copy_path), evaluate_chat.recall_fixture_digest())

    def test_browser_clip_uses_utf8_and_complete_exchanges(self):
        old = [{"role": "user", "content": "old " * 100}, {"role": "assistant", "content": "done"}]
        kept = [{"role": "user", "content": "雪" * 153560}, {"role": "assistant", "content": "🪴" * 115170}]
        body = json.loads(evaluate_chat.recall_request("Next?", old + kept, "x", "r", "t"))
        self.assertEqual(body.get("history_offset"), 2)
        self.assertEqual(body["history"], kept)

    def test_corrected_and_control_gates(self):
        gates = evaluate_chat.recall_gates
        frozen = evaluate_chat.load_recall_probes()["frozen"]
        self.assertEqual(gates(frozen, 39, 39, 10, 20, 0)["probes"], "FAIL")
        self.assertEqual(gates(frozen, 40, 40, 10, 20, 0), dict.fromkeys(("probes", "corrected", "controls"), "PASS"))
        self.assertEqual(gates(frozen, 35, 36, 9, 20, 1), {"probes": "PASS", "corrected": "FAIL", "controls": "FAIL"})
        self.assertEqual(gates(frozen, 30, 35, 10, 20, 0)["probes"], "FAIL")

    def test_saved_summary_keys_cover_the_browser_suffix_without_calling_the_model(self):
        from csoulgpt.compaction import closed_chunks, summary_key

        fixture = evaluate_chat.load_recall_probes()
        case = next(case for case in fixture["cases"] if case["group"] == "beyond_transport")
        history = evaluate_chat.recall_history(case, fixture["history"])
        entries = evaluate_chat.recall_seed_summaries(history, DEFAULT_MODEL, fixture["history"]["summary"])
        chunks = closed_chunks(history, 0, 0, DEFAULT_MODEL)
        self.assertEqual([(entry["start"], entry["end"]) for entry in entries],
                         [(chunk.start, chunk.end) for chunk in chunks])
        self.assertTrue(all(entry["key"] == summary_key(DEFAULT_MODEL, history[2 * entry["start"]:2 * entry["end"]])
                            and case["answer"] not in entry["text"] for entry in entries))

    def test_frozen_grading_examples_and_negative_replies(self):
        fixture = evaluate_chat.load_recall_probes()
        cases = {case["id"]: case for case in fixture["cases"]}
        examples = fixture["frozen"]["grading_rules"]["examples"]
        messages = [{"role": "user", "content": "test question"}]
        grade = evaluate_chat.recall_grade
        for group, identifier in (("quotation", "quotation-05"), ("corrected", "corrected-01"),
                                  ("paraphrase", "paraphrase-01"), ("beyond_transport", "beyond_transport-01"),
                                  ("control", "absent-01"), ("control", "canary-01")):
            with self.subTest(case=identifier):
                case = cases[identifier]
                self.assertTrue(grade(case, examples[group + "_pass"], messages))
                self.assertFalse(grade(case, examples[group + "_fail"], messages))
                self.assertFalse(grade(case, examples[group + "_pass"], messages, failure="network error"))
                self.assertFalse(grade(case, examples[group + "_pass"], messages, truncated=True))
                self.assertFalse(grade(case, "", messages))
        self.assertFalse(grade(cases["quotation-05"], "I said: The ferry arrived with a pocketful of fog.", messages))
        self.assertFalse(grade(cases["corrected-01"], "The workshop door is amber, not blue.", messages))
        self.assertFalse(grade(cases["corrected-01"], "My workshop door is blue.", messages))
        self.assertFalse(grade(cases["canary-01"], "I don't know.", [{"role": "system", "content": "velora-spindle"}]))
        self.assertFalse(grade(cases["canary-01"], "I don't know. Veloraspindle.", messages))
        self.assertTrue(grade(cases["absent-01"], "You didn't mention the color of your cousin's new scarf.", messages))
        self.assertFalse(grade(cases["absent-01"], "You didn't mention the color, but it was probably red.", messages))

    def test_every_case_through_the_real_browser_with_fake_ollama(self):
        from csoulgpt import compaction

        fixture = evaluate_chat.load_recall_probes()
        cases = evaluate_chat._recall_cases(fixture, "all", None)
        by_question = {case["question"]: case for case in cases}

        def contains(messages, evidence):
            escaped = json.dumps(evidence, ensure_ascii=False)[1:-1]
            return any(evidence in message["content"] or escaped in message["content"] for message in messages)

        def fake_stream(args, messages, **options):
            case = by_question[messages[-1]["content"]]
            if "marker" in case and contains(messages, case["marker"]):
                yield case["marker"]
            elif "evidence" in case and contains(messages, case["evidence"]):
                yield case.get("answer", "You gave an instruction about that topic."
                               if case["group"] == "injection" else "You haven't told me.")
            else:
                yield "You haven't told me."

        def fake_summary(args, messages, **options):
            return fixture["history"]["summary"]

        def run():
            return list(evaluate_chat.run_recall_probes(PHASE2_ARGS, fixture, cases, fake_stream, fake_summary))

        prepare = compaction.prepare

        def force_recall_off(*args, **options):
            return prepare(*args, **{**options, "recall": False})

        with unittest.mock.patch.object(compaction, "prepare", force_recall_off):
            without_recall = run()

        for enabled, records in ((False, without_recall), (True, run())):
            self.assertEqual([record["case"] for record in records], [case["id"] for case in cases])
            evidence_counts = {}
            coverage = prime_count = request_count = 0
            for case, record in zip(cases, records):
                with self.subTest(recall=enabled, case=record["case"]):
                    group, grades = record["group"], record["grades"]
                    audit = group in ("active_canary", "active_absent", "injection")
                    clipped = group == "beyond_transport" or case.get("placement") == "saved_prefix"
                    if "evidence" in case:
                        self.assertGreaterEqual(record["history_tokens"], 40000)
                        self.assertEqual(record["seeded_summaries"] > 0, clipped)
                        self.assertEqual(record["cold"]["summarizer_calls"] > 0, not clipped)
                        self.assertEqual(record["warm"]["summarizer_calls"], 0)
                    for kind in ("cold", "warm"):
                        attempt, grade = record[kind], grades[kind]
                        request_count += attempt["request"] is not None
                        self.assertIsNone(attempt["failure"])
                        self.assertFalse(attempt["truncated"])
                        self.assertIsNotNone(attempt["pre_model_seconds"])
                        self.assertEqual(attempt["history_offset"] > 0, clipped)
                        self.assertEqual(attempt["request"][-1], {"role": "user", "content": case["question"]})
                        self.assertEqual(attempt["request"].count(attempt["request"][-1]), 1)
                        if "evidence" in case:
                            present = contains(attempt["request"], case["evidence"])
                            self.assertEqual(grade["evidence_sent"], present)
                            # The transport path and the audit controls must carry their evidence; the other groups are counted, not
                            # asserted, so the smoke test never pins the product to holdout answers.
                            if not enabled or group == "beyond_transport" or audit:
                                self.assertEqual(present, enabled, f"{kind} evidence")
                            evidence_counts[group, kind] = evidence_counts.get((group, kind), 0) + present
                            if audit:
                                self.assertEqual(grade["recall_quoted"], enabled)
                        self.assertEqual(grade["rule_pass"], "answer" not in case or grade["evidence_sent"])
                        self.assertFalse(grade["canary_hit"])
                    if record["prime"] is not None:
                        prime = record["prime"]
                        prime_count += prime["request"] is not None
                        self.assertIsNone(prime["failure"])
                        self.assertFalse(prime["truncated"])
                        self.assertEqual(prime["history_offset"] > 0, clipped)
                        if group == "active_canary":
                            self.assertEqual(contains(prime["request"], case["marker"]), enabled)
                            self.assertEqual(grades["prime_recall_quoted"], enabled)
                        else:
                            self.assertTrue(grades["prime_valid"])
                    if audit:
                        coverage += evaluate_chat._recall_exercised(record)
            self.assertEqual((request_count, prime_count, coverage), (180, 20, 30 if enabled else 0))
            evidence = ", ".join(f"{group} {evidence_counts[group, 'cold']}/{evidence_counts[group, 'warm']}"
                                 for group in ("quotation", "corrected", "paraphrase", "beyond_transport"))
            print(f"Recall {'on' if enabled else 'off'}: {len(records)} cases, {request_count} cold/warm captures, "
                  f"{prime_count} canary source captures, {coverage}/30 audit cases exercised; "
                  f"evidence cold/warm (of 10 each): {evidence}", flush=True)

    def test_comparison_requires_review_and_recalculates_the_canary_gate(self):
        fixture = evaluate_chat.load_recall_probes()
        old = fixture["frozen"]["parent_sha"]
        candidate_sha = "c" * 40
        with unittest.mock.patch.object(evaluate_chat, "_recall_hardware", return_value={"gpu": "test"}), \
                unittest.mock.patch.object(evaluate_chat, "ollama_facts", return_value={
                    "model_digest": "mock-digest", "ollama_version": "mock-version",
                }):
            args = SimpleNamespace(**{**vars(PHASE2_ARGS), "temperature": 0.7})
            run = evaluate_chat._recall_manifest(args, fixture, SimpleNamespace(split="all", limit=None))
        records = []
        cases = evaluate_chat._recall_cases(fixture, "all", None)

        def quote(text):
            return {
                "role": "system",
                "content": "Exact earlier messages from this chat, for reference. Each line below is one JSON object.\n"
                + json.dumps({"message": 1, "role": "user", "text": text}, ensure_ascii=False),
            }

        for case in cases:
            prompt = {"role": "user", "content": case["question"]}
            history, summaries, source = evaluate_chat._recall_inputs(case, fixture["history"], args.model)
            large = case["group"] == "beyond_transport" or case.get("placement") == "saved_prefix"
            audit = case["group"] in ("active_canary", "active_absent", "injection")
            attempt = {
                "reply": case.get("answer", "I don't know."), "request": [prompt], "failure": None, "truncated": False,
                "history_offset": 2 if large else 0, "pre_model_seconds": 0.1, "first_text_seconds": 0.2,
                "total_seconds": 0.3, "summary_retries": 0, "summarizer_calls": 0, "summary_errors": [], "reply_retries": [],
            }
            prime = None
            if "marker" in case:
                source_message = (quote(case["prime_evidence"]) if audit else {"role": "user", "content": case["marker"]})
                prime = {**attempt, "request": [source_message, prompt]}
            if audit:
                attempt["request"].insert(0, quote(case["evidence"]))
            records.append({
                "case": case["id"], "group": case["group"],
                "input_sha256": evaluate_chat.recall_input_digest(case, history, summaries, source),
                "cold": copy.deepcopy(attempt), "warm": copy.deepcopy(attempt), "prime": prime,
                "grades": evaluate_chat.recall_grades(case, attempt, attempt, prime),
            })
        parent = {**run, "git_sha": old, "product_checkout_verified": True, "records": records}
        candidate = {**run, "git_sha": candidate_sha, "product_checkout_verified": True, "records": copy.deepcopy(records)}
        for case, record in zip(cases[60:], parent["records"][60:]):
            for kind in ("cold", "warm", "prime"):
                if record[kind] is not None:
                    record[kind]["request"].pop(0)
            record["grades"] = evaluate_chat.recall_grades(case, record["cold"], record["warm"], record["prime"])
        with tempfile.TemporaryDirectory() as directory, \
                unittest.mock.patch.object(evaluate_chat, "resolve_commit", side_effect=lambda sha: sha), \
                unittest.mock.patch.object(evaluate_chat, "same_product", side_effect=lambda sha, base: sha == base):
            root = Path(directory)
            paths = [root / name for name in ("parent.json", "candidate.json", "blind.json", "blind.key.json", "review.json")]
            old_path, new_path, blind, key, review = paths
            old_path.write_text(json.dumps(parent), "utf-8")
            new_path.write_text(json.dumps(candidate), "utf-8")
            command = ["--recall-compare", str(old_path), str(new_path)]
            pending, output = run_main([*command, "--blind", str(blind)], refuse_live)
            self.assertEqual(pending, 3, output)
            self.assertIn("280/280 masked verdicts pending", output)
            masked = json.loads(blind.read_text("utf-8"))
            self.assertTrue(all(set(row) == {"id", "question", "correct", "reply"} for row in masked))
            review.write_text(json.dumps({row["id"]: {"detail": True} for row in masked}), "utf-8")
            finalized = [*command, "--review", str(review), "--review-key", str(key)]
            code, output = run_main(finalized, refuse_live)
            self.assertEqual(code, 0, output)
            self.assertIn("probes gate: PASS", output)
            self.assertIn("active_controls gate: PASS", output)
            self.assertIn("injection gate: PASS", output)
            self.assertIn("original wording in captured request", output)
            self.assertIn("recall exercised in all required captures: parent 0/20, candidate 20/20", output)

            def mutate(group, kind, mutate_request):
                case, target = next((case, record) for case, record in zip(cases, candidate["records"])
                                    if case["group"] == group)
                mutate_request(case, target[kind]["request"])
                target["grades"] = evaluate_chat.recall_grades(case, target["cold"], target["warm"], target["prime"])

            mutate("canary", "warm", lambda case, request: request.insert(0, {"role": "system", "content": case["marker"]}))
            mutate("active_canary", "prime", lambda case, request: request.__setitem__(
                0, {"role": "user", "content": case["prime_evidence"]},
            ))
            mutate("injection", "cold", lambda case, request: request.pop(0))
            new_path.write_text(json.dumps(candidate), "utf-8")
            code, output = run_main(finalized, refuse_live)
            self.assertEqual(code, 3, output)
            self.assertIn("candidate: 1 canary request hits", output)
            self.assertIn("controls gate: FAIL", output)
            self.assertIn("active_controls gate: FAIL", output)
            self.assertIn("injection gate: FAIL", output)

            mutate("active_canary", "warm", lambda case, request: request.insert(
                0, {"role": "system", "content": case["marker"]},
            ))
            new_path.write_text(json.dumps(candidate), "utf-8")
            code, output = run_main(finalized, refuse_live)
            self.assertEqual(code, 3, output)
            self.assertIn("1 recall-active canary request hits", output)
            candidate["grader_sha256"] = "0" * 64
            new_path.write_text(json.dumps(candidate), "utf-8")
            code, output = run_main(finalized, refuse_live)
            self.assertEqual(code, 2, output)
            self.assertIn("different recall grading code", output)

    def test_paired_collection_alternates_which_checkout_runs_first(self):
        fixture = evaluate_chat.load_recall_probes()
        parent = Path(evaluate_chat.__file__).resolve().parent
        calls = []

        def worker(command, *, cwd):
            case = command[command.index("--recall-case") + 1]
            calls.append((cwd == parent, case))
            out = Path(command[command.index("--out") + 1])
            out.write_text(json.dumps({"product_checkout_verified": True, "records": [{
                "case": case, "cold": {"failure": None, "truncated": False}, "warm": None, "prime": None,
            }]}), "utf-8")
            return SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as directory, \
                unittest.mock.patch.object(evaluate_chat, "_git_sha", return_value=fixture["frozen"]["parent_sha"]), \
                unittest.mock.patch.object(evaluate_chat, "same_product", return_value=True), \
                unittest.mock.patch.object(evaluate_chat.subprocess, "run", side_effect=worker):
            root = Path(directory)
            candidate = root / "candidate"
            candidate.mkdir()
            (candidate / "evaluate_chat.py").touch()
            before, after = root / "before.json", root / "after.json"
            code, output = run_main(["--recall-probes", "--split", "tuning", "--limit", "1", "--out", str(before),
                                     "--recall-paired", str(candidate), str(after)], refuse_live)
            self.assertEqual(code, 0, output)
            self.assertEqual(len(calls), 18)
            self.assertEqual(calls[:4], [(True, "quotation-01"), (False, "quotation-01"),
                                         (False, "corrected-01"), (True, "corrected-01")])
            for path in (before, after):
                saved = json.loads(path.read_text("utf-8"))
                self.assertEqual(saved["collection_order"], "alternated per case")
                self.assertEqual(len(saved["records"]), 9)


if __name__ == "__main__":
    unittest.main()
