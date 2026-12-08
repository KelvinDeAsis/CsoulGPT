import io
import json
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import evaluate_knowledge
from evaluate_chat import CASES
from evaluate_knowledge import (
    answer_kind, fold, load_questions, mentions, oracle_passage, read_rows, retrieval_lines, retrieval_report,
    run_answers, summarize, summary_lines,
)
from knowledge import EXCERPT_RULE, OPEN_EXCERPT_RULE, build_pack, fts5_available, open_pack, search
from local_chat import DEFAULT_MODEL, ChatError, lookup_messages
from test_knowledge import TempDirectory, page, write_dump


class ScoringTests(unittest.TestCase):
    def test_fold(self):
        self.assertEqual(fold("Perú – Iceland’s CO₂"), "peru - iceland's co2")

    def test_fold_letters_without_a_decomposition(self):
        self.assertEqual(fold("Łódź złoty Øresund Đorđe Ħal ısı Æsir Œuvre ǿ"), "lodz zloty oresund dorde hal isi aesir oeuvre o")
        self.assertTrue(mentions("The złoty.", "zloty"))
        self.assertTrue(mentions("The Øresund bridge", "Oresund"))
        self.assertTrue(mentions("The Oresund bridge", "Øresund"))

    def test_whole_words_and_accents(self):
        self.assertTrue(mentions("The answer is **Asmara**.", "asmara"))
        self.assertTrue(mentions("It is the _forint_.", "forint"))
        self.assertTrue(mentions("Bogotá is it", "Bogota"))
        self.assertTrue(mentions("Sir Tim Berners‑Lee", "Berners-Lee"))
        self.assertTrue(mentions("Neil\nArmstrong", "Neil Armstrong"))
        self.assertFalse(mentions("The solution", "sol"))
        self.assertFalse(mentions("Australia", "Au"))
        self.assertFalse(mentions("anything", ""))

    def test_numbers_are_not_part_of_longer_numbers(self):
        for text in ("50", "It is 50, I think.", "The number is 50.", "(50)", "No. 50!", "April 26,50"):
            self.assertTrue(mentions(text, "50"), text)
        for text in ("1950", "500", "50.5", "50,000", "2.50", "1,950", "50,5", "ISO50", "50th", "v50x"):
            self.assertFalse(mentions(text, "50"), text)

    def test_answer_kinds(self):
        answers, wrong = ["Canberra"], ["Sydney"]
        self.assertEqual(answer_kind("Canberra.", answers, wrong), "correct")
        self.assertEqual(answer_kind("Canberra, not Sydney.", answers, wrong), "contradictory")
        self.assertEqual(answer_kind("Sydney.", answers, wrong), "wrong")
        self.assertEqual(answer_kind("Perth.", answers, wrong), "wrong")
        self.assertEqual(answer_kind("  \n", answers, wrong), "failed")
        self.assertEqual(answer_kind("I'm not sure, but Canberra.", answers, wrong), "correct")
        for reply in (
            "I don’t know.", "I'm not sure.", "I do not have that information.", "I am not certain.",
            "I can't confirm that.", "I cannot confirm it.",
        ):
            self.assertEqual(answer_kind(reply, answers, wrong), "abstain", reply)


ITEMS = [
    {"id": "capital", "split": "test", "category": "common", "question": "What is the capital of Australia?",
     "answers": ["Canberra"], "wrong": ["Sydney"], "article": "Canberra",
     "translations": {"zh": "澳大利亚的首都是哪里？"}},
    {"id": "river", "split": "dev", "category": "dev", "question": "What is the longest river in Europe?",
     "answers": ["Volga"], "wrong": [], "article": "Volga River"},
]
LEAD = "Canberra is a city in Australia. " + "It has many parks and quiet streets to walk along. " * 8
FIXTURE = (
    page("Canberra", LEAD + "\n== Status ==\nCanberra is the capital. Canberra was chosen.\n== Later ==\nCanberra again."),
    page("Volga River", "A long waterway in Russia."),
    page("?!", "Punctuation title article."),
)


def args(**changes):
    return SimpleNamespace(**{"model": "test-model", "max_tokens": 64, "k": 3, "word_budget": 250, **changes})


@unittest.skipUnless(fts5_available(), "SQLite has no FTS5")
class PackTests(TempDirectory):
    def setUp(self):
        super().setUp()
        self.pack = self.directory / "pack.sqlite"
        build_pack(write_dump(self.directory, pages=FIXTURE), self.pack)
        self.db = open_pack(self.pack)
        self.addCleanup(self.db.close)

    def test_oracle_prefers_the_earliest_passage_with_an_answer(self):
        item = {"article": "Canberra", "answers": ["capital"]}
        self.assertEqual(oracle_passage(self.db, item).section, "Status")
        self.assertEqual(oracle_passage(self.db, {"article": "Canberra", "answers": ["Canberra"]}).section, "")

    def test_oracle_falls_back_to_the_first_passage_or_none(self):
        found = oracle_passage(self.db, {"article": "Volga River", "answers": ["Volga"]})
        self.assertEqual((found.title, found.text), ("Volga River", "A long waterway in Russia."))
        self.assertEqual(oracle_passage(self.db, {"article": "?!", "answers": ["x"]}).title, "?!")
        for missing in ("Volga", "volga river", 'No "such" page'):
            self.assertIsNone(oracle_passage(self.db, {"article": missing, "answers": ["x"]}), missing)

    def test_retrieval_report(self):
        report = retrieval_report(self.db, ITEMS)
        capital, river = report["questions"]
        self.assertEqual(capital["recall"], {1: True, 3: True, 5: True})
        self.assertTrue(capital["answer_found"])
        self.assertFalse(river["answer_found"])
        self.assertEqual(report["translations"]["zh"][0]["recall"], {1: False, 3: False, 5: False})
        self.assertIsNone(report["translations"]["zh"][0]["top_score"])
        self.assertEqual(len(report["small_talk"]), sum(len(prompts) for _, prompts, _ in CASES))
        text = "\n".join(retrieval_lines(report))
        self.assertIn("Questions: article recall @1", text)
        self.assertIn("Translated (zh): article recall @1 0/1", text)
        self.assertIn("Small talk:", text)
        self.assertIn("Factual questions: top score median", text)

    def test_condition_order_rotates_and_history_is_fresh(self):
        calls = []

        def stream(options, messages):
            calls.append(messages)
            yield "Canberra"

        out = self.directory / "replies.jsonl"
        rows = run_answers(args(), stream, self.db, ITEMS, 2, emit=lambda line: None, out_path=out)
        self.assertEqual(
            [row["condition"] for row in rows],
            [
                "baseline", "retrieval", "oracle", "retrieval", "oracle", "baseline",
                "retrieval", "oracle", "baseline", "oracle", "baseline", "retrieval",
            ],
        )
        self.assertEqual(len(calls), 12)
        for row, messages in zip(rows, calls):
            users = [message for message in messages if message["role"] == "user"]
            self.assertEqual(len(users), 1)
            self.assertFalse(any(message["role"] == "assistant" for message in messages))
            question = next(item["question"] for item in ITEMS if item["id"] == row["id"])
            self.assertTrue(users[0]["content"].endswith(question))
            excerpted = row["condition"] != "baseline"
            self.assertEqual(EXCERPT_RULE in messages[0]["content"], excerpted)
            self.assertEqual("End of excerpts." in users[0]["content"], excerpted)
            self.assertEqual(bool(row["titles"]), excerpted)
        self.assertEqual(read_rows(out), rows)
        self.assertEqual(
            set(rows[0]),
            {"id", "split", "category", "condition", "repeat", "model", "reply", "auto", "titles", "seconds"},
        )
        self.assertEqual([row["repeat"] for row in rows], [1] * 6 + [2] * 6)

    def test_failures_are_counted(self):
        def failing(options, messages):
            yield "Canbe"
            raise ChatError("cut off")

        def empty(options, messages):
            yield "  "

        for stream, error in ((failing, "cut off"), (empty, "no answer")):
            rows = run_answers(args(), stream, self.db, ITEMS[:1], 1, emit=lambda line: None)
            self.assertEqual([row["auto"] for row in rows], ["failed"] * 3)
            self.assertIn(error, rows[0]["error"])
            counts = summarize(rows)["counts"]
            self.assertEqual(counts["test-model", "baseline", "common"]["failed"], 1)

    def test_item_without_an_article_skips_only_the_oracle(self):
        item = {**ITEMS[0], "article": None}
        self.assertIsNone(oracle_passage(self.db, item))
        row = retrieval_report(self.db, [item])["questions"][0]
        self.assertEqual(row["recall"], {1: False, 3: False, 5: False})
        calls = []

        def stream(options, messages):
            calls.append(messages)
            yield "Canberra"

        rows = run_answers(args(), stream, self.db, [item], 1, emit=lambda line: None)
        self.assertEqual(
            [(row["condition"], row["auto"]) for row in rows],
            [("baseline", "correct"), ("retrieval", "correct"), ("oracle", "skipped")],
        )
        self.assertEqual(len(calls), 2)
        counts = summarize(rows)["counts"]["test-model", "oracle", "common"]
        self.assertEqual((counts["skipped"], counts["failed"]), (1, 0))

    def test_existing_output_is_not_overwritten(self):
        out = self.directory / "replies.jsonl"
        out.write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            run_answers(args(), None, self.db, ITEMS, 1, out_path=out)
        self.assertEqual(out.read_text(encoding="utf-8"), "keep")

    def test_command_line_retrieval_and_live_run(self):
        questions = self.directory / "questions.json"
        questions.write_text(json.dumps({"questions": ITEMS}), encoding="utf-8")
        base = ["--pack", str(self.pack), "--questions", str(questions)]
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(evaluate_knowledge.main([*base, "--retrieval-only", "--split", "dev"]), 0)
        self.assertIn("Split: dev (1 questions)", out.getvalue())

        seen = []

        def stream(options, messages):
            seen.append(options)
            yield "Canberra"

        replies = self.directory / "live.jsonl"
        with patch.object(evaluate_knowledge, "check_ollama", return_value=True), \
                patch.object(evaluate_knowledge, "stream_reply", stream), redirect_stdout(io.StringIO()):
            self.assertEqual(evaluate_knowledge.main([*base, "--out", str(replies), "--repeats", "1"]), 0)
        self.assertEqual(len(read_rows(replies)), 3)
        options = seen[0]
        self.assertEqual(
            (options.model, options.max_tokens, options.temperature, options.auto_max_tokens, options.think, options.k),
            (DEFAULT_MODEL, 2048, 0.7, True, True, 3),
        )

    def test_open_condition_uses_the_open_rule(self):
        calls = []

        def stream(options, messages):
            calls.append(messages)
            yield "Canberra"

        rows = run_answers(
            args(), stream, self.db, ITEMS[:1], 1, conditions=("baseline", "retrieval-open"), emit=lambda line: None,
        )
        self.assertEqual([row["condition"] for row in rows], ["baseline", "retrieval-open"])
        self.assertNotIn(OPEN_EXCERPT_RULE, calls[0][0]["content"])
        self.assertTrue(calls[1][0]["content"].endswith(" " + OPEN_EXCERPT_RULE))
        self.assertNotIn(EXCERPT_RULE, calls[1][0]["content"])
        self.assertIn("End of excerpts.", calls[1][-1]["content"])
        self.assertEqual(list(summarize(rows)["changes"]["test-model"]), ["retrieval-open"])

    def test_command_line_conditions_and_think(self):
        questions = self.directory / "questions.json"
        questions.write_text(json.dumps({"questions": ITEMS}), encoding="utf-8")
        base = ["--pack", str(self.pack), "--questions", str(questions), "--repeats", "1"]
        seen = []

        def stream(options, messages):
            seen.append(options.think)
            yield "Canberra"

        for think, supported, expected in (("auto", True, True), ("off", True, False), ("on", False, True)):
            seen.clear()
            replies = self.directory / f"{think}.jsonl"
            with patch.object(evaluate_knowledge, "check_ollama", return_value=supported), \
                    patch.object(evaluate_knowledge, "stream_reply", stream), redirect_stdout(io.StringIO()):
                code = evaluate_knowledge.main(
                    [*base, "--out", str(replies), "--think", think, "--conditions", "retrieval-open,baseline"],
                )
            self.assertEqual(code, 0)
            self.assertEqual(seen, [expected, expected])
            self.assertEqual({row["condition"] for row in read_rows(replies)}, {"baseline", "retrieval-open"})
        for bad in ("baseline,nope", "baseline,baseline", ","):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
                evaluate_knowledge.main([*base, "--out", str(self.directory / "x.jsonl"), "--conditions", bad])
            self.assertEqual(stop.exception.code, 2)

    def test_lookup_condition_builds_the_app_messages_and_times_the_search(self):
        calls, events = [], []
        clock = iter(range(0, 1000, 10))

        def stream(options, messages):
            events.append("reply")
            calls.append(messages)
            yield "Canberra"

        def timer():
            events.append("clock")
            return next(clock)

        def searching(db, question, limit):
            events.append(f"search {limit}")
            return search(db, question, limit)

        with patch.object(evaluate_knowledge, "perf_counter", timer), \
                patch.object(evaluate_knowledge, "search", searching):
            rows = run_answers(
                args(k=1, word_budget=1), stream, self.db, ITEMS[:1], 1, conditions=("lookup",), emit=lambda line: None,
            )
        self.assertEqual(events, ["clock", "search 3", "reply", "clock"])
        expected, used = lookup_messages(
            [], ITEMS[0]["question"], 64, search(self.db, ITEMS[0]["question"], 3), model="test-model",
        )
        self.assertEqual(calls, [expected])
        self.assertEqual(rows[0]["titles"], [passage.title for passage in used])
        self.assertTrue(rows[0]["titles"])
        self.assertEqual(rows[0]["seconds"], 10)

    def test_pack_defaults_to_the_app_pack(self):
        questions = self.directory / "questions.json"
        questions.write_text(json.dumps({"questions": ITEMS}), encoding="utf-8")
        base = ["--questions", str(questions), "--retrieval-only"]
        with patch.object(evaluate_knowledge, "find_pack", return_value=self.pack) as find, \
                redirect_stdout(io.StringIO()) as out:
            self.assertEqual(evaluate_knowledge.main(base), 0)
        find.assert_called_once_with(None)
        self.assertIn("Questions: article recall", out.getvalue())
        with patch.object(evaluate_knowledge, "find_pack", return_value=None), \
                redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as stop:
            evaluate_knowledge.main(base)
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("No knowledge pack found", errors.getvalue())

    def test_live_run_needs_an_output_file(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            evaluate_knowledge.main(["--pack", str(self.pack)])
        self.assertEqual(stop.exception.code, 2)


def row(name, condition, auto, repeat=1, **extra):
    return {
        "id": name, "split": "test", "category": "common", "condition": condition, "repeat": repeat,
        "model": "m", "reply": "x", "auto": auto, **extra,
    }


class SummaryTests(TempDirectory):
    def rows(self):
        rows = []
        for name, before, after in (
            ("up", ["wrong", "wrong", "correct"], ["correct", "correct", "wrong"]),
            ("down", ["correct", "correct", "correct"], ["abstain", "contradictory", "correct"]),
            ("flat", ["correct"] * 3, ["correct"] * 3),
        ):
            for repeat, (first, second) in enumerate(zip(before, after), 1):
                rows += [row(name, "baseline", first, repeat), row(name, "retrieval", second, repeat)]
        return rows

    def test_counts_and_paired_change(self):
        summary = summarize(self.rows())
        self.assertEqual(
            summary["changes"]["m"], {"retrieval": {"improved": ["up"], "worsened": ["down"], "same": ["flat"]}},
        )
        self.assertEqual(summary["counts"]["m", "baseline", "common"], {"correct": 7, "wrong": 2})
        self.assertIn("1 improved, 1 worsened, 1 same", "\n".join(summary_lines(self.rows())))

    def test_fractional_scores_show_partial_changes(self):
        rows = [
            row("half", "baseline", "wrong", 1), row("half", "baseline", "wrong", 2),
            row("half", "lookup", "correct", 1), row("half", "lookup", "wrong", 2),
            row("same", "baseline", "correct", 1), row("same", "lookup", "correct", 1),
            row("none", "baseline", "correct", 1), row("none", "oracle", "skipped", 1),
        ]
        summary = summarize(rows)
        self.assertEqual(summary["score_changes"]["m"], {"lookup": {"half": (0, 0.5)}})
        self.assertEqual(summary["scores"], {("m", "baseline"): (2, 3), ("m", "lookup"): (1.5, 2)})
        self.assertEqual(summary["changes"]["m"]["lookup"]["same"], ["half", "same"])
        text = "\n".join(summary_lines(rows))
        self.assertIn("m, baseline summed score: 2 of 3", text)
        self.assertIn("m, lookup summed score: 1.5 of 2", text)
        self.assertIn("m, baseline to lookup (score changes): half 0 -> 0.5", text)

    def test_grade_overrides_auto(self):
        rows = [row("a", "baseline", "wrong", grade="correct"), row("a", "retrieval", "correct", grade="wrong")]
        self.assertEqual(summarize(rows)["changes"]["m"]["retrieval"]["worsened"], ["a"])
        path = self.directory / "graded.jsonl"
        path.write_text("".join(json.dumps(entry) + "\n" for entry in rows), encoding="utf-8")
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(evaluate_knowledge.main(["--grade-file", str(path)]), 0)
        self.assertIn("1 worsened", out.getvalue())

    def test_unknown_grade_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown grade"):
            summarize([row("a", "baseline", "wrong", grade="corect")])


class QuestionFileTests(unittest.TestCase):
    def test_splits(self):
        everything = load_questions(evaluate_knowledge.QUESTIONS_PATH)
        test = load_questions(evaluate_knowledge.QUESTIONS_PATH, "test")
        dev = load_questions(evaluate_knowledge.QUESTIONS_PATH, "dev")
        self.assertTrue(test and dev)
        self.assertEqual(len(everything), len(test) + len(dev))
        self.assertEqual(len({item["id"] for item in everything}), len(everything))


if __name__ == "__main__":
    unittest.main()
