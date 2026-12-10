import io
import json
import os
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
from knowledge import Passage, EXCERPT_RULE, OPEN_EXCERPT_RULE, build_pack, fts5_available, open_pack, rerank_search, search
from local_chat import DEFAULT_MODEL, ChatError, chat_messages, lookup_messages
from test_knowledge import Embedder, TempDirectory, page, write_dump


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
            "The provided excerpts do not state who discovered the planet.",
            "The excerpts don’t mention the capital.", "The excerpt does not specify it.",
            "These passages didn't give the answer.", "The excerpts do not directly answer this question.",
            "None of the provided excerpts mention a river flowing through Cairo.",
        ):
            self.assertEqual(answer_kind(reply, answers, wrong), "abstain", reply)
        for reply in ("The excerpts say it is Perth.", "Excerpts do matter, and the answer is Perth."):
            self.assertEqual(answer_kind(reply, answers, wrong), "wrong", reply)
        self.assertEqual(answer_kind("The excerpts do not say, but it is Canberra.", answers, wrong), "correct")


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
        patcher = patch.dict(os.environ, {"CSOULGPT_RERANK_MODEL": "off"})  # no test asks a real Ollama
        patcher.start()
        self.addCleanup(patcher.stop)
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

    def rerank_settings(self, embed, **changes):
        return SimpleNamespace(**{
            "embed": embed, "model": "fake-model", "pool": 20, "method": "similarity", "rrf_k": 60,
            "pool_kind": "articles", **changes,
        })

    def test_retrieval_report_without_rerank_has_no_comparison(self):
        report = retrieval_report(self.db, ITEMS)
        self.assertNotIn("rerank", report)
        text = "\n".join(retrieval_lines(report))
        self.assertNotIn("side by side", text)
        self.assertNotIn("Re-ranking", text)
        self.assertTrue(all("answer_in_excerpt" in row for row in report["questions"]))

    def test_retrieval_report_compares_keyword_wide_and_reranked(self):
        embed = Embedder({"Canberra": [1.0, 0.0]})
        report = retrieval_report(self.db, ITEMS, rerank=self.rerank_settings(embed))
        groups = report["rerank"]["groups"]
        self.assertEqual(list(groups), ["Questions", "Translated (zh)"])
        questions = groups["Questions"]
        self.assertEqual(set(questions), {"keyword", "wide keyword", "re-ranked", "depth"})
        capital, river = questions["re-ranked"]
        self.assertEqual((capital["status"], capital["recall"], capital["answer_in_excerpt"]), ("reranked", {1: True, 3: True, 5: True}, True))
        self.assertFalse(river["answer_found"])  # no passage text holds "Volga" ...
        self.assertTrue(river["answer_in_excerpt"])  # ... but the excerpt block names the article "Volga River"
        self.assertEqual(questions["depth"], [1, None])
        self.assertEqual(groups["Translated (zh)"]["re-ranked"][0]["status"], "reranked")  # an empty pool is not a fallback
        # one batched request per question with candidates, even though three limits are reported
        self.assertEqual(len(embed.calls), 2)  # the zh question has no keyword matches
        text = "\n".join(retrieval_lines(report))
        self.assertIn('Re-ranking fake-model: pool 20 articles, fusion similarity', text)
        for label in ("keyword", "wide keyword", "re-ranked"):
            self.assertIn(f"  {label}: answer in top 3", text)
        self.assertIn("answer in excerpt 2/2", text)
        self.assertIn("fallbacks 0/2", text)
        self.assertIn("answer depth: within 3 1/2, within 10 1/2, within 20 1/2, within 30 1/2, within 50 1/2", text)
        self.assertIn("Translated (zh), side by side:", text)
        self.assertIn("Small talk:", text)

    def test_retrieval_report_counts_fallbacks_and_names_the_fusion(self):
        report = retrieval_report(
            self.db, ITEMS[:1], rerank=self.rerank_settings(Embedder(error=RuntimeError("down")), method="rrf", rrf_k=30),
        )
        row = report["rerank"]["groups"]["Questions"]["re-ranked"][0]
        self.assertTrue(row["status"].startswith("fallback"))
        self.assertEqual(row["recall"], report["questions"][0]["recall"])  # a fallback is today's keyword result
        text = "\n".join(retrieval_lines(report))
        self.assertIn("fusion rrf (k 30)", text)
        self.assertIn("fallbacks 1/1", text)

    def test_the_excerpt_check_uses_the_block_the_model_gets(self):
        passages = [Passage(f"Article {i}", "", " ".join(["word"] * 100) + (" Zanzibar" if i == 2 else ""), -1.0) for i in range(3)]
        item = {"answers": ["Zanzibar"]}
        self.assertTrue(evaluate_knowledge._found(passages, item))  # the third passage holds it ...
        self.assertFalse(evaluate_knowledge._in_excerpt(passages, item))  # ... but the 250-word budget cuts it off
        self.assertTrue(evaluate_knowledge._in_excerpt(passages[2:], item))

    def test_lookup_rerank_condition(self):
        calls, events = [], []
        clock = iter(range(0, 1000, 10))
        embed = Embedder()

        def stream(options, messages, **_):
            calls.append(messages)
            events.append("stream")
            yield "Canberra"

        class Embed(Embedder):
            def __call__(inner, inputs):
                events.append("embed")
                next(clock)  # the request takes a tick of its own
                return super().__call__(inputs)

        embed = Embed()
        options = args(embed=embed, pool=20, method="similarity", rrf_k=60, pool_kind="articles")
        with patch.object(evaluate_knowledge, "perf_counter", side_effect=lambda: next(clock)):
            rows = run_answers(
                options, stream, self.db, ITEMS[:1], 1, conditions=("lookup", "lookup-rerank"), emit=lambda line: None,
            )
        lookup, reranked = rows
        self.assertNotIn("rerank", lookup)
        self.assertEqual(reranked["rerank"], "reranked")
        self.assertEqual(calls[0], calls[1])  # the same request, since the fake embed keeps the keyword order here
        self.assertEqual(reranked["titles"], ["Canberra"])
        self.assertEqual(events, ["stream", "embed", "stream"])
        self.assertEqual((lookup["seconds"], reranked["seconds"]), (10, 20))  # the embed request is inside the timing
        found, _ = rerank_search(self.db, ITEMS[0]["question"], embed)
        expected, _ = lookup_messages([], ITEMS[0]["question"], 64, found, model="test-model", language="en")
        self.assertEqual(calls[1], expected)

    def test_lookup_rerank_falls_back_and_is_summarized(self):
        rows = run_answers(
            args(embed=Embedder(error=RuntimeError("down"))), lambda options, messages, **_: iter(["Canberra"]), self.db,
            ITEMS[:1], 1, conditions=("baseline", "lookup-rerank", "lookup"), emit=lambda line: None,
        )
        reranked = next(row for row in rows if row["condition"] == "lookup-rerank")
        self.assertEqual(reranked["rerank"], "fallback: down")
        self.assertEqual(reranked["titles"], next(row for row in rows if row["condition"] == "lookup")["titles"])
        text = "\n".join(summary_lines(rows))
        self.assertIn("lookup-rerank", text)
        self.assertIn("baseline to lookup-rerank", text)
        self.assertIn("test-model, re-ranked lookup keyword fallbacks: 1 of 1 replies", text)
        self.assertEqual(summarize(rows)["counts"]["test-model", "lookup-rerank", "common"]["correct"], 1)

    def test_lookup_rerank_without_an_embed_function_is_plain_lookup(self):
        rows = run_answers(
            args(), lambda options, messages, **_: iter(["Canberra"]), self.db, ITEMS[:1], 1, conditions=("lookup-rerank",),
            emit=lambda line: None,
        )
        self.assertEqual(rows[0]["rerank"], "off")

    def test_command_line_rerank_options(self):
        questions = self.directory / "questions.json"
        questions.write_text(json.dumps({"questions": ITEMS}), encoding="utf-8")
        base = ["--pack", str(self.pack), "--questions", str(questions)]
        embed = Embedder()
        embed.model = "fake"
        seen = []

        def setup(model):
            seen.append(model)
            return (None, "Re-ranking: off.") if model is None else (embed, f"Re-ranking: on ({model}).")

        with patch.object(evaluate_knowledge, "rerank_setup", setup), redirect_stdout(io.StringIO()) as out:
            code = evaluate_knowledge.main([
                *base, "--retrieval-only", "--split", "all", "--rerank-model", "fake", "--pool", "7", "--fusion", "rrf",
                "--rrf-k", "10", "--pool-kind", "passages",
            ])
        self.assertEqual((code, seen), (0, ["fake"]))
        self.assertIn("Re-ranking: on (fake).", out.getvalue())
        self.assertIn("pool 7 passages, fusion rrf (k 10)", out.getvalue())
        self.assertIn("side by side", out.getvalue())
        self.assertEqual(len(embed.calls), 2)  # one request per question that has candidates
        # --pool-kind passages: the query and the two Canberra passages that match, then the one Volga River passage
        self.assertEqual([len(call) for call in embed.calls], [3, 2])

        # 'off' (or the environment) gives today's output
        for argv in (["--rerank-model", "off"], []):
            seen.clear()
            with patch.object(evaluate_knowledge, "rerank_setup", setup), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(evaluate_knowledge.main([*base, "--retrieval-only", *argv]), 0)
            self.assertEqual(seen, [None])
            self.assertNotIn("side by side", out.getvalue())
            self.assertNotIn("Re-ranking", out.getvalue())

    def test_a_missing_model_is_an_error_when_asked_for(self):
        questions = self.directory / "questions.json"
        questions.write_text(json.dumps({"questions": ITEMS}), encoding="utf-8")
        base = ["--pack", str(self.pack), "--questions", str(questions)]
        missing = (None, "Re-ranking: off. Run 'ollama pull gone' to turn it on.")
        with patch.object(evaluate_knowledge, "rerank_setup", return_value=missing), redirect_stderr(io.StringIO()) as errors, \
                self.assertRaises(SystemExit) as stop:
            evaluate_knowledge.main([*base, "--retrieval-only", "--rerank-model", "gone"])
        self.assertEqual(stop.exception.code, 1)
        self.assertIn("ollama pull gone", errors.getvalue())
        # a live lookup-rerank run needs it even without the flag
        with patch.object(evaluate_knowledge, "rerank_setup", return_value=missing), redirect_stderr(io.StringIO()) as errors, \
                patch.dict(os.environ, {"CSOULGPT_RERANK_MODEL": ""}), self.assertRaises(SystemExit) as stop:
            evaluate_knowledge.main([*base, "--out", str(self.directory / "r.jsonl"), "--conditions", "lookup-rerank"])
        self.assertEqual(stop.exception.code, 1)
        self.assertFalse((self.directory / "r.jsonl").exists())
        for bad in (["--pool", "0"], ["--rrf-k", "0"], ["--fusion", "nope"], ["--pool-kind", "nope"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
                evaluate_knowledge.main([*base, "--retrieval-only", *bad])
            self.assertEqual(stop.exception.code, 2)

    def test_command_line_live_lookup_rerank(self):
        questions = self.directory / "questions.json"
        questions.write_text(json.dumps({"questions": ITEMS}), encoding="utf-8")
        embed = Embedder()
        embed.model = "fake"
        seen = []

        def stream(options, messages, **_):
            seen.append(options)
            yield "Canberra"

        out_path = self.directory / "live.jsonl"
        with patch.object(evaluate_knowledge, "rerank_setup", return_value=(embed, "Re-ranking: on (fake).")), \
                patch.object(evaluate_knowledge, "check_ollama", return_value=False), \
                patch.object(evaluate_knowledge, "stream_reply", stream), redirect_stdout(io.StringIO()) as out:
            code = evaluate_knowledge.main([
                "--pack", str(self.pack), "--questions", str(questions), "--repeats", "1", "--out", str(out_path),
                "--conditions", "lookup-rerank", "--rerank-model", "fake", "--pool", "9", "--fusion", "rrf",
            ])
        self.assertEqual(code, 0)
        rows = read_rows(out_path)
        self.assertEqual([row["rerank"] for row in rows], ["reranked"])  # the default split is test: one question
        self.assertEqual((seen[0].pool, seen[0].method, seen[0].pool_kind, seen[0].embed is embed), (9, "rrf", "articles", True))
        self.assertIn("Re-ranking: fake, pool 9 articles, fusion rrf", out.getvalue())
        self.assertIsNone(seen[0].min_similarity)
        self.assertIn("similarity cut-off none", out.getvalue())  # the app keeps every passage

    def test_min_similarity_option(self):
        questions = self.directory / "questions.json"
        questions.write_text(json.dumps({"questions": ITEMS}), encoding="utf-8")
        embed = Embedder()
        embed.model = "fake"
        seen = []

        def stream(options, messages, **_):
            seen.append(options)
            yield "Canberra"

        for value, shown in (("0.45", "0.45"), ("off", "none")):
            seen.clear()
            out_path = self.directory / f"live-{value}.jsonl"
            with patch.object(evaluate_knowledge, "rerank_setup", return_value=(embed, "Re-ranking: on (fake).")), \
                    patch.object(evaluate_knowledge, "check_ollama", return_value=False), \
                    patch.object(evaluate_knowledge, "stream_reply", stream), redirect_stdout(io.StringIO()) as out:
                code = evaluate_knowledge.main([
                    "--pack", str(self.pack), "--questions", str(questions), "--repeats", "1", "--out", str(out_path),
                    "--conditions", "lookup-rerank-noretry", "--rerank-model", "fake", "--min-similarity", value,
                ])
            self.assertEqual(code, 0)
            self.assertIn(f"similarity cut-off {shown}", out.getvalue())
        base = ["--pack", str(self.pack), "--questions", str(questions), "--retrieval-only"]
        for bad in ("nan", "high", "inf", "default"):
            with self.subTest(bad=bad), redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as stop:
                evaluate_knowledge.main([*base, "--min-similarity", bad])
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("--min-similarity", errors.getvalue())

    def test_rerank_conditions_record_similarity_and_take_a_cut_off(self):
        # similarity to the question: Canberra 1.0, every other passage 0.707 (the fake's [0.5, 0.5])
        def stream(options, messages, **_):
            yield "Canberra"

        conditions = ("lookup-rerank", "lookup-rerank-noretry")
        for cutoff, kept in ((None, ["Canberra"]), (1.5, [])):
            with self.subTest(cutoff=cutoff):
                options = args(
                    embed=Embedder(), pool=20, method="similarity", rrf_k=60, pool_kind="articles", min_similarity=cutoff,
                )
                rows = run_answers(options, stream, self.db, ITEMS, 1, conditions=conditions, emit=lambda line: None)
                by_key = {(row["condition"], row["id"]): row for row in rows}
                for condition in conditions:
                    capital = by_key[condition, "capital"]
                    self.assertEqual(capital["titles"], kept)
                    self.assertEqual(capital["similarity"], [1.0] if kept else [])
                    self.assertEqual(capital["top_similarity"], 1.0)
                text = "\n".join(summary_lines(rows))
                self.assertIn(f"test-model, lookup-rerank: {0 if kept else 2} of 2 replies got no excerpt", text)
                self.assertIn("lookup-rerank-noretry ", text)  # the wider condition column keeps the table aligned

    def test_lookup_conditions_retry_like_the_app(self):
        seen = {}

        def stream(options, messages, **keywords):
            seen[len(seen)] = keywords.get("without_excerpts")
            if "on_retry" in keywords:
                keywords["on_retry"]("excerpts_lacking")
            yield "Canberra"

        options = args(embed=Embedder(), pool=20, method="similarity", rrf_k=60, pool_kind="articles", min_similarity=None)
        conditions = ("baseline", "lookup", "lookup-rerank", "lookup-rerank-noretry")
        rows = run_answers(options, stream, self.db, ITEMS[:1], 1, conditions=conditions, emit=lambda line: None)
        by_condition = {row["condition"]: row for row in rows}
        plain = chat_messages([], ITEMS[0]["question"], 64, model="test-model", language="en")
        retried = {condition for condition, row in by_condition.items() if row.get("retry") == "excerpts_lacking"}
        self.assertEqual(retried, {"lookup", "lookup-rerank"})  # "lookup-rerank-noretry" keeps lookup as it was
        self.assertEqual([value for value in seen.values() if value is not None], [plain, plain])
        text = "\n".join(summary_lines(rows))
        self.assertIn("test-model, lookup-rerank: 0 of 1 replies got no excerpt", text)
        self.assertIn("1 were retried without excerpts after saying they do not answer", text)
        self.assertIn(
            "test-model, lookup-rerank-noretry: 0 of 1 replies got no excerpt (no match, or every passage below the cut-off); "
            "0 were retried", text,
        )

    def test_retrieval_report_sweeps_cut_offs(self):
        embed = Embedder({"Canberra": [1.0, 0.0]})
        settings = self.rerank_settings(embed, min_similarity=0.9, cutoffs=(0.5, 0.9, 1.1))
        report = retrieval_report(self.db, ITEMS, rerank=settings)
        capital, river = report["rerank"]["groups"]["Questions"]["re-ranked"]
        self.assertEqual((capital["titles"], capital["empty"]), (["Canberra"], False))
        self.assertEqual((river["titles"], river["empty"]), ([], True))  # 0.707 is under the 0.9 cut-off
        self.assertEqual(capital["sweep"], {0.5: (True, True), 0.9: (True, True), 1.1: (False, False)})
        self.assertEqual(river["sweep"], {0.5: (True, True), 0.9: (False, False), 1.1: (False, False)})
        self.assertEqual(river["similarity"], [0.7071])
        text = "\n".join(retrieval_lines(report))
        self.assertIn("similarity cut-off 0.9", text)
        self.assertIn("no passage left 1/2", text)
        self.assertIn("    cut-off 0.5: a passage left 2/2, answer in excerpt 2/2", text)
        self.assertIn("    cut-off 0.9: a passage left 1/2, answer in excerpt 1/2", text)
        self.assertIn("    cut-off 1.1: a passage left 0/2, answer in excerpt 0/2", text)
        self.assertEqual(len(embed.calls), 2)  # the sweep reuses each question's one request

    def test_condition_order_rotates_and_history_is_fresh(self):
        calls = []

        def stream(options, messages, **_):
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

        def stream(options, messages, **_):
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

        def stream(options, messages, **_):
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

        def stream(options, messages, **_):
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

        def stream(options, messages, **_):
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

        def stream(options, messages, **_):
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
        fresh = load_questions(evaluate_knowledge.QUESTIONS_PATH, "fresh")
        self.assertTrue(test and dev and fresh)
        self.assertEqual(len(everything), len(test) + len(dev) + len(fresh))
        self.assertEqual(len({item["id"] for item in everything}), len(everything))

    def test_every_question_is_well_formed(self):
        for item in load_questions(evaluate_knowledge.QUESTIONS_PATH):
            with self.subTest(item["id"]):
                self.assertIn(item["split"], ("test", "dev", "fresh"))
                self.assertTrue(item["question"].strip())
                self.assertTrue(item["answers"] and all(alias.strip() for alias in item["answers"]))
                self.assertIsInstance(item["wrong"], list)
                self.assertIn("article", item)
                # A known-wrong answer must not also be accepted, or every reply naming it would be "contradictory".
                self.assertFalse(set(map(str.casefold, item["answers"])) & set(map(str.casefold, item["wrong"])))


if __name__ == "__main__":
    unittest.main()
