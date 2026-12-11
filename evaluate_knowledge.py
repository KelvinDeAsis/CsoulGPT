"""Measure offline knowledge lookup on the fixed factual questions.

    python -B evaluate_knowledge.py --pack PACK --retrieval-only
    python -B evaluate_knowledge.py --pack PACK --out replies.jsonl
    python -B evaluate_knowledge.py --grade-file replies.jsonl

--retrieval-only needs no model: it reports whether search finds each question's article and answer.
A live run asks local Ollama each question without excerpts (baseline), with searched excerpts
(retrieval) and with the best passage of the expected article (oracle), and writes one JSON line per
reply. The "lookup" condition builds each request as the app does for /lookup and the browser button
(3 passages, the default word budget, so --k and --word-budget do not apply) and times the search too.
"lookup-rerank" does the same with the keyword candidates re-ranked by an embedding model (see --rerank-model, --pool,
--fusion, --rrf-k, --pool-kind). Both retry a reply that only says the excerpts do not answer once without them, as the
app does; "lookup-rerank-noretry" is re-ranked lookup without that retry, as before December 11, 2026.
--min-similarity leaves out re-ranked passages below a cut-off, an experiment the app does not use. With
--retrieval-only and re-ranking on, the report compares keyword search, a wider keyword search (a control that uses no
embeddings) and re-ranked search, and shows what each cut-off in the sweep would leave.
--pack defaults to the pack the app would use. The automatic grades only match answer words, so review them: add a "grade" field to a line
to override its "auto" grade, then recompute the summary with --grade-file.
"""

import argparse
import json
import math
import os
import re
import sys
import unicodedata
from collections import Counter
from contextlib import closing
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

from evaluate_chat import CASES, shorten
from knowledge import (
    EXCERPT_RULE, NO_PACK, OPEN_EXCERPT_RULE, RERANK_METHOD, RERANK_METHODS, RERANK_POOL, RRF_K, Passage, PackError,
    cosine, embedding_inputs, find_pack, fit_excerpts, open_pack, passage_pool, rerank_search, search, valid_vectors,
    with_excerpts,
)
from local_chat import (
    DEFAULT_MAX_TOKENS, DEFAULT_MODEL, EMPTY_REPLY, RERANK_ENV, ChatError, chat_messages, check_ollama, lookup_messages,
    rerank_model, rerank_setup, stream_reply,
)


QUESTIONS_PATH = Path(__file__).with_name("knowledge_questions.json")
CONDITIONS = ("baseline", "retrieval", "retrieval-open", "oracle", "lookup", "lookup-rerank", "lookup-rerank-noretry")
RERANK_CONDITIONS = ("lookup-rerank", "lookup-rerank-noretry")
# Conditions that, as the app does, retry a reply that only says the excerpts do not answer once without them.
RETRY_CONDITIONS = ("lookup", "lookup-rerank")
DEFAULT_CONDITIONS = ("baseline", "retrieval", "oracle")
# Conditions that add excerpts after chat_messages(), with the rule each adds to the system prompt.
RETRIEVAL_CONDITIONS = {"retrieval": EXCERPT_RULE, "retrieval-open": OPEN_EXCERPT_RULE, "oracle": EXCERPT_RULE}
KINDS = ("correct", "contradictory", "wrong", "abstain", "failed", "skipped")
ANSWER_DEPTH = 3  # how many top passages are searched for an answer in the retrieval report
DEPTHS = (3, 10, 20, 30, 50)  # "answer depth": the answer within the first N articles of a keyword search
POOL_KINDS = ("articles", "passages")
CUTOFF_SWEEP = (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6)  # similarity cut-offs the retrieval report compares
SPLITS = ("test", "dev", "fresh", "all")

_PUNCTUATION = str.maketrans({
    **{mark: "-" for mark in "‐‑‒–—―−"},
    **{mark: "'" for mark in "‘’‛ʼ′`´"},
})
# Letters that NFKD does not split into a plain letter and an accent.
_UNDECOMPOSED = str.maketrans({"ł": "l", "ø": "o", "đ": "d", "ħ": "h", "ı": "i", "æ": "ae", "œ": "oe"})
_NUMBER = re.compile(r"\d[\d.,]*")
_ABSTAIN = re.compile(
    r"\bi (?:do not|don't|dont) (?:know|have)\b"
    r"|\b(?:excerpts?|passages?) (?:do|does|did)(?: not|n't) (?:\w+ ){0,3}?"
    r"(?:say|state|specify|mention|provide|give|contain|include|answer|explain|tell|list|name|identify)\b"
    r"|\bnone of the (?:\w+ )?(?:excerpts|passages) (?:\w+ ){0,2}?"
    r"(?:say|state|specify|mention|provide|give|contain|include|answer|explain|tell|list|name|identify)"
    r"|\bi(?:'m| am) (?:not (?:entirely |completely |totally |100% )?(?:sure|certain)|unsure)\b"
    r"|\bnot certain\b"
    r"|\bi (?:can't|cannot|can not) confirm\b"
)


# Scoring.

def fold(text):
    """Casefold, strip accents and use plain dashes and apostrophes."""
    text = unicodedata.normalize("NFKD", text.translate(_PUNCTUATION).casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return text.translate(_UNDECOMPOSED).translate(_PUNCTUATION)


def mentions(text, alias):
    """Report whether the text holds the alias as whole words, ignoring case and accents.

    A number must not be part of a longer number or word: "50" is not in "1950", "2.50", "50.5",
    "50,000" or "ISO50". A comma before it is allowed, as in "April 26,1986".
    """
    alias = fold(alias).strip()
    if not alias:
        return False
    if _NUMBER.fullmatch(alias):
        pattern = rf"(?<![^\W_])(?<!\d\.){re.escape(alias)}(?![.,]?\d)(?![^\W_])"
    else:
        words = r"\s+".join(map(re.escape, alias.split()))
        pattern = rf"(?<![^\W_]){words}(?![^\W_])"  # underscores are Markdown, not part of a word
    return re.search(pattern, fold(text)) is not None


def answer_kind(reply, answers, wrong):
    """Return "correct", "contradictory", "wrong", "abstain" or "failed" for one reply."""
    if not reply.strip():
        return "failed"
    if any(mentions(reply, alias) for alias in answers):
        return "contradictory" if any(mentions(reply, alias) for alias in wrong) else "correct"
    return "abstain" if _ABSTAIN.search(fold(reply)) else "wrong"


# Retrieval.

def oracle_passage(db, item):
    """Return the expected article's earliest passage that mentions an answer, else its first; None if missing."""
    title = item["article"]
    if title is None:  # no article in the pack holds the answer
        return None
    query = "SELECT title, section, body FROM passages WHERE {} ORDER BY rowid"
    phrase = 'title : "' + title.replace('"', '""') + '"'
    rows = db.execute(query.format("passages MATCH ? AND title = ?"), (phrase, title)).fetchall()
    if not rows:  # a title with no indexed words
        rows = db.execute(query.format("title = ?"), (title,)).fetchall()
    if not rows:
        return None
    chosen = next((row for row in rows if any(mentions(row[2], alias) for alias in item["answers"])), rows[0])
    return Passage(*chosen, 0.0)


def _in_excerpt(passages, item):
    """Report whether an answer is inside the excerpt block the model would actually get for these passages."""
    block = fit_excerpts(passages)[0]
    return any(mentions(block, alias) for alias in item["answers"])


def _found(passages, item):
    return any(mentions(passage.text, alias) for passage in passages for alias in item["answers"])


def _retrieve(db, item, question, limits):
    start = perf_counter()
    found = search(db, question, ANSWER_DEPTH)
    seconds = perf_counter() - start
    # Each limit is searched on its own, because the limit sets how many candidates are re-ranked.
    titles = {limit: [passage.title for passage in search(db, question, limit)] for limit in limits}
    return {
        "id": item["id"],
        "category": item["category"],
        "titles": titles[max(limits)],
        "recall": {limit: item["article"] in titles[limit] for limit in limits},
        "answer_found": _found(found, item),
        "answer_in_excerpt": _in_excerpt(found, item),
        "top_score": found[0].score if found else None,
        "seconds": seconds,
    }


class _CachedEmbed:
    """Remember each embedding result (or failure) of one run, so asking again costs no request."""

    def __init__(self, embed):
        self.embed = embed
        self.model = getattr(embed, "model", None)
        self.results = {}

    def __call__(self, inputs):
        key = tuple(inputs)
        if key not in self.results:
            try:
                self.results[key] = (self.embed(inputs), None)
            except Exception as error:
                self.results[key] = (None, error)
        vectors, error = self.results[key]
        if error is not None:
            raise error
        return vectors


def _candidate_similarities(db, question, embed, pool, pool_kind, model):
    """Return {passage: cosine similarity to the question} for the candidates re-ranking scores; {} if it cannot."""
    candidates = passage_pool(db, question, pool) if pool_kind == "passages" else search(db, question, pool)
    if not candidates:
        return {}
    try:
        inputs = embedding_inputs(model or getattr(embed, "model", "") or "", question, candidates)
        vectors = embed(inputs)
    except Exception:
        return {}
    if not valid_vectors(vectors, len(inputs)):
        return {}
    return {passage: cosine(vectors[0], vector) for passage, vector in zip(candidates, vectors[1:])}


def _retrieve_wide(db, item, question, limits, pool):
    start = perf_counter()
    wide = search(db, question, pool)
    seconds = perf_counter() - start
    top = wide[:ANSWER_DEPTH]
    return {
        "id": item["id"], "category": item["category"],
        "titles": [passage.title for passage in wide[:max(limits)]],
        "recall": {limit: item["article"] in [passage.title for passage in wide[:limit]] for limit in limits},
        "answer_found": _found(top, item), "answer_in_excerpt": _in_excerpt(top, item), "seconds": seconds,
        "status": "wide",
    }


def _retrieve_reranked(db, item, question, limits, rerank):
    options = dict(
        pool=rerank.pool, method=rerank.method, rrf_k=rerank.rrf_k, pool_kind=rerank.pool_kind, model=rerank.model,
    )
    cutoff = getattr(rerank, "min_similarity", None)
    embed = _CachedEmbed(rerank.embed)
    # The first call is the timed one and makes the only request; the other limits reuse its embeddings.
    start = perf_counter()
    top, status = rerank_search(db, question, embed, ANSWER_DEPTH, min_similarity=cutoff, **options)
    seconds = perf_counter() - start
    titles = {ANSWER_DEPTH: [passage.title for passage in top]}
    for limit in limits:
        if limit != ANSWER_DEPTH:
            found = rerank_search(db, question, embed, limit, min_similarity=cutoff, **options)[0]
            titles[limit] = [passage.title for passage in found]
    # What each cut-off in the sweep would leave of the uncut top passages: (any passage left, answer in excerpt).
    uncut = rerank_search(db, question, embed, ANSWER_DEPTH, **options)[0]
    scores = _candidate_similarities(db, question, embed, rerank.pool, rerank.pool_kind, rerank.model)
    sweep = {}
    if not status.startswith("fallback"):
        for value in getattr(rerank, "cutoffs", ()):
            kept = [passage for passage in uncut if scores.get(passage, float("-inf")) >= value]
            sweep[value] = (bool(kept), _in_excerpt(kept, item))
    return {
        "id": item["id"], "category": item["category"],
        "titles": titles[max(limits)] if max(limits) in titles else titles[ANSWER_DEPTH],
        "recall": {limit: item["article"] in titles.get(limit, titles[ANSWER_DEPTH]) for limit in limits},
        "answer_found": _found(top, item), "answer_in_excerpt": _in_excerpt(top, item), "seconds": seconds,
        "status": status, "empty": not top, "sweep": sweep,
        "similarity": [round(scores[passage], 4) for passage in uncut if passage in scores],
        "answer_flags": [_found([passage], item) for passage in uncut],
    }


def _depth(db, item, question):
    """Return the 1-based article rank in search(question, max depth) where an answer first appears, or None."""
    for rank, passage in enumerate(search(db, question, max(DEPTHS)), 1):
        if any(mentions(passage.text, alias) for alias in item["answers"]):
            return rank
    return None


def retrieval_report(db, items, limits=(1, 3, 5), rerank=None):
    """Search every question, its translations and the small-talk prompts of the fixed chat cases.

    With `rerank` (a namespace with embed, model, pool, method, rrf_k and pool_kind), the report also holds
    "rerank": for the questions and each language, rows for "keyword", "wide keyword" (search of `pool` articles,
    cut to the same size, with no embeddings) and "re-ranked", plus the answer depth of each question.
    """
    questions = [_retrieve(db, item, item["question"], limits) for item in items]
    translations = {}
    for item in items:
        for language, question in item.get("translations", {}).items():
            translations.setdefault(language, []).append(_retrieve(db, item, question, limits))
    small_talk = []
    for _, prompts, _ in CASES:
        for prompt in prompts:
            found = search(db, prompt, ANSWER_DEPTH)
            small_talk.append({"prompt": prompt, "top_score": found[0].score if found else None})
    report = {"limits": tuple(limits), "questions": questions, "translations": translations, "small_talk": small_talk}
    if rerank is not None:
        groups = {"Questions": [(item, item["question"]) for item in items]}
        for language in translations:
            groups[f"Translated ({language})"] = [
                (item, item["translations"][language]) for item in items if language in item.get("translations", {})
            ]
        keyword = {"Questions": questions, **{f"Translated ({language})": rows for language, rows in translations.items()}}
        report["rerank"] = {
            "settings": rerank,
            "groups": {
                label: {
                    "keyword": keyword[label],
                    "wide keyword": [_retrieve_wide(db, item, question, limits, rerank.pool) for item, question in pairs],
                    "re-ranked": [_retrieve_reranked(db, item, question, limits, rerank) for item, question in pairs],
                    "depth": [_depth(db, item, question) for item, question in pairs],
                }
                for label, pairs in groups.items()
            },
        }
    return report


def _score_text(rows):
    scores = [row["top_score"] for row in rows if row["top_score"] is not None]
    if not scores:
        return "no top scores"
    return f"top score median {median(scores):.2f}, min {min(scores):.2f}, max {max(scores):.2f}"


def _recall_line(label, rows, limits):
    recall = ", ".join(f"@{limit} {sum(row['recall'][limit] for row in rows)}/{len(rows)}" for limit in limits)
    times = [row["seconds"] * 1000 for row in rows]
    return (
        f"{label}: article recall {recall}; answer in top {ANSWER_DEPTH} "
        f"{sum(row['answer_found'] for row in rows)}/{len(rows)}; query ms median {median(times):.1f}, max {max(times):.1f}"
    )


def _mode_line(mode, rows, limits):
    recall = ", ".join(f"@{limit} {sum(row['recall'][limit] for row in rows)}/{len(rows)}" for limit in limits)
    times = [row["seconds"] * 1000 for row in rows]
    line = (
        f"  {mode}: answer in top {ANSWER_DEPTH} {sum(row['answer_found'] for row in rows)}/{len(rows)}; "
        f"answer in excerpt {sum(row['answer_in_excerpt'] for row in rows)}/{len(rows)}; article recall {recall}; "
        f"ms median {median(times):.1f}, max {max(times):.1f}"
    )
    if mode == "re-ranked":
        line += (
            f"; no passage left {sum(row.get('empty', False) for row in rows)}/{len(rows)}"
            f"; fallbacks {sum(row['status'].startswith('fallback') for row in rows)}/{len(rows)}"
        )
    return line


def _sweep_lines(rows):
    """Return one line per swept cut-off: questions that keep a passage and answers still in the excerpt."""
    values = sorted({value for row in rows for value in row.get("sweep", {})})
    lines = []
    for value in values:
        swept = [row["sweep"][value] for row in rows if value in row.get("sweep", {})]
        lines.append(
            f"    cut-off {value:g}: a passage left {sum(kept for kept, _ in swept)}/{len(swept)}, "
            f"answer in excerpt {sum(answer for _, answer in swept)}/{len(swept)}"
        )
    return lines


def _rerank_lines(rerank, limits):
    settings = rerank["settings"]
    fusion = settings.method + (f" (k {settings.rrf_k:g})" if settings.method == "rrf" else "")
    cutoff = getattr(settings, "min_similarity", None)
    lines = [
        f"Re-ranking {settings.model}: pool {settings.pool} {settings.pool_kind}, fusion {fusion}, "
        f"similarity cut-off {'none' if cutoff is None else f'{cutoff:g}'}; "
        '"excerpt" is the block the model gets (250-word budget); "wide keyword" is search(pool)[:n], no embeddings'
    ]
    for label, group in rerank["groups"].items():
        if not group["keyword"]:
            continue
        lines.append(f"{label}, side by side:")
        lines.extend(_mode_line(mode, group[mode], limits) for mode in ("keyword", "wide keyword", "re-ranked"))
        sweep = _sweep_lines(group["re-ranked"])
        if sweep:
            lines.append("  similarity cut-offs, applied to the uncut re-ranked top passages:")
            lines.extend(sweep)
        depths = group["depth"]
        lines.append(
            "  answer depth: "
            + ", ".join(f"within {n} {sum(rank is not None and rank <= n for rank in depths)}/{len(depths)}" for n in DEPTHS)
        )
    return lines


def retrieval_lines(report):
    limits = report["limits"]
    questions = report["questions"]
    lines = []
    if questions:
        lines.append(_recall_line("Questions", questions, limits))
        categories = list(dict.fromkeys(row["category"] for row in questions))
        if len(categories) > 1:
            lines.extend(
                _recall_line(f"  {category}", [row for row in questions if row["category"] == category], limits)
                for category in categories
            )
        deepest = max(limits)
        lines.extend(
            f"  missed @{deepest}: {row['id']} (got {', '.join(row['titles']) or 'nothing'})"
            for row in questions if not row["recall"][deepest]
        )
        lines.extend(
            f"  no answer in top {ANSWER_DEPTH}: {row['id']}" for row in questions if not row["answer_found"]
        )
    lines.extend(
        _recall_line(f"Translated ({language})", rows, limits) for language, rows in report["translations"].items()
    )
    if "rerank" in report:
        lines.extend(_rerank_lines(report["rerank"], limits))
    small_talk = report["small_talk"]
    hits = sum(row["top_score"] is not None for row in small_talk)
    lines.append(f"Small talk: {hits}/{len(small_talk)} prompts return a hit; {_score_text(small_talk)}")
    lines.append(f"Factual questions: {_score_text(questions)} (bm25: lower is a better match)")
    return lines


# Live answers.

def run_answers(args, stream, db, items, repeats, conditions=DEFAULT_CONDITIONS, emit=lambda line: print(line, flush=True),
                out_path=None):
    """Ask every question under every condition `repeats` times and return one row per reply.

    Each call starts a fresh chat. The condition order rotates so none is always first. A failed or
    empty reply is kept as a "failed" row, and an oracle call without an expected passage is not made
    but kept as a "skipped" row. With out_path, rows are also written to a new JSONL file.
    """
    rows = []
    out = open(out_path, "x", encoding="utf-8") if out_path is not None else None
    try:
        for repeat in range(repeats):
            for index, item in enumerate(items):
                shift = (repeat + index) % len(conditions)
                for condition in (*conditions[shift:], *conditions[:shift]):
                    row = _answer(args, stream, db, item, condition)
                    row = {
                        "id": item["id"], "split": item["split"], "category": item["category"],
                        "condition": condition, "repeat": repeat + 1, "model": args.model, **row,
                    }
                    rows.append(row)
                    if out is not None:
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                        out.flush()
                    detail = row.get("error") or shorten(row["reply"])
                    emit(
                        f"Run {repeat + 1}/{repeats}, {item['id']}, {condition} [{row['auto']}] "
                        f"{row['seconds']:.1f} s: {detail}"
                    )
    finally:
        if out is not None:
            out.close()
    return rows


def _answer(args, stream, db, item, condition):
    question = item["question"]
    start = None
    passages = []
    status = None
    embed = None
    if condition == "lookup":
        start = perf_counter()  # the app searches while the user waits
        messages, passages = lookup_messages(
            [], question, args.max_tokens, search(db, question, 3), model=args.model, language="en",
        )
    elif condition in RERANK_CONDITIONS:
        embed = getattr(args, "embed", None)
        embed = _CachedEmbed(embed) if embed is not None else None  # so the similarity record costs no request
        cutoff = getattr(args, "min_similarity", None)
        options = dict(
            pool=getattr(args, "pool", RERANK_POOL), pool_kind=getattr(args, "pool_kind", "articles"),
            model=getattr(args, "rerank_model", None),
        )
        start = perf_counter()  # search and the embedding request both happen while the user waits
        found, status = rerank_search(
            db, question, embed, 3, method=getattr(args, "method", RERANK_METHOD), rrf_k=getattr(args, "rrf_k", RRF_K),
            min_similarity=cutoff, **options,
        )
        messages, passages = lookup_messages([], question, args.max_tokens, found, model=args.model, language="en")
    else:
        messages = chat_messages([], question, args.max_tokens, model=args.model, language="en")
    if condition in ("retrieval", "retrieval-open"):
        passages = search(db, question, args.k)
    elif condition == "oracle":
        passage = oracle_passage(db, item)
        if passage is None:
            return {"reply": "", "auto": "skipped", "titles": [], "seconds": 0.0}
        passages = [passage]
    if condition in RETRIEVAL_CONDITIONS:
        messages = with_excerpts(messages, passages, args.word_budget, RETRIEVAL_CONDITIONS[condition])
    chunks = []
    error = None
    retries = []
    retry = {}
    if condition in RETRY_CONDITIONS and passages:
        # As in the app: a reply that only says the excerpts do not answer is retried once without them.
        retry = {
            "without_excerpts": chat_messages([], question, args.max_tokens, model=args.model, language="en"),
            "on_retry": retries.append,
        }
    if start is None:
        start = perf_counter()
    try:
        chunks.extend(stream(args, messages, **retry))
        if not "".join(chunks).strip():
            raise ChatError(EMPTY_REPLY)
    except ChatError as failure:
        error = str(failure)
    seconds = perf_counter() - start
    reply = "".join(chunks).strip()
    row = {
        "reply": reply,
        "auto": "failed" if error else answer_kind(reply, item["answers"], item["wrong"]),
        "titles": [passage.title for passage in passages],
        "seconds": round(seconds, 3),
    }
    if retries:
        row["retry"] = retries[0]
    if status is not None:
        row["rerank"] = status
        if embed is not None and not status.startswith("fallback"):
            scores = _candidate_similarities(db, question, embed, **options)
            row["similarity"] = [round(scores[passage], 4) for passage in passages if passage in scores]
            row["top_similarity"] = round(max(scores.values()), 4) if scores else None
    if error:
        row["error"] = error
    return row


# Summary.

def row_kind(row):
    """Return the manual "grade" of a row when it has one, else its "auto" grade."""
    kind = row.get("grade") or row["auto"]
    if kind not in KINDS:
        raise ValueError(f"Unknown grade {kind!r} for {row.get('id')}; use one of {', '.join(KINDS)}.")
    return kind


def summarize(rows):
    """Return counts per (model, condition, category) and each model's paired changes from baseline.

    In "changes", a question counts as correct under a condition when more than half of its repeats
    are correct. A question's score is the fraction of its repeats that are correct, leaving out
    skipped calls: "scores" sums it per (model, condition) as (total, questions), and
    "score_changes" holds (baseline, condition) scores for each question where they differ.
    """
    counts = {}
    results = {}  # model -> id -> condition -> [correct per repeat]
    made = {}  # model -> id -> condition -> [correct per repeat that was not skipped]
    for row in rows:
        kind = row_kind(row)
        counts.setdefault((row["model"], row["condition"], row["category"]), Counter())[kind] += 1
        question = results.setdefault(row["model"], {}).setdefault(row["id"], {})
        question.setdefault(row["condition"], []).append(kind == "correct")
        if kind != "skipped":
            question = made.setdefault(row["model"], {}).setdefault(row["id"], {})
            question.setdefault(row["condition"], []).append(kind == "correct")
    targets = [condition for condition in CONDITIONS if condition != "baseline"]
    scores = {}
    score_changes = {}  # model -> condition -> id -> (baseline score, condition score)
    for model, questions in made.items():
        fractions = {
            name: {condition: sum(correct) / len(correct) for condition, correct in by_condition.items()}
            for name, by_condition in questions.items()
        }
        for by_condition in fractions.values():
            for condition, score in by_condition.items():
                total, count = scores.get((model, condition), (0, 0))
                scores[model, condition] = (total + score, count + 1)
        for target in targets:
            paired = {
                name: (by_condition["baseline"], by_condition[target])
                for name, by_condition in fractions.items()
                if "baseline" in by_condition and target in by_condition
            }
            if paired:
                score_changes.setdefault(model, {})[target] = {
                    name: pair for name, pair in paired.items() if pair[0] != pair[1]
                }
    changes = {}  # model -> condition -> change from baseline
    for model, questions in results.items():
        for target in targets:
            change = {"improved": [], "worsened": [], "same": []}
            for name, by_condition in questions.items():
                if "baseline" not in by_condition or target not in by_condition:
                    continue
                before, after = (
                    2 * sum(by_condition[condition]) > len(by_condition[condition])
                    for condition in ("baseline", target)
                )
                change["same" if before == after else "improved" if after else "worsened"].append(name)
            if any(change.values()):
                changes.setdefault(model, {})[target] = change
    return {"counts": counts, "changes": changes, "scores": scores, "score_changes": score_changes}


def summary_lines(rows):
    summary = summarize(rows)
    row = "{:<20}{:<19}{:<10}" + "{:>15}" * len(KINDS) + "{:>7}"
    lines = ["", row.format("Model", "Condition", "Category", *(kind.title() for kind in KINDS), "Total")]
    order = {condition: index for index, condition in enumerate(CONDITIONS)}
    for key in sorted(summary["counts"], key=lambda key: (key[0], order.get(key[1], len(order)), key[2])):
        counts = summary["counts"][key]
        lines.append(row.format(*key, *(counts[kind] for kind in KINDS), sum(counts.values())))
    for model, by_target in summary["changes"].items():
        for target, change in by_target.items():
            lines.append(
                f"{model}, baseline to {target} (majority correct per question): "
                + ", ".join(f"{len(names)} {label}" for label, names in change.items())
            )
            lines.extend(
                f"  {label}: {', '.join(change[label])}" for label in ("improved", "worsened") if change[label]
            )
    fallbacks = Counter()
    reranked = Counter()
    for row in rows:
        if "rerank" in row:
            reranked[row["model"]] += 1
            fallbacks[row["model"]] += row["rerank"].startswith("fallback")
    for model in reranked:
        lines.append(f"{model}, re-ranked lookup keyword fallbacks: {fallbacks[model]} of {reranked[model]} replies")
    bare = Counter()
    looked = Counter()
    retried = Counter()
    for row in rows:
        if row["condition"].startswith("lookup") and row_kind(row) != "skipped":
            key = row["model"], row["condition"]
            looked[key] += 1
            bare[key] += not row.get("titles")
            retried[key] += row.get("retry") == "excerpts_lacking"
    for key in sorted(looked, key=lambda key: (key[0], order.get(key[1], len(order)))):
        lines.append(
            f"{key[0]}, {key[1]}: {bare[key]} of {looked[key]} replies got no excerpt (no match, or every passage "
            f"below the cut-off); {retried[key]} were retried without excerpts after saying they do not answer"
        )
    for model, condition in sorted(summary["scores"], key=lambda key: (key[0], order.get(key[1], len(order)))):
        total, count = summary["scores"][model, condition]
        lines.append(f"{model}, {condition} summed score: {round(total, 2):g} of {count}")
    for model, by_target in summary["score_changes"].items():
        for target, changed in by_target.items():
            detail = ", ".join(
                f"{name} {round(before, 2):g} -> {round(after, 2):g}" for name, (before, after) in changed.items()
            )
            lines.append(f"{model}, baseline to {target} (score changes): {detail or 'none'}")
    return lines


# Command line.

def _cutoff_value(text):
    """argparse type for --min-similarity: 'off' (None) or a finite number."""
    if text == "off":
        return None
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"use 'off' or a number, not {text!r}")
    return value


def load_questions(path, split="all"):
    items = json.loads(Path(path).read_text(encoding="utf-8"))["questions"]
    return [item for item in items if split == "all" or item["split"] == split]


def read_rows(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--pack", help="Knowledge pack to search (default: CSOULGPT_PACK, else the newest one in the packs folder).",
    )
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--retrieval-only", action="store_true", help="Measure search only; no model is used.")
    parser.add_argument("--repeats", type=int, default=3, metavar="N")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--k", type=int, default=3, help="Passages given to the model in the retrieval conditions.")
    parser.add_argument("--word-budget", type=int, default=250, help="Most words of excerpt text per question.")
    parser.add_argument("--out", help="New JSONL file for the replies (required for a live run).")
    parser.add_argument("--questions", default=QUESTIONS_PATH)
    parser.add_argument("--grade-file", metavar="JSONL", help="Only recompute the summary of an earlier run.")
    parser.add_argument(
        "--conditions", default=",".join(DEFAULT_CONDITIONS),
        help=f"Comma-separated conditions to run, from {', '.join(CONDITIONS)} (default: %(default)s).",
    )
    parser.add_argument(
        "--think", choices=("auto", "on", "off"), default="auto",
        help="Thinking mode, as in main.py: auto follows Ollama's reported capabilities (default: %(default)s).",
    )
    parser.add_argument(
        "--rerank-model", metavar="MODEL",
        help=f"Embedding model for re-ranking (default: {RERANK_ENV}, else the app's default). 'off' turns it off.",
    )
    parser.add_argument("--pool", type=int, default=RERANK_POOL, help="Keyword candidates to re-rank (default: %(default)s).")
    parser.add_argument("--fusion", choices=RERANK_METHODS, default=RERANK_METHOD, help="Re-ranking method (default: %(default)s).")
    parser.add_argument("--rrf-k", type=float, default=RRF_K, help="RRF constant for --fusion rrf (default: %(default)s).")
    parser.add_argument(
        "--pool-kind", choices=POOL_KINDS, default="articles",
        help="Candidates are the top --pool articles (one passage each) or the top --pool passages (default: %(default)s).",
    )
    parser.add_argument(
        "--min-similarity", type=_cutoff_value, default=None, metavar="CUTOFF",
        help="Leave out re-ranked passages less similar to the question than this, in the re-ranked conditions and "
        "the retrieval report: 'off' or a number. An experiment: the app keeps every passage (default: off).",
    )
    options = parser.parse_args(argv)
    conditions = tuple(name.strip() for name in options.conditions.split(",") if name.strip())
    unknown = [name for name in conditions if name not in CONDITIONS]
    if unknown or not conditions or len(set(conditions)) != len(conditions):
        parser.error(f"--conditions takes distinct names from {', '.join(CONDITIONS)}")
    for name in ("repeats", "k", "word_budget", "pool"):
        if getattr(options, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if options.rrf_k <= 0:
        parser.error("--rrf-k must be greater than 0")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # replies may not fit the console's code page

    if options.grade_file:
        try:
            lines = summary_lines(read_rows(options.grade_file))
        except (OSError, ValueError, KeyError) as error:
            parser.exit(1, f"Cannot summarize {options.grade_file}: {error}\n")
        for line in lines:
            print(line)
        return 0
    pack = find_pack(options.pack)
    if pack is None:
        parser.error(NO_PACK)
    if not options.retrieval_only:
        if not options.out:
            parser.error("--out is required for a live run")
        if Path(options.out).exists():
            parser.error(f"--out {options.out} already exists")
    try:
        items = load_questions(options.questions, options.split)
        db = open_pack(pack)
    except (OSError, ValueError, KeyError, PackError) as error:
        parser.exit(1, f"{error}\n")
    rerank = None
    needs_rerank = options.retrieval_only or any(name in RERANK_CONDITIONS for name in conditions)
    if needs_rerank:
        model = rerank_model(options.rerank_model)
        embed, status = rerank_setup(model)
        # Without a model named by flag or environment, a retrieval report just stays keyword-only.
        asked = options.rerank_model is not None or os.environ.get(RERANK_ENV, "").strip()
        if model is not None and embed is None and (asked or not options.retrieval_only):
            db.close()
            parser.exit(1, f"{status}\n")
        if model is None and not options.retrieval_only:
            db.close()
            parser.exit(1, "The re-ranked lookup conditions need a re-ranking model, but re-ranking is off.\n")
        if embed is not None:
            rerank = SimpleNamespace(
                embed=embed, model=model, pool=options.pool, method=options.fusion, rrf_k=options.rrf_k,
                pool_kind=options.pool_kind, min_similarity=options.min_similarity, cutoffs=CUTOFF_SWEEP,
            )
    with closing(db):
        if options.retrieval_only:
            print(f"Split: {options.split} ({len(items)} questions)")
            if needs_rerank and model is not None:
                print(status)
            for line in retrieval_lines(retrieval_report(db, items, rerank=rerank)):
                print(line)
            return 0
        args = SimpleNamespace(
            model=options.model, max_tokens=DEFAULT_MAX_TOKENS, temperature=0.7, auto_max_tokens=True,
            k=options.k, word_budget=options.word_budget, embed=None,
        )
        if rerank is not None:
            args.embed, args.rerank_model, args.pool = rerank.embed, rerank.model, rerank.pool
            args.method, args.rrf_k, args.pool_kind = rerank.method, rerank.rrf_k, rerank.pool_kind
            args.min_similarity = rerank.min_similarity
        try:
            supported = check_ollama(args.model)
            args.think = {"on": True, "off": False}.get(options.think, supported)
        except ChatError as error:
            parser.exit(1, f"{error}\n")
        print(
            f"Model: {args.model}\nThinking: {'on' if args.think else 'off'}\nTemperature: {args.temperature}\n"
            f"Reply limit: {args.max_tokens}\nSplit: {options.split} ({len(items)} questions)\n"
            f"Passages: {args.k}, word budget: {args.word_budget}, repeats: {options.repeats}\n"
            f"Conditions: {', '.join(conditions)}"
        )
        if rerank is not None:
            cutoff = rerank.min_similarity
            print(
                f"Re-ranking: {rerank.model}, pool {rerank.pool} {rerank.pool_kind}, fusion {rerank.method}, "
                f"similarity cut-off {'none' if cutoff is None else f'{cutoff:g}'}"
            )
        rows = run_answers(args, stream_reply, db, items, options.repeats, conditions, out_path=options.out)
    for line in summary_lines(rows):
        print(line)
    return int(any(row["auto"] == "failed" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
