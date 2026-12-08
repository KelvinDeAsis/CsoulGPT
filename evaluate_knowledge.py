"""Measure offline knowledge lookup on the fixed factual questions.

    python -B evaluate_knowledge.py --pack PACK --retrieval-only
    python -B evaluate_knowledge.py --pack PACK --out replies.jsonl
    python -B evaluate_knowledge.py --grade-file replies.jsonl

--retrieval-only needs no model: it reports whether search finds each question's article and answer.
A live run asks local Ollama each question without excerpts (baseline), with searched excerpts
(retrieval) and with the best passage of the expected article (oracle), and writes one JSON line per
reply. The "lookup" condition builds each request as the app does for /lookup and the browser button
(3 passages, the default word budget, so --k and --word-budget do not apply) and times the search too.
--pack defaults to the pack the app would use. The automatic grades only match answer words, so review them: add a "grade" field to a line
to override its "auto" grade, then recompute the summary with --grade-file.
"""

import argparse
import json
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
    EXCERPT_RULE, NO_PACK, OPEN_EXCERPT_RULE, Passage, PackError, find_pack, open_pack, search, with_excerpts,
)
from local_chat import (
    DEFAULT_MAX_TOKENS, DEFAULT_MODEL, EMPTY_REPLY, ChatError, chat_messages, check_ollama, lookup_messages,
    stream_reply,
)


QUESTIONS_PATH = Path(__file__).with_name("knowledge_questions.json")
CONDITIONS = ("baseline", "retrieval", "retrieval-open", "oracle", "lookup")
DEFAULT_CONDITIONS = ("baseline", "retrieval", "oracle")
# Conditions that add excerpts after chat_messages(), with the rule each adds to the system prompt.
RETRIEVAL_CONDITIONS = {"retrieval": EXCERPT_RULE, "retrieval-open": OPEN_EXCERPT_RULE, "oracle": EXCERPT_RULE}
KINDS = ("correct", "contradictory", "wrong", "abstain", "failed", "skipped")
ANSWER_DEPTH = 3  # how many top passages are searched for an answer in the retrieval report

_PUNCTUATION = str.maketrans({
    **{mark: "-" for mark in "‐‑‒–—―−"},
    **{mark: "'" for mark in "‘’‛ʼ′`´"},
})
# Letters that NFKD does not split into a plain letter and an accent.
_UNDECOMPOSED = str.maketrans({"ł": "l", "ø": "o", "đ": "d", "ħ": "h", "ı": "i", "æ": "ae", "œ": "oe"})
_NUMBER = re.compile(r"\d[\d.,]*")
_ABSTAIN = re.compile(
    r"\bi (?:do not|don't|dont) (?:know|have)\b"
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
        "answer_found": any(mentions(passage.text, alias) for passage in found for alias in item["answers"]),
        "top_score": found[0].score if found else None,
        "seconds": seconds,
    }


def retrieval_report(db, items, limits=(1, 3, 5)):
    """Search every question, its translations and the small-talk prompts of the fixed chat cases."""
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
    return {"limits": tuple(limits), "questions": questions, "translations": translations, "small_talk": small_talk}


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
    if condition == "lookup":
        start = perf_counter()  # the app searches while the user waits
        messages, passages = lookup_messages(
            [], question, args.max_tokens, search(db, question, 3), model=args.model, language="en",
        )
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
    if start is None:
        start = perf_counter()
    try:
        chunks.extend(stream(args, messages))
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
    row = "{:<20}{:<16}{:<10}" + "{:>15}" * len(KINDS) + "{:>7}"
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
    parser.add_argument("--split", choices=("test", "dev", "all"), default="test")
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
    options = parser.parse_args(argv)
    conditions = tuple(name.strip() for name in options.conditions.split(",") if name.strip())
    unknown = [name for name in conditions if name not in CONDITIONS]
    if unknown or not conditions or len(set(conditions)) != len(conditions):
        parser.error(f"--conditions takes distinct names from {', '.join(CONDITIONS)}")
    for name in ("repeats", "k", "word_budget"):
        if getattr(options, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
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
    with closing(db):
        if options.retrieval_only:
            print(f"Split: {options.split} ({len(items)} questions)")
            for line in retrieval_lines(retrieval_report(db, items)):
                print(line)
            return 0
        args = SimpleNamespace(
            model=options.model, max_tokens=DEFAULT_MAX_TOKENS, temperature=0.7, auto_max_tokens=True,
            k=options.k, word_budget=options.word_budget,
        )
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
        rows = run_answers(args, stream_reply, db, items, options.repeats, conditions, out_path=options.out)
    for line in summary_lines(rows):
        print(line)
    return int(any(row["auto"] == "failed" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
