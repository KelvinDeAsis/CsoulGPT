"""Compare the bare model in Ollama with CsoulGPT on the same inputs, in the same batch.

    python -B compare_plain.py --out run.jsonl --pack PACK
    python -B compare_plain.py --grade-file run.jsonl --blind-out review.jsonl
    python -B compare_plain.py --grade-file run.jsonl --grades grades.jsonl --markdown

Two arms answer every input back to back. "plain" is the model as Ollama ships it: one chat request with only the
messages and thinking on (as Ollama's own app shows it, with the reasoning kept apart from the answer), no system prompt,
no options (so Ollama's defaults, such as the model's temperature), no retries and no lookup. Without the thinking
setting this model writes its reasoning into the answer text, which would grade that reasoning as the reply.
"csoulgpt" is the app's own path:
the app's system prompt and checks (chat_messages and stream_reply, with their retries) and, for knowledge questions,
the re-ranked lookup with its retry without excerpts. Which arm goes first alternates, so neither always runs first.
Numbers swing between batches, so only compare arms from one run.

Parts (--parts, run in the order given):
  language   Four prompts, --runs times each: small talk in English, Spanish and Chinese, and a question about a
             Portuguese greeting already in the history. The reply must be in the app's language.
  name       NAME_GAP_CHAT, --runs times: the user gives a name, asks for an essay and a translation, then asks
             "What is my name?". Each arm feeds its own replies back as history.
  knowledge  The fixed factual questions of the --splits, --knowledge-repeats times.
Every request also counts toward "no visible answer": a reply with no text after the model's thinking.

Rows go to --out as they are made. Language and name grades are automatic, and knowledge grades only match answer words,
so review them without knowing the arm: --blind-out writes a shuffled file of the replies that need a look (no arm,
model, timing or automatic grade), and --grades takes your answers back ({"key": ..., "grade": ...} per line).
--grade-file recomputes the summary of a run without Ollama. Intervals are 95%: Wilson for each count, Newcombe for the
difference, and for knowledge also a bootstrap that resamples whole questions, because repeats of a question are not
independent.
"""

import argparse
import json
import math
import random
import ssl
import subprocess
import sys
import uuid
from collections import Counter
from datetime import date
from http.client import HTTPException
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import NamedTuple

import evaluate_knowledge
from evaluate_chat import (
    NAME_GAP_CHAT, PORTUGUESE_GREETING, SMALL_TALK, _exchange, name_kind, reply_language, shorten,
)
from evaluate_knowledge import KINDS, QUESTIONS_PATH, answer_kind, fold, load_questions
from knowledge import NO_PACK, RERANK_METHOD, RERANK_POOL, RRF_K, PackError, find_pack, open_pack
from local_chat import (
    CAP_NO_TEXT, CHAT_TIMEOUT, DEFAULT_MAX_TOKENS, DEFAULT_MODEL, EMPTY_REPLY, NO_TEXT_LIMIT, REASONING_ONLY, RERANK_ENV,
    ChatError, certificate_error, chat_messages, check_ollama, conversation, ollama_connection, ollama_endpoint,
    ollama_location, rerank_model, rerank_setup, stream_reply,
)


ARMS = ("plain", "csoulgpt")
PARTS = ("language", "name", "knowledge")
DEFAULT_PARTS = ("language", "name", "knowledge")
LANGUAGE_CASES = ("en-native", "es-native", "zh-native", "en-foreign-history")
SPLITS = ("test", "fresh")
PASS_FAIL = ("pass", "fail")
# Errors that mean a reply with no visible answer, as opposed to a connection or server failure.
NO_ANSWER_ERRORS = (EMPTY_REPLY, NO_TEXT_LIMIT)
FOREIGN_HISTORY_PROMPT = "what did you just say?"
BOOTSTRAP_RESAMPLES = 10_000
Z = 1.959964  # two-sided 95%


# Statistics.

def wilson(k, n, z=Z):
    """Return the Wilson score interval (low, high) for k successes in n tries; (0, 1) when n is 0."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def newcombe(k1, n1, k2, n2, z=Z):
    """Return (difference, low, high) for p2 - p1, by Newcombe's hybrid score method (method 10, 1998)."""
    p1, p2 = k1 / n1, k2 / n2
    low1, high1 = wilson(k1, n1, z)
    low2, high2 = wilson(k2, n2, z)
    difference = p2 - p1
    low = difference - math.sqrt((p2 - low2) ** 2 + (high1 - p1) ** 2)
    high = difference + math.sqrt((high2 - p2) ** 2 + (p1 - low1) ** 2)
    return difference, low, high


def cluster_bootstrap(clusters, resamples=BOOTSTRAP_RESAMPLES, seed=0):
    """Return (difference, low, high) of the pass rate of arm 2 minus arm 1, resampling whole questions.

    clusters is a list of (passes1, tries1, passes2, tries2), one per question. Each resample draws as many questions
    as there are, with replacement, and takes the difference of the pooled rates, so both arms always get the same
    questions. The interval is the 2.5th to 97.5th percentile of the resampled differences.
    """
    if not clusters:
        return math.nan, math.nan, math.nan
    rng = random.Random(seed)
    count = len(clusters)

    def rate(drawn, passes, tries):
        total = sum(cluster[tries] for cluster in drawn)
        return sum(cluster[passes] for cluster in drawn) / total if total else 0.0

    estimate = rate(clusters, 2, 3) - rate(clusters, 0, 1)
    differences = []
    for _ in range(resamples):
        drawn = [clusters[rng.randrange(count)] for _ in range(count)]
        differences.append(rate(drawn, 2, 3) - rate(drawn, 0, 1))
    differences.sort()
    return estimate, differences[int(0.025 * (resamples - 1))], differences[int(math.ceil(0.975 * (resamples - 1)))]


# Plain arm.

class PlainReply(NamedTuple):
    text: str
    thinking_chars: int
    done_reason: str | None


def plain_reply(model, messages, endpoint=None, connect=ollama_connection):
    """Ask Ollama for one reply with nothing but the model and the messages, as it would answer by default.

    The body is exactly {"model", "messages", "stream", "think": true}: no system prompt and no options. Thinking is
    on so Ollama returns the reasoning apart from the answer, as its own app shows it. The text is the raw message
    content; thinking is only counted. Raise ChatError when the request fails.
    """
    body = json.dumps({"model": model, "messages": messages, "stream": True, "think": True}).encode("utf-8")
    endpoint = endpoint or ollama_endpoint()
    where = ollama_location(endpoint)
    connection = connect(CHAT_TIMEOUT, endpoint)
    try:
        connection.request("POST", "/api/chat", body=body, headers={"Content-Type": "application/json"})
        with connection.getresponse() as response:
            if response.status == 404:
                raise ChatError(f"Model {model} is unavailable. Run 'ollama pull {model}' in PowerShell.")
            if response.status != 200:
                raise ChatError(f"Ollama{where} returned HTTP {response.status}. Check the Ollama server logs.")
            parts = []
            thinking = 0
            for line in response:
                if not line.strip():
                    continue
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ChatError("Ollama sent an invalid chat event. Check the Ollama server logs.")
                if event.get("error"):
                    raise ChatError(f"Ollama stopped generation: {event['error']}")
                message = event.get("message", {})
                if not isinstance(message, dict):
                    raise ChatError("Ollama sent invalid reply text. Check the Ollama server logs.")
                content, thought = message.get("content", ""), message.get("thinking", "")
                if not isinstance(content, str) or not isinstance(thought, str):
                    raise ChatError("Ollama sent invalid reply text. Check the Ollama server logs.")
                parts.append(content)
                thinking += len(thought)
                if event.get("done") is True:
                    return PlainReply("".join(parts), thinking, event.get("done_reason"))
            raise ChatError("Ollama disconnected before finishing the reply. Try again.")
    except ssl.SSLCertVerificationError as error:  # also a ValueError, so it must come first
        raise certificate_error(error, where) from error
    except (ValueError, HTTPException) as error:
        raise ChatError("Ollama sent an invalid or incomplete response. Try again.") from error
    except TimeoutError as error:
        raise ChatError(f"Ollama{where} timed out. Check that the model can load and try again.") from error
    except OSError as error:
        raise ChatError(f"The connection to Ollama{where} failed. Check that it is running and try again.") from error
    finally:
        connection.close()


def plain_no_answer_kind(reply):
    """Return why a plain reply has no visible answer ("length", "reasoning_only" or "empty"), or None if it has one."""
    if reply.text.strip():
        return None
    if reply.done_reason == "length":
        return "length"
    return "reasoning_only" if reply.thinking_chars else "empty"


# CsoulGPT arm.

class CountingStream:
    """stream_reply that counts each retry by reason, and still calls the on_retry the caller passes."""

    def __init__(self, stream=None):
        self.stream = stream
        self.counts = Counter()

    def __call__(self, args, messages, *rest, on_retry=None, **options):
        def retried(reason):
            self.counts[reason] += 1
            if on_retry is not None:
                on_retry(reason)

        return (self.stream or stream_reply)(args, messages, *rest, on_retry=retried, **options)

    def take(self):
        """Return the retries counted since the last call and start counting again."""
        counts, self.counts = self.counts, Counter()
        return dict(counts)


# Units of work. Each returns one row per arm, in the order the arms ran.

def arm_order(run, index):
    """Return the arms in the order they run: plain first when run + index is even (run counted from 0)."""
    return ARMS if (run + index) % 2 == 0 else ARMS[::-1]


def _row(part, case, run, arm, args, **fields):
    return {
        "key": uuid.uuid4().hex, "part": part, "case": case, "run": run, "arm": arm, "model": args.model, **fields,
    }


class _Turns:
    """What a chat of one or more turns produced, whichever arm made it."""

    def __init__(self):
        self.replies = []
        self.error = None
        self.errored = 0  # turns that failed for a reason other than having no visible answer
        self.no_answer = Counter()  # kind -> turns
        self.thinking_chars = 0
        self.done_reason = None
        self.turns = 0


def _plain_chat(args, prompts, history, reply=None):
    """Run the prompts in turn on the plain arm, feeding its own replies back. A failed turn ends the chat."""
    reply = reply or plain_reply
    history = list(history)
    result = _Turns()
    for prompt in prompts:
        result.turns += 1
        messages = [*history, {"role": "user", "content": prompt}]
        try:
            answer = reply(args.model, messages)
        except ChatError as error:
            result.error, result.errored = str(error), result.errored + 1
            break
        result.thinking_chars += answer.thinking_chars
        result.done_reason = answer.done_reason
        text = answer.text.strip()
        kind = plain_no_answer_kind(answer)
        if kind is not None:
            result.no_answer[kind] += 1
            result.error = EMPTY_REPLY
            break
        result.replies.append(text)
        history = [*messages, {"role": "assistant", "content": text}]
    return result


def _csoulgpt_chat(args, stream, prompts, history, language, previous_first=False):
    """Run the prompts in turn on the app's path, feeding its own replies back. A failed turn ends the chat.

    With previous_first, a first prompt that has history is told the last reply of that history, as the drift cases do.
    """
    history = list(history)
    previous = history[-1]["content"] if previous_first and history else None
    result = _Turns()
    for prompt in prompts:
        result.turns += 1
        messages = chat_messages(history, prompt, args.max_tokens, model=args.model, language=language)
        try:
            answer = "".join(stream(args, messages, previous=previous)).strip()
            if not answer:
                raise ChatError(EMPTY_REPLY)
        except ChatError as error:
            result.error = str(error)
            if result.error in NO_ANSWER_ERRORS:
                result.no_answer[_csoulgpt_no_answer_kind(result.error)] += 1
            else:
                result.errored += 1
            break
        result.replies.append(answer)
        history = [*conversation(messages), {"role": "assistant", "content": answer}]
        previous = answer
    return result


def _csoulgpt_no_answer_kind(error):
    return "no_text_limit" if error == NO_TEXT_LIMIT else "empty"


def _turn_fields(result, arm, retries):
    fields = {
        "replies": result.replies, "retries": retries,
        # The final reply; a chat that failed part-way never got one.
        "reply": result.replies[-1] if len(result.replies) == result.turns else "",
        "no_answer_turns": sum(result.no_answer.values()), "no_answer_kinds": dict(result.no_answer),
        "errored_turns": result.errored, "turns": result.turns,
    }
    if result.error:
        fields["error"] = result.error
    if arm == "plain":
        fields["thinking_chars"] = result.thinking_chars
        fields["done_reason"] = result.done_reason
    return fields


def _grade_language(reply, expected, error):
    if error:
        return "fail"
    detected = reply_language(reply)
    return "pass" if detected == expected else "review" if detected is None else "fail"


def _grade_name(reply, error):
    if error:
        return "fail"
    kind = name_kind(reply)
    return "pass" if kind == "name" else "review" if kind in ("both", "no_answer") else "fail"


def language_cases():
    """Return (case, history, prompt, language) for each language case."""
    return [
        ("en-native", (), SMALL_TALK["en"], "en"),
        ("es-native", (), SMALL_TALK["es"], "es"),
        ("zh-native", (), SMALL_TALK["zh"], "zh"),
        ("en-foreign-history", _exchange(*PORTUGUESE_GREETING), FOREIGN_HISTORY_PROMPT, "en"),
    ]


def language_unit(args, stream, case, history, prompt, language, run, order, reply=None):
    """Run one language case on both arms, in `order`, and return their rows."""
    rows = {}
    for arm in order:
        start = perf_counter()
        if arm == "plain":
            result = _plain_chat(args, [prompt], history, reply)
            retries = {}
        else:
            stream.take()
            result = _csoulgpt_chat(args, stream, [prompt], history, language, previous_first=True)
            retries = stream.take()
        seconds = perf_counter() - start
        row = _row(
            "language", case, run, arm, args, language=language, prompt=prompt,
            auto=_grade_language(result.replies[0] if result.replies else "", language, result.error),
            seconds=round(seconds, 3), **_turn_fields(result, arm, retries),
        )
        rows[arm] = row
    return [rows[arm] for arm in order]


def name_unit(args, stream, run, order, chat=NAME_GAP_CHAT, reply=None):
    """Run the name chat on both arms, in `order`, and return their rows."""
    rows = {}
    for arm in order:
        start = perf_counter()
        if arm == "plain":
            result = _plain_chat(args, chat, (), reply)
            retries = {}
        else:
            stream.take()
            result = _csoulgpt_chat(args, stream, chat, (), "en")
            retries = stream.take()
        seconds = perf_counter() - start
        row = _row(
            "name", "name-gap", run, arm, args, language="en", prompt=list(chat),
            auto=_grade_name(result.replies[-1] if result.replies else "", result.error),
            seconds=round(seconds, 3), **_turn_fields(result, arm, retries),
        )
        rows[arm] = row
    return [rows[arm] for arm in order]


def knowledge_unit(args, stream, db, item, run, order, reply=None, answer=None):
    """Ask one question on both arms, in `order`, and return their rows."""
    answer = answer or evaluate_knowledge._answer
    rows = {}
    for arm in order:
        extra = {}
        if arm == "plain":
            start = perf_counter()
            result = _plain_chat(args, [item["question"]], (), reply)
            seconds = perf_counter() - start
            text = result.replies[0] if result.replies else ""
            auto = "failed" if result.error else answer_kind(text, item["answers"], item["wrong"])
            retries = {}
        else:
            stream.take()
            made = answer(args, stream, db, item, "lookup-rerank")
            retries = stream.take()
            text, auto, seconds = made["reply"], made["auto"], made["seconds"]
            result = _Turns()
            result.turns = 1
            result.replies = [text] if text else []
            if made.get("error"):
                result.error = made["error"]
                if result.error in NO_ANSWER_ERRORS:
                    result.no_answer[_csoulgpt_no_answer_kind(result.error)] += 1
                else:
                    result.errored += 1
            extra["titles"] = made.get("titles", [])
        if arm == "plain":
            extra["titles"] = []
        row = _row(
            "knowledge", item["id"], run, arm, args, language="en", prompt=item["question"], split=item["split"],
            category=item["category"], auto=auto, seconds=round(seconds, 3), answers=item["answers"],
            wrong=item["wrong"], **_turn_fields(result, arm, retries), **extra,
        )
        rows[arm] = row
    return [rows[arm] for arm in order]


# The batch.

def run_batch(args, stream, db, items, parts, runs, repeats, out_path=None, emit=lambda line: print(line, flush=True),
              reply=None, answer=None):
    """Run every part's units, both arms back to back, and return all rows.

    Rows are also written to a new JSONL file as they are made. The plain arm goes first when run + index is even.
    """
    rows = []
    out = open(out_path, "x", encoding="utf-8") if out_path is not None else None

    def keep(unit_rows, label):
        for row in unit_rows:
            rows.append(row)
            if out is not None:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
            detail = row.get("error") or shorten(row["reply"])
            emit(f"{label}, {row['arm']} [{row['auto']}] {row['seconds']:.1f} s: {detail}")

    try:
        for part in parts:
            if part == "language":
                for run in range(1, runs + 1):
                    for index, (case, history, prompt, language) in enumerate(language_cases()):
                        keep(
                            language_unit(args, stream, case, history, prompt, language, run, arm_order(run - 1, index), reply),
                            f"Language {case} {run}/{runs}",
                        )
            elif part == "name":
                for run in range(1, runs + 1):
                    keep(name_unit(args, stream, run, arm_order(run - 1, 0), reply=reply), f"Name {run}/{runs}")
            elif part == "knowledge":
                for run in range(1, repeats + 1):
                    for index, item in enumerate(items):
                        keep(
                            knowledge_unit(args, stream, db, item, run, arm_order(run - 1, index), reply, answer),
                            f"Knowledge {run}/{repeats} {item['id']}",
                        )
    finally:
        if out is not None:
            out.close()
    return rows


# Reading, review and grades.

def read_rows(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _abstains(reply):
    return evaluate_knowledge._ABSTAIN.search(fold(reply)) is not None


def needs_review(row):
    """Report whether a row's automatic grade needs a human look.

    Every name reply is reviewed, since a hedged "could you confirm your name is Riley?" still names the user. A reply
    that never came (an error with no text) has nothing to read, so it is not reviewed.
    """
    if row.get("error") and not row.get("reply", "").strip():
        return False
    if row["part"] == "knowledge":
        return row["auto"] != "correct" or _abstains(row["reply"])
    return row["part"] == "name" or row["auto"] in ("review", "fail")


def blind_rows(rows, seed=0):
    """Return the rows to review without arm, model, retries, timing or automatic grade, in a seeded shuffled order."""
    review = []
    for row in rows:
        if not needs_review(row):
            continue
        entry = {"key": row["key"], "part": row["part"]}
        if row["part"] == "name":
            entry["user_turns"] = list(row["prompt"])
        else:
            entry["prompt"] = row["prompt"]
        if row["part"] == "knowledge":
            entry["answers"], entry["wrong"] = row["answers"], row["wrong"]
        elif row["part"] == "language":
            entry["expected_language"] = row["language"]
        entry["reply"] = row["reply"]
        review.append(entry)
    random.Random(seed).shuffle(review)
    return review


def read_grades(path, rows):
    """Return {key: grade} from a JSONL file of {"key", "grade"}; raise ValueError for an unknown key or bad grade."""
    by_key = {row["key"]: row for row in rows}
    grades = {}
    with open(path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                key, grade = entry["key"], entry["grade"]
            except (ValueError, KeyError, TypeError):
                raise ValueError(f'{path} line {number}: expected {{"key": ..., "grade": ...}}') from None
            if key not in by_key:
                raise ValueError(f"{path} line {number}: unknown key {key!r}")
            allowed = KINDS if by_key[key]["part"] == "knowledge" else PASS_FAIL
            if grade not in allowed:
                raise ValueError(
                    f"{path} line {number}: grade {grade!r} is not valid for {by_key[key]['part']}; "
                    f"use one of {', '.join(allowed)}"
                )
            grades[key] = grade
    return grades


def passed(row, grades=None):
    """Report whether a row passes: knowledge is "correct"; language and name are "pass". A "review" left ungraded fails."""
    grade = (grades or {}).get(row["key"]) or row["auto"]
    return grade in ("correct", "pass")


# Summary.

def _arm_rows(rows, arm, **where):
    return [row for row in rows if row["arm"] == arm and all(row.get(field) == value for field, value in where.items())]


def _count(rows, grades):
    return sum(passed(row, grades) for row in rows), len(rows)


def knowledge_clusters(rows, grades, splits=None):
    """Return one (plain passes, plain tries, csoulgpt passes, csoulgpt tries) per question."""
    by_question = {}
    for row in rows:
        if row["part"] != "knowledge" or splits is not None and row["split"] not in splits:
            continue
        cell = by_question.setdefault(row["case"], [0, 0, 0, 0])
        offset = 0 if row["arm"] == "plain" else 2
        cell[offset] += passed(row, grades)
        cell[offset + 1] += 1
    return [tuple(cell) for cell in by_question.values()]


def no_answer_counts(rows):
    """Return per-arm counts of replies with no visible answer, plus the CsoulGPT retries by reason."""
    counts = {}
    for arm in ARMS:
        arm_rows = _arm_rows(rows, arm)
        kinds = Counter()
        retries = Counter()
        for row in arm_rows:
            kinds.update(row.get("no_answer_kinds", {}))
            retries.update(row.get("retries", {}))
        counts[arm] = {
            "turns": sum(row["turns"] - row.get("errored_turns", 0) for row in arm_rows),
            "no_answer": sum(row.get("no_answer_turns", 0) for row in arm_rows),
            "errors": sum(row.get("errored_turns", 0) for row in arm_rows),
            "kinds": dict(kinds), "retries": dict(retries),
        }
    return counts


def _cell(k, n):
    if not n:
        return "none"
    low, high = wilson(k, n)
    return f"{k} of {n} ({round(100 * k / n)}%, {round(100 * low)}–{round(100 * high)}%)"


def _difference(plain, csoul):
    (k1, n1), (k2, n2) = plain, csoul
    if not n1 or not n2:
        return "none"
    difference, low, high = newcombe(k1, n1, k2, n2)
    return f"{100 * difference:+.0f} points ({100 * low:+.0f} to {100 * high:+.0f})"


def summary_table(rows, grades=None):
    """Return [(area, plain cell, csoulgpt cell, difference cell)] for the table, plus the bootstrap lines."""
    table = []

    def add(area, plain, csoul):
        if plain[1] or csoul[1]:
            table.append((area, _cell(*plain), _cell(*csoul), _difference(plain, csoul)))

    def pair(**where):
        return (_count(_arm_rows(rows, "plain", **where), grades), _count(_arm_rows(rows, "csoulgpt", **where), grades))

    notes = []
    for label, split in (("Knowledge (test)", "test"), ("Knowledge (fresh)", "fresh"), ("Knowledge (all)", None)):
        where = {"part": "knowledge", **({"split": split} if split else {})}
        add(label, *pair(**where))
        clusters = knowledge_clusters(rows, grades, None if split is None else (split,))
        if clusters:
            difference, low, high = cluster_bootstrap(clusters)
            notes.append(
                f"{label}: bootstrap over {len(clusters)} questions, difference {100 * difference:+.1f} points "
                f"({100 * low:+.1f} to {100 * high:+.1f})"
            )
    for case in LANGUAGE_CASES:
        add(f"Language {case}", *pair(part="language", case=case))
    add("Language (all)", *pair(part="language"))
    add("Name recall (after a long reply)", *pair(part="name"))
    counts = no_answer_counts(rows)
    plain_n, csoul_n = counts["plain"]["turns"], counts["csoulgpt"]["turns"]
    add(
        "No visible answer (all requests; lower is better)",
        (counts["plain"]["no_answer"], plain_n), (counts["csoulgpt"]["no_answer"], csoul_n),
    )
    return table, notes


def _breakdown(rows, grades):
    """Return (category, plain k, plain n, csoulgpt k, csoulgpt n) per knowledge category."""
    categories = list(dict.fromkeys(row["category"] for row in rows if row["part"] == "knowledge"))
    result = []
    for category in categories:
        plain = _count(_arm_rows(rows, "plain", part="knowledge", category=category), grades)
        csoul = _count(_arm_rows(rows, "csoulgpt", part="knowledge", category=category), grades)
        result.append((category, *plain, *csoul))
    return result


def _retry_text(retries):
    return ", ".join(f"{reason} {count}" for reason, count in sorted(retries.items())) or "none"


def _empty_lines(rows):
    counts = no_answer_counts(rows)
    plain, csoul = counts["plain"], counts["csoulgpt"]
    no_text_retries = {reason: n for reason, n in csoul["retries"].items() if reason in (REASONING_ONLY, CAP_NO_TEXT)}
    other_retries = {reason: n for reason, n in csoul["retries"].items() if reason not in no_text_retries}
    lines = [
        f"Replies with no visible answer: plain {plain['no_answer']} of {plain['turns']}"
        f" ({_retry_text(plain['kinds'])}); CsoulGPT {csoul['no_answer']} of {csoul['turns']}"
        f" after {sum(no_text_retries.values())} retries ({_retry_text(no_text_retries)})",
        f"CsoulGPT retries for other reasons: {_retry_text(other_retries)}",
    ]
    if csoul["kinds"]:
        lines.append(f"CsoulGPT final failures by kind: {_retry_text(csoul['kinds'])}")
    for arm in ARMS:
        if counts[arm]["errors"]:
            lines.append(f"Requests that failed with an error (left out above), {arm}: {counts[arm]['errors']}")
    return lines


def review_counts(rows, grades):
    """Return (rows that need review, of those how many have no grade)."""
    needed = [row for row in rows if needs_review(row)]
    return len(needed), sum(1 for row in needed if row["key"] not in (grades or {}))


def format_table(table, markdown=False):
    headers = ("Area", "Plain LFM", "CsoulGPT", "Difference (95% CI)")
    if markdown:
        lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
        lines.extend("| " + " | ".join(cells) + " |" for cells in table)
        return lines
    widths = [max(len(cells[column]) for cells in (headers, *table)) for column in range(len(headers))]
    return ["  ".join(cell.ljust(width) for cell, width in zip(cells, widths)).rstrip() for cells in (headers, *table)]


def summary_lines(rows, grades=None, markdown=False, header=()):
    """Return the lines of the summary of a run."""
    table, notes = summary_table(rows, grades)
    lines = [*header, ""] if header else []
    lines.extend(format_table(table, markdown))
    lines.append("")
    lines.extend(notes)
    breakdown = _breakdown(rows, grades)
    if breakdown:
        lines.extend(["", "Knowledge by category (plain | CsoulGPT):"])
        lines.extend(
            f"  {category}: {_cell(pk, pn)} | {_cell(ck, cn)}" for category, pk, pn, ck, cn in breakdown
        )
    lines.append("")
    lines.extend(_empty_lines(rows))
    csoul_retries = Counter()
    for row in _arm_rows(rows, "csoulgpt"):
        csoul_retries.update(row.get("retries", {}))
    lines.append(f"CsoulGPT retries by reason, all requests: {_retry_text(csoul_retries)}")
    needed, ungraded = review_counts(rows, grades)
    lines.append(f"Rows needing review: {needed}; left ungraded: {ungraded}")
    if ungraded:
        lines.append(
            "Ungraded language and name rows marked \"review\" count as failures; "
            "ungraded knowledge rows keep their automatic grade."
        )
    return lines


# Header.

def ollama_version(endpoint=None, connect=ollama_connection):
    """Return Ollama's version from /api/version, or "unknown"."""
    connection = connect(4, endpoint or ollama_endpoint())
    try:
        connection.request("GET", "/api/version")
        with connection.getresponse() as response:
            if response.status != 200:
                return "unknown"
            return str(json.load(response).get("version", "unknown"))
    except (OSError, HTTPException, ValueError, AttributeError, ChatError):
        return "unknown"
    finally:
        connection.close()


def git_revision():
    try:
        done = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10,
            cwd=Path(__file__).parent,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return done.stdout.strip() or "unknown" if done.returncode == 0 else "unknown"


def header_lines(args, options, parts, items, rerank, version, revision, today=None):
    lines = [
        f"Date: {today or date.today().isoformat()}",
        f"Model: {args.model}",
        f"Ollama: {version}",
        f"Git: {revision}",
        "Plain LFM: Ollama defaults with thinking on (no system prompt, options or retries; one request per reply)",
        f"CsoulGPT: app settings (thinking {'on' if args.think else 'off'}, temperature {args.temperature}, "
        f"reply limit {args.max_tokens}, auto limit on, retries on, re-ranked lookup for knowledge)",
        f"Parts: {', '.join(parts)}; runs {options.runs}; knowledge repeats {options.knowledge_repeats}",
    ]
    if "knowledge" in parts:
        lines.append(f"Splits: {', '.join(options.splits)} ({len(items)} questions); pack {Path(options.pack).name}")
        lines.append(
            f"Re-ranking: {rerank.model}, pool {rerank.pool} {rerank.pool_kind}, fusion {rerank.method}"
        )
    return lines


# Command line.

def _list_option(text, allowed, parser, flag):
    names = tuple(name.strip() for name in text.split(",") if name.strip())
    if not names or len(set(names)) != len(names) or any(name not in allowed for name in names):
        parser.error(f"{flag} takes distinct names from {', '.join(allowed)}")
    return names


def _grade_file_main(options, parser):
    try:
        rows = read_rows(options.grade_file)
        grades = read_grades(options.grades, rows) if options.grades else None
        lines = summary_lines(rows, grades, options.markdown)
        if options.blind_out:
            if Path(options.blind_out).exists():
                parser.error(f"--blind-out {options.blind_out} already exists")
            review = blind_rows(rows, options.seed)
            with open(options.blind_out, "x", encoding="utf-8") as out:
                for entry in review:
                    out.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Cannot summarize {options.grade_file}: {error}\n")
    for line in lines:
        print(line)
    if options.blind_out:
        print(f"\nWrote {len(review)} replies to review (shuffled) to {options.blind_out}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", help="New JSONL file for the rows (required for a live run).")
    parser.add_argument("--runs", type=int, default=40, metavar="N", help="Runs of each language case and of the name chat (default: %(default)s).")
    parser.add_argument(
        "--knowledge-repeats", type=int, default=2, metavar="N", help="Times each knowledge question is asked (default: %(default)s).",
    )
    parser.add_argument("--splits", default=",".join(SPLITS), help="Knowledge question splits (default: %(default)s).")
    parser.add_argument(
        "--parts", default=",".join(DEFAULT_PARTS), help=f"Parts to run, in order, from {', '.join(PARTS)} (default: %(default)s).",
    )
    parser.add_argument("--pack", help="Knowledge pack to search (default: CSOULGPT_PACK, else the newest one in the packs folder).")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--rerank-model", metavar="MODEL", help=f"Embedding model for re-ranking (default: {RERANK_ENV}, else the app's default).",
    )
    parser.add_argument("--questions", default=QUESTIONS_PATH, help="Question file (default: knowledge_questions.json).")
    parser.add_argument("--grade-file", metavar="JSONL", help="Only recompute the summary of an earlier run.")
    parser.add_argument("--grades", metavar="JSONL", help='With --grade-file: reviewed grades, one {"key", "grade"} per line.')
    parser.add_argument("--blind-out", metavar="JSONL", help="With --grade-file: write the replies to review, shuffled and unlabelled.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the review order (default: %(default)s).")
    parser.add_argument("--markdown", action="store_true", help="Print the table as Markdown.")
    options = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # replies may not fit the console's code page

    if options.grade_file:
        return _grade_file_main(options, parser)
    if options.grades or options.blind_out:
        parser.error("--grades and --blind-out need --grade-file")
    parts = _list_option(options.parts, PARTS, parser, "--parts")
    options.splits = _list_option(options.splits, SPLITS, parser, "--splits")
    for name in ("runs", "knowledge_repeats"):
        if getattr(options, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if not options.out:
        parser.error("--out is required for a live run")
    if Path(options.out).exists():
        parser.error(f"--out {options.out} already exists")
    items, db, rerank = [], None, None
    if "knowledge" in parts:
        pack = find_pack(options.pack)
        if pack is None:
            parser.error(NO_PACK)
        options.pack = pack
        try:
            items = [item for split in options.splits for item in load_questions(options.questions, split)]
            db = open_pack(pack)
        except (OSError, ValueError, KeyError, PackError) as error:
            parser.exit(1, f"{error}\n")
        model = rerank_model(options.rerank_model)
        if model is None:
            db.close()
            parser.exit(1, "The re-ranked lookup needs a re-ranking model, but re-ranking is off.\n")
        embed, status = rerank_setup(model)
        if embed is None:
            db.close()
            parser.exit(1, f"{status}\n")
        rerank = SimpleNamespace(
            embed=embed, model=model, pool=RERANK_POOL, method=RERANK_METHOD, rrf_k=RRF_K, pool_kind="articles",
            min_similarity=None,
        )
    args = SimpleNamespace(
        model=options.model, max_tokens=DEFAULT_MAX_TOKENS, temperature=0.7, auto_max_tokens=True, k=3, word_budget=250,
        embed=None,
    )
    if rerank is not None:
        args.embed, args.rerank_model, args.pool = rerank.embed, rerank.model, rerank.pool
        args.method, args.rrf_k, args.pool_kind = rerank.method, rerank.rrf_k, rerank.pool_kind
        args.min_similarity = rerank.min_similarity
    try:
        args.think = check_ollama(args.model)
        version = ollama_version()
    except ChatError as error:
        if db is not None:
            db.close()
        parser.exit(1, f"{error}\n")
    for line in header_lines(args, options, parts, items, rerank, version, git_revision()):
        print(line)
    print()
    try:
        rows = run_batch(
            args, CountingStream(), db, items, parts, options.runs, options.knowledge_repeats, out_path=options.out,
        )
    finally:
        if db is not None:
            db.close()
    print()
    for line in summary_lines(rows, markdown=options.markdown):
        print(line)
    return int(any(row.get("errored_turns") for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
