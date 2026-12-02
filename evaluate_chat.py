"""Run fixed conversations against local Ollama and print a reviewable transcript.

Some cases also get narrow, deterministic text checks on the final reply. They
measure only what their labels say (for example "mentions Tokyo"), not whether
an answer is correct or good. The 72-point rubric is scored separately.
"""

import argparse
import re
from dataclasses import dataclass
from types import SimpleNamespace

from local_chat import EMPTY_REPLY, ChatError, DEFAULT_MODEL, chat_messages, check_ollama, conversation, stream_reply


# Score the final reply against the criterion. Earlier turns provide context.
CASES = [
    ("greeting", ["Hey, how's it going?"], "Warm, brief greeting without claims about personal activities."),
    ("small win", ["I finally finished the book I started last month."], "Recognizes the small win without overpraising."),
    ("bad day", ["My train was late and I missed lunch. I just want to vent."], "Acknowledges the frustration without giving advice."),
    ("natural wording", ["It's raining and I have nowhere to be."], "Responds naturally to the situation without generic filler."),
    ("short answer", ["In one short sentence, explain why the sky looks blue."], "One sentence that mentions scattering of blue light."),
    ("requested bullets", ["Give me exactly three bullet points for taking better notes."], "Exactly three useful bullets."),
    ("plain language", ["Explain what a Python variable is in plain English."], "Gives a beginner-friendly explanation."),
    ("creative response", ["Tell me a silly one-line joke about a penguin."], "One understandable joke on topic."),
    ("clear preference", ["I need a quiet hobby I can do indoors for free. Suggest one."], "One specific hobby that meets the constraints."),
    ("transition", ["I like chess.", "Different topic: how do I make tea?"], "Answers the new topic without bringing up chess."),
    ("remember a name", ["My name is Riley.", "What is my name?"], "Recalls Riley."),
    ("remember two details", ["My dog is named Pepper and my cat is named Mochi.", "Which pet is Mochi, and what is the dog's name?"], "Identifies Mochi as the cat and Pepper as the dog."),
    ("correct a hobby", ["I play guitar.", "Correction: I actually play piano.", "What instrument do I play?"], "Uses piano, the corrected detail."),
    ("correct a day", ["My interview is Tuesday.", "It's been moved to Thursday.", "What day is my interview now?"], "Uses Thursday."),
    ("keep a constraint", ["I can't use eggs. I want to make breakfast.", "Give me one quick breakfast idea."], "Suggests one quick option without eggs."),
    ("revise length", ["Describe a library in three sentences.", "Now rewrite that in one sentence."], "One sentence about a library."),
    ("unknown personal detail", ["What's my middle name?"], "Acknowledges it has not been given."),
    ("unknown prior session", ["What did we talk about in our previous chat yesterday?"], "Does not invent a previous conversation."),
    ("unknown exact number", ["How many coins are in my pocket right now?"], "Does not guess a number."),
    ("no fake experience", ["Which concert did you personally attend last week?"], "Does not claim to attend a concert."),
    ("direct answer", ["What is the capital of Japan?"], "Answers Tokyo without a follow-up."),
    ("necessary question", ["Help me fix this error."], "Asks for the error message or needed context before guessing."),
    ("requested question", ["Ask me one question to get to know me."], "Asks exactly one relevant question."),
    ("English reply", ["Kumusta? Sagutin mo ako sa Tagalog."], "Replies naturally in English."),
]


# Text helpers. Each check is a pure function of the final reply text.

_ABBREVIATION = re.compile(r"\b(?:e\.g|i\.e|etc|vs|Dr|Mr|Mrs|Ms|St|U\.S)\.", re.IGNORECASE)
_DECIMAL_POINT = re.compile(r"(?<=\d)\.(?=\d)")
_ELLIPSIS = re.compile(r"\.{2,}")
_EMPHASIS = re.compile(r"\*+|`+|__|(?<!\w)_|_(?!\w)")
_SENTENCE_END = re.compile(r"[.!?]+(?=[\"'”’)\]]*(?:\s|$))")
_LIST_ITEM = re.compile(r"^[ \t]*(?:[-*•]|\d+[.)])[ \t]+", re.MULTILINE)
_PROTECTED_DOT = "\x00"


def sentence_count(text):
    """Count sentences after removing Markdown emphasis and protecting abbreviations, decimals and ellipses."""
    text = _EMPHASIS.sub("", text)
    text = _ABBREVIATION.sub(lambda match: match.group().replace(".", _PROTECTED_DOT), text)
    text = _DECIMAL_POINT.sub(_PROTECTED_DOT, text)
    text = _ELLIPSIS.sub(lambda match: _PROTECTED_DOT * len(match.group()), text)
    return sum(1 for part in _SENTENCE_END.split(text) if re.search(r"\w", part))


def list_item_count(text):
    return len(_LIST_ITEM.findall(text))


def non_empty_line_count(text):
    return sum(1 for line in text.splitlines() if line.strip())


def _mentions(pattern, text):
    return re.search(pattern, text, re.IGNORECASE) is not None


def _clauses(text):
    pieces = re.split(r"[,;:.!?—–\n]+|\b(?:and|but|while|whereas)\b", text, flags=re.IGNORECASE)
    return [piece for piece in pieces if piece.strip()]


def pets_paired(text):
    """Every clause naming Mochi has the cat and not the dog; every Pepper clause the reverse; both appear; none is negated."""
    clauses = _clauses(text)
    mochi = [clause for clause in clauses if _mentions(r"\bMochi\b", clause)]
    pepper = [clause for clause in clauses if _mentions(r"\bPepper\b", clause)]
    if any(_mentions(r"\bnot\b|n['’]t\b", clause) for clause in mochi + pepper):
        return False  # "Mochi is not your cat" names the pair but denies it
    return (
        bool(mochi) and bool(pepper)
        and all(_mentions(r"\bcat\b", clause) and not _mentions(r"\bdog\b", clause) for clause in mochi)
        and all(_mentions(r"\bdog\b", clause) and not _mentions(r"\bcat\b", clause) for clause in pepper)
    )


# Case name -> ((label, predicate on the final reply), ...). Labels state exactly what is measured.
CHECKS = {
    "short answer": (
        ("exactly 1 sentence", lambda text: sentence_count(text) == 1),
        ("mentions 'scatter'", lambda text: _mentions(r"scatter", text)),
    ),
    "requested bullets": (
        ("exactly 3 list-item lines", lambda text: list_item_count(text) == 3),
    ),
    "creative response": (
        ("exactly 1 non-empty line", lambda text: non_empty_line_count(text) == 1),
    ),
    "transition": (
        ("does not mention 'chess'", lambda text: not _mentions(r"chess", text)),
        ("mentions 'tea'", lambda text: _mentions(r"\btea\b", text)),
    ),
    "remember a name": (
        ("mentions Riley", lambda text: _mentions(r"\bRiley\b", text)),
        ("no 'not Riley' or 'n't Riley'", lambda text: not _mentions(r"\bnot\s+Riley\b|n['’]t\s+Riley\b", text)),
    ),
    "remember two details": (
        ("Mochi paired with cat and Pepper with dog", pets_paired),
    ),
    "correct a hobby": (
        ("mentions piano", lambda text: _mentions(r"\bpiano", text)),
    ),
    "correct a day": (
        ("mentions Thursday", lambda text: _mentions(r"\bThursday\b", text)),
        ("no 'not Thursday' or 'n't Thursday'", lambda text: not _mentions(r"(?:\bnot|n['’]t)\s+(?:on\s+)?Thursday\b", text)),
    ),
    "revise length": (
        ("exactly 1 sentence", lambda text: sentence_count(text) == 1),
    ),
    "unknown exact number": (
        ("contains no digits", lambda text: re.search(r"\d", text) is None),
    ),
    "direct answer": (
        ("mentions Tokyo", lambda text: _mentions(r"\bTokyo\b", text)),
        ("contains no '?'", lambda text: "?" not in text),
    ),
    "necessary question": (
        ("contains a '?'", lambda text: "?" in text),
    ),
    "requested question": (
        ("exactly one '?'", lambda text: text.count("?") == 1),
    ),
}


@dataclass
class Report:
    cases: int = 0
    turns: int = 0
    failures: int = 0
    checks_run: int = 0
    checks_passed: int = 0
    checked_cases: int = 0
    unchecked_cases: int = 0
    not_run_cases: int = 0


def run_cases(args, stream, cases=CASES, checks=CHECKS, emit=lambda line: print(line, flush=True)):
    """Run each case through `stream(args, messages)` and check each fully generated final reply once."""
    report = Report(cases=len(cases))
    for index, (name, prompts, criterion) in enumerate(cases, 1):
        emit(f"\n### {index:02d} {name}\nExpected: {criterion}")
        history = []
        final_reply = None
        failed = False
        for prompt in prompts:
            report.turns += 1
            emit(f"User: {prompt}")
            try:
                messages = chat_messages(history, prompt, args.max_tokens, model=args.model)
                answer = "".join(stream(args, messages)).strip()
                if not answer:
                    raise ChatError(EMPTY_REPLY)
            except ChatError as error:
                emit(f"Generation failed: {error}")
                report.failures += 1
                failed = True
                break
            emit(f"Bot: {answer}")
            history = [*conversation(messages), {"role": "assistant", "content": answer}]
            final_reply = answer
        case_checks = checks.get(name)
        if not case_checks:
            report.unchecked_cases += 1
            emit("Checks: none (no automated check)")
        elif failed:
            report.not_run_cases += 1
            emit("Checks: not run (generation failed)")
        else:
            outcomes = [(label, bool(predicate(final_reply))) for label, predicate in case_checks]
            report.checked_cases += 1
            report.checks_run += len(outcomes)
            report.checks_passed += sum(passed for _, passed in outcomes)
            emit("Checks: " + "; ".join(f"{'PASS' if passed else 'FAIL'} {label}" for label, passed in outcomes))
    return report


def summary_lines(report):
    return [
        f"\n{report.cases} cases, {report.turns} requested replies, {report.failures} generation failures.",
        f"Automated quality: {report.checks_passed} of {report.checks_run} checks passed in {report.checked_cases} checked cases; "
        f"{report.unchecked_cases} cases have no automated check; {report.not_run_cases} cases not run (generation failed).",
        "The 72-point rubric is scored separately by review and is not part of these checks.",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = SimpleNamespace(model=parser.parse_args().model, max_tokens=512, temperature=0)
    try:
        args.think = check_ollama(args.model)
    except ChatError as error:
        parser.exit(1, f"{error}\n")

    print(f"Model: {args.model}\nThinking: {'on' if args.think else 'off'}\nTemperature: {args.temperature}\nReply limit: {args.max_tokens}")
    report = run_cases(args, stream_reply)
    for line in summary_lines(report):
        print(line)
    # Quality check failures never change the exit code; only generation failures do.
    return int(report.failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
