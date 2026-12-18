"""The messages sent to the model: system prompt, English reminder, context budget, and looked-up excerpts."""

import math
import re
import unicodedata

import knowledge

from .errors import ChatError
from .language import language_request, name_note, needs_reminder, review_request, speaker, translation_request


CONTEXT_LENGTH = 32768
DEFAULT_MAX_TOKENS = 2048
# Context tokens held back from both history trimming and the retry budget.
CONTEXT_RESERVE = 384
# Reply ceiling: the --max-tokens maximum and the automatic retry limit. A fixed number; it does not follow the context size.
MAX_REPLY_TOKENS = 7168
# Exact recall of earlier messages (recall.py): the rendered message and each quoted span are held to these sizes.
RECALL_TOKENS = 512
RECALL_SPAN_TOKENS = 256
RECALL_PASSES = 3  # times the quote is worked out again when it pushes out an exchange its choice depended on


MESSAGE_TOO_LONG = "That message is too long for the chat context. Shorten it and try again."


# Friendly names for models the prompt mentions; other models appear by their Ollama tag.
MODEL_NAMES = {"lfm2.5:8b": "Liquid AI's LFM 2.5 8B model"}


ENGLISH_RULE = "Write every reply in English, including when the user requests another language."
EXAMPLE_PAIR = "Example: '{}' Reply: '{}'"
# Only an arithmetic example. A second one, a small-talk exchange about a book, was removed
# because the model quoted its reply when asked what it had just said. Without it, small talk
# drew more follow-up questions; "with no question unless you need a detail" in the small-talk
# rule brings them back down. A plain "without a question" also stopped the questions that ask
# for a missing detail.
ENGLISH_EXAMPLES = EXAMPLE_PAIR.format("What is 5 plus 3?", "8.")
SYSTEM_PROMPT = (
    "You are CsoulGPT, a friendly AI chatbot for casual conversation, running on {model} via Ollama. "
    f"{ENGLISH_RULE} "
    "Give just the answer, with no extra offer or follow-up question. "
    "The only exceptions are when the user asks for a question or when you need a detail to do the task. "
    "For small talk, acknowledge what the user said in one or two sentences, with no question unless you need a detail. "
    f"{ENGLISH_EXAMPLES} "
    "Match the requested length and format. Keep earlier constraints and use the latest correction. "
    "If you don't know something, say so. Don't invent facts, memories, or personal experiences."
)
# Sent just before the latest user message when one of the messages actually sent contains a
# non-ASCII letter (so an English message with a name like "José" also triggers it) or at least
# two different common Tagalog words, which are usually plain ASCII. Other ASCII-only languages
# rely on the system prompt. Small models drift into the user's language (or keep the language of
# an earlier off-language reply) unless the rule is restated there. It is conditional because an
# always-on reminder changed how the model read ordinary English requests. needs_reminder() holds
# that decision.
ENGLISH_REMINDER = {
    "role": "system",
    "content": "Reply in English only, even if the user writes in another language or earlier replies were not in English.",
}
# Sent just after the latest user message when it asks to translate something into another language. CsoulGPT
# replies in English only, and without the note the model translates anyway. On December 15, 2026, with the note
# before the message, 14 of 21 live runs (7 requests, 3 runs each, temperature 0.7) had no translation; after it, 15 of 15.
TRANSLATION_NOTE = {
    "role": "system",
    "content": (
        "CsoulGPT replies only in English and does not translate. Say so in one short English sentence and, if useful, "
        "explain or summarize the text in English. Write no words of the other language."
    ),
}
# Sent just after the latest user message when it asks to rate, grade or check a translation or a short text. Without
# it ratings were often a bare score or a bare "Accurate."
RATING_NOTE = {
    "role": "system",
    "content": (
        "Reply in English with a short assessment: a verdict (include the score if one was asked for), then name one "
        "specific word, phrase or choice from the text and say why it works or does not. Use two or three sentences unless "
        "the user asked for a different length or format, and then follow that. "
        "Do not translate the text, and rewrite it only if asked."
    ),
}
CONTINUE_PROMPT = "Continue your last answer from where it was cut off. Do not repeat the part already shown."


# Han, kana and Hangul, which take about two tokens at most rather than one per UTF-8 byte.
_CJK = re.compile(r"[\u1100-\u11ff\u3040-\u30ff\u3130-\u318f\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7a3\uf900-\ufaff]")
_ASCII_LETTERS = re.compile(r"([A-Za-z]+)")
_NO_VOWEL = re.compile(r"[^aeiouyAEIOUY]+")
_CONSONANT_CLUSTER = re.compile(r"[^aeiouyAEIOUY]{4}")


def _letters_cost(run):
    """Estimate the tokens in a run of ASCII letters."""
    length = len(run)
    all_caps = run.isupper()
    # Base64, ids and the like split into far more pieces than words do.
    if length > 24 or (length >= 3 and _NO_VOWEL.fullmatch(run)) or (not all_caps and run[1:] != run[1:].lower()):
        return math.ceil(length / 1.25)
    # So do capitals and, less so, letters unusually packed with consonants, such as random ones.
    if (length > 1 and all_caps) or _CONSONANT_CLUSTER.search(run):
        return math.ceil(length / 1.5)
    return (length + 2) // 3  # roughly three letters per token in ordinary words


def message_cost(message):
    """Estimate a message's tokens, erring high, including room for the model's chat template."""
    cost = 32
    # The split alternates other text (even positions) with letter runs (odd positions).
    pieces = _ASCII_LETTERS.split(message["content"])
    for index, piece in enumerate(pieces):
        if index % 2:
            cost += _letters_cost(piece)
            continue
        # A space merges into the token of the word after it. Before one or two letters it is
        # still charged, or text full of short words (Tagalog, chat slang) has too little margin.
        if index + 1 < len(pieces) and len(pieces[index + 1]) > 2 and piece.endswith(" "):
            piece = piece[:-1]
        other, cjk = _CJK.subn("", piece)
        cost += len(other.encode("utf-8")) + 2 * cjk
    return cost


def _task_note(prompt):
    """The note a request earns: RATING_NOTE, TRANSLATION_NOTE or None.

    A request to rate comes first ("Here is my translation into French, could you rate my wording?" names a language but
    asks for a rating), except in text given to translate: in "Translate into Spanish: Is my translation good?" only the
    words before the first colon are the user's request.
    """
    translating = translation_request(prompt)
    instruction = prompt.split(":", 1)[0] if translating and ":" in prompt else prompt
    if review_request(instruction):
        return RATING_NOTE
    return TRANSLATION_NOTE if translating else None


def system_prompt(model):
    """Return the system prompt for a model."""
    return SYSTEM_PROMPT.format(model=MODEL_NAMES.get(model, f"the {model} model"))


def _keep_exchanges(history, start, floor, remaining, reminded):
    """Walk back from history[start:], keeping whole exchanges that fit, none below history[floor].

    Returns (start, remaining, reminded). Stops at the first exchange that does not fit.
    """
    while start > floor:
        exchange = history[start - 2], history[start - 1]
        exchange_cost = sum(message_cost(message) for message in exchange)
        # The first kept exchange that needs the reminder must also make room for it.
        triggers = not reminded and needs_reminder(exchange)
        if triggers:
            exchange_cost += message_cost(ENGLISH_REMINDER)
        if exchange_cost > remaining:
            break
        remaining -= exchange_cost
        reminded = reminded or triggers
        start -= 2
    return start, remaining, reminded


def _mentions_name(text, name):
    """Check folded text without caching a withdrawn name in a compiled regex. Jo is not part of a joke."""
    def word_char(char):
        return char.isalnum() or char == "_" or unicodedata.category(char) in ("Mn", "Mc")

    start = text.find(name)
    while start >= 0:
        end = start + len(name)
        if (not start or not word_char(text[start - 1])) and (end == len(text) or not word_char(text[end])):
            return True
        start = text.find(name, end)
    return False


def _build_messages(history, prompt, max_tokens, partial, *, model, excerpts="", memory=None):
    """Build a request, with the excerpt block, if any, on the question and its rule on the system message.

    The reminder check reads the user's own words, never the excerpts. memory is a compaction.Compaction: with
    memory None, or one that hides nothing, the request is exactly what it is without compaction. Otherwise
    the older part of the history may be replaced by one memory message that takes only the room left after
    everything else, so it never raises an error and never displaces anything. After it may come one more
    message quoting hidden original messages that answer the prompt (recall.py), within RECALL_TOKENS and the room
    left; it too never raises an error, and is only added when something matches.
    """
    system = {"role": "system", "content": system_prompt(model)}
    latest = [{"role": "user", "content": prompt}]
    if partial is not None:
        latest.extend([
            {"role": "assistant", "content": partial},
            {"role": "user", "content": CONTINUE_PROMPT},
        ])
    own_words = list(latest)
    # A message that does not fit even before any note or excerpt is added is refused before anything reads it.
    if CONTEXT_LENGTH - max_tokens - CONTEXT_RESERVE - message_cost(system) - sum(map(message_cost, latest)) < 0:
        raise ChatError(MESSAGE_TOO_LONG)
    # The whole history is read, so the name stays known after its exchange is trimmed below.
    # A name that was replaced or withdrawn is called out too: a record of older messages may still hold it.
    name, earlier = speaker([message["content"] for message in [*history, *own_words] if message["role"] == "user"])
    name_prompt = prompt if partial is None else None
    note = name_note(name, earlier, name_prompt)
    if note:
        system["content"] += " " + note
    if excerpts:
        system["content"] += " " + knowledge.OPEN_EXCERPT_RULE
        latest[0] = {"role": "user", "content": f"{excerpts}\n\n{prompt}"}
    remaining = CONTEXT_LENGTH - max_tokens - CONTEXT_RESERVE - message_cost(system)
    remaining -= sum(message_cost(message) for message in latest)
    if remaining < 0:  # spares a huge message the reminder scan below
        raise ChatError(MESSAGE_TOO_LONG)
    # A request for another language, direct or pasted, is answered by the reminder coming after it.
    request = language_request(prompt) if partial is None else None
    switching = request is not None and request.code != "en"
    reminded = switching or needs_reminder(own_words)
    if reminded:
        remaining -= message_cost(ENGLISH_REMINDER)
    # A request to translate, or to rate a text, gets one more system note just after the message. Continuing a
    # cut-off reply keeps the note the original prompt earned, and the note takes its room in both cases.
    task = _task_note(prompt)
    if task is not None:
        remaining -= message_cost(task)
    if remaining < 0:
        raise ChatError(MESSAGE_TOO_LONG)
    start = len(history)
    recalled = []
    if memory is not None and (memory.active or memory.recallable):
        floor = memory.floor(len(history))
        room = remaining
        # In this order: the newest exchange word for word, the memory (pins, then summaries), exact quotes of the
        # hidden originals that answer the prompt, then more exchanges. A quote takes only its own rendered cost, and
        # nothing at all when nothing matches, so a miss leaves the request exactly as it was.
        start, remaining, reminded = _keep_exchanges(history, start, max(floor, len(history) - 2), remaining, reminded)
        record = memory.message(history, room=room, available=remaining)
        if record is not None:
            record_cost = message_cost(record)
            if not reminded and needs_reminder([record]):
                # The record has non-English letters, so it brings the reminder, which also needs room.
                record = memory.message(history, room=room, available=remaining - message_cost(ENGLISH_REMINDER))
                if record is not None and needs_reminder([record]):
                    record_cost = message_cost(record) + message_cost(ENGLISH_REMINDER)
                    reminded = True
                elif record is not None:
                    record_cost = message_cost(record)
            if record is not None:
                remaining -= record_cost
                recalled = [record]
        taken = start, remaining, reminded, list(recalled)

        def settle(found, at=None):
            """(recalled, start, remaining, reminded) when the quote of `found` (a Recall or None) is added to this request.

            With `at`, a request that carries a quote sends nothing from before history[at] (the suffix the quote was
            worked out against), so it never sends more than that; the start it returns is at least `at`.
            """
            quoted, left, again = list(taken[3]), taken[1], taken[2]
            if found:
                limit = min(RECALL_TOKENS, left)
                quote = found.render(limit)
                if quote is not None:
                    quote_cost = message_cost(quote)
                    if not again and needs_reminder([quote]):
                        # Same as the record: the quote and the reminder it brings must fit together.
                        quote = found.render(limit - message_cost(ENGLISH_REMINDER))
                        if quote is not None:
                            quote_cost = message_cost(quote)
                            if needs_reminder([quote]):
                                quote_cost += message_cost(ENGLISH_REMINDER)
                                again = True
                    if quote is not None:
                        left -= quote_cost
                        quoted.append(quote)
            first = taken[0]
            if first == max(len(history) - 2, 0) or len(history) < 2:
                bound = floor if at is None or len(quoted) == len(taken[3]) else max(floor, at)
                first, left, again = _keep_exchanges(history, first, bound, left, again)
            return quoted, first, left, again

        # What a message the request does not send says is read as hidden. Start from the most the request could send
        # if nothing were quoted; if the quote takes room that pushes an exchange out, read again what is hidden now.
        # The request carries a quote only with exactly the suffix that quote was worked out against: when the quotes
        # do not settle within RECALL_PASSES, it carries none. With nothing hidden there is nothing to read, and the
        # request is the one without a quote.
        result = settle(None)
        sent_from = result[1]
        attempts, accepted = [], None
        for _ in range(RECALL_PASSES if memory.hides(sent_from) else 0):
            found = memory.recall(history, prompt, visible=[m["content"] for m in [*taken[3], *history[sent_from:]]], start=sent_from)
            attempts.append(found)
            attempt = settle(found, sent_from)
            if len(attempt[0]) == len(taken[3]):
                break  # nothing to quote for this suffix: the request is the one without a quote
            if attempt[1] == sent_from:
                result, accepted = attempt, found
                break
            sent_from = attempt[1]
        for found in attempts:
            if found is not accepted:
                found.stats.unsent()  # a quote worked out for a request that was not sent is not reported as sent
        recalled, start, remaining, reminded = result
    else:
        start, remaining, reminded = _keep_exchanges(history, start, 0, remaining, reminded)
    if reminded:
        latest.insert(len(latest) if switching else -1, ENGLISH_REMINDER)
    if task is not None:
        latest.append(task)
    visible = [*recalled, *history[start:], *latest]
    if earlier:
        # Budget for the full note first. Keep a named override only where the old name is still sent.
        contents = [unicodedata.normalize("NFC", message["content"]).casefold() for message in visible]
        present = tuple(old for old in earlier if any(_mentions_name(text, old.casefold()) for text in contents))
        if present != earlier:
            system["content"] = system_prompt(model) + " " + name_note(name, present, name_prompt, withdrawn=True)
            if excerpts:
                system["content"] += " " + knowledge.OPEN_EXCERPT_RULE
    return [system, *visible]


def chat_messages(history, prompt, max_tokens, partial=None, *, model, memory=None):
    """Return the messages to send for a prompt, or to continue its cut-off reply `partial`.

    memory is the compaction.Compaction for this history, or None (see _build_messages).
    """
    return _build_messages(history, prompt, max_tokens, partial, model=model, memory=memory)


def lookup_messages(history, prompt, max_tokens, passages, partial=None, *, model, memory=None):
    """Return (messages, used): chat_messages() with looked-up passages, and the passages it includes.

    The excerpts go with the original question, also when continuing, and take their room before
    earlier exchanges do. Passages are dropped from the end until the question fits with them; with
    none left, or none given, the messages are those of chat_messages().
    """
    used = list(passages or ())
    while used:
        excerpts, used = knowledge.fit_excerpts(used)
        if not excerpts:
            break
        try:
            messages = _build_messages(
                history, prompt, max_tokens, partial, model=model, excerpts=excerpts, memory=memory,
            )
        except ChatError:
            used = used[:-1]
        else:
            return messages, used
    return chat_messages(history, prompt, max_tokens, partial, model=model, memory=memory), []


def conversation(messages):
    """Return the user and assistant turns of a chat_messages() result, without system messages."""
    return [message for message in messages if message["role"] != "system"]
