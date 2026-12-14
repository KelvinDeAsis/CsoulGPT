"""The messages sent to the model: system prompt, language reminders, context budget, and looked-up excerpts."""

import math
import re

import knowledge

from .errors import ChatError
from .language import language_name, language_request, name_note, needs_reminder, translation_task, user_name


CONTEXT_LENGTH = 32768
DEFAULT_MAX_TOKENS = 2048
# Context tokens held back from both history trimming and the retry budget.
CONTEXT_RESERVE = 384
# Reply ceiling: the --max-tokens maximum and the automatic retry limit. A fixed number; it does not follow the context size.
MAX_REPLY_TOKENS = 7168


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
# The same example for the other reply languages: message, reply.
TRANSLATED_EXAMPLES = {
    "es": ("¿Cuánto es 5 más 3?", "8."),
    "zh": ("5 加 3 等于几？", "8。"),
    "pt": ("Quanto é 5 mais 3?", "8."),
}
EXAMPLES_NOTE = "This example only shows the style. It is not part of this conversation."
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
# For English, sent just before the latest user message when one of the messages actually
# sent contains a non-ASCII letter (so an English message with a name like "José" also
# triggers it) or at least two different common Tagalog words, which are usually plain
# ASCII. Other ASCII-only languages rely on the system prompt. Small models drift
# into the user's language (or keep the language of an earlier off-language reply) unless
# the rule is restated there. It is conditional because an always-on reminder changed how
# the model read ordinary English requests. needs_reminder() holds that decision.
# In any chat language, a latest message that asks for replies in a different language (see
# language_request) also gets the reminder, placed after that message instead.
LANGUAGE_REMINDER = {
    "role": "system",
    "content": "Reply in English only, even if the user writes in another language or earlier replies were not in English.",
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


def replace_required(text, old, new):
    """Replace text that must be present, so an edit to the English prompt cannot silently skip it."""
    if old not in text:
        raise RuntimeError(f"the system prompt no longer contains: {old!r}")
    return text.replace(old, new)


def system_prompt(model, language="en", translation_target=None):
    """Return the system prompt; with a translation_target other than the reply language, the
    language rule lets this turn's translation be written in that language."""
    name = language_name(language)
    template = SYSTEM_PROMPT
    if translation_target is not None and translation_target != language:
        rule = f"Write every reply in {name}, except that a translation the user asks for is written in {language_name(translation_target)}."
        template = replace_required(
            template, ENGLISH_RULE,
            rule if language == "en" else f"{rule} Use details the user gave in any language, such as their name.",
        )
    elif language != "en":
        template = replace_required(
            template, ENGLISH_RULE,
            f"Write every reply in {name}, including when the user writes in or requests another language. "
            "Use details the user gave in any language, such as their name.",
        )
    if language != "en":
        example = EXAMPLE_PAIR.format(*TRANSLATED_EXAMPLES[language])
        template = replace_required(template, ENGLISH_EXAMPLES, f"{example} {EXAMPLES_NOTE}")
    return template.format(model=MODEL_NAMES.get(model, f"the {model} model"))


# Reminders written in the reply language itself, where that measured better than the
# English wording. On December 3, 2026, "Please answer in English" got an English reply
# 2 of 20 times in Spanish with this wording; the Chinese equivalent did worse than the
# English wording, so Chinese keeps it.
#
# The last sentence of each non-English reminder keeps earlier details in use. Without it,
# after "My name is Riley." in English, "What is my name?" was often answered with the
# bot's own name or with the user's name as the bot's own ("Mi nombre es Riley.").
NATIVE_REMINDERS = {
    "es": "Responde solo en español, aunque el usuario escriba en otro idioma o pida otro idioma. "
          "Sigue usando lo que el usuario te dijo.",
}


def language_reminder(language):
    """Return the system message that restates the reply language."""
    name = language_name(language)
    if language == "en":
        return LANGUAGE_REMINDER
    content = NATIVE_REMINDERS.get(
        language,
        f"Reply in {name} only, even if the user writes in another language or earlier replies were in another language. "
        "Keep using what the user told you.",
    )
    return {"role": "system", "content": content}


def translation_note(translation, language):
    """Return the system message that goes after a translation request, or None when none is needed.

    A translation into another language replaces the language reminder. A translation into the
    reply language needs a note only when the text is in another language: on December 9, 2026,
    a Spanish essay pasted after "translate this into english" was once called "already written
    in English".
    """
    target = language_name(translation.target)
    source = f" The text is in {language_name(translation.source)}." if translation.source else ""
    if translation.target != language:
        content = f"The user asks for a translation into {target}. Write the whole translation in {target}.{source}"
    elif translation.source:
        content = f"The text to translate is in {language_name(translation.source)}, not {target}. Translate it into {target}."
    else:
        return None
    return {"role": "system", "content": content}


def _keep_exchanges(history, start, floor, remaining, reminded, reminder, language):
    """Walk back from history[start:], keeping whole exchanges that fit, none below history[floor].

    Returns (start, remaining, reminded). Stops at the first exchange that does not fit.
    """
    while start > floor:
        exchange = history[start - 2], history[start - 1]
        exchange_cost = sum(message_cost(message) for message in exchange)
        # The first kept exchange that needs the reminder must also make room for it.
        triggers = not reminded and needs_reminder(language, exchange)
        if triggers:
            exchange_cost += message_cost(reminder)
        if exchange_cost > remaining:
            break
        remaining -= exchange_cost
        reminded = reminded or triggers
        start -= 2
    return start, remaining, reminded


def _build_messages(history, prompt, max_tokens, partial, *, model, language, excerpts="", memory=None):
    """Build a request, with the excerpt block, if any, on the question and its rule on the system message.

    Language checks read the user's own words, never the excerpts. memory is a compaction.Compaction: with
    memory None, or one that covers nothing, the request is exactly what it is without compaction. Otherwise
    the older part of the history may be replaced by one memory message that takes only the room left after
    everything else, so it never raises an error and never displaces anything.
    """
    # A translation, also when continued; a lookup asks a question instead.
    translation = None if excerpts else translation_task(history, prompt)
    system = {"role": "system", "content": system_prompt(model, language, translation and translation.target)}
    reminder = language_reminder(language)
    latest = [{"role": "user", "content": prompt}]
    if partial is not None:
        latest.extend([
            {"role": "assistant", "content": partial},
            {"role": "user", "content": CONTINUE_PROMPT},
        ])
    own_words = list(latest)
    # The whole history is read, so the name stays known after its exchange is trimmed below.
    name = user_name([message["content"] for message in [*history, *own_words] if message["role"] == "user"])
    if name:
        system["content"] += " " + name_note(name, language)
    if excerpts:
        system["content"] += " " + knowledge.OPEN_EXCERPT_RULE
        latest[0] = {"role": "user", "content": f"{excerpts}\n\n{prompt}"}
    remaining = CONTEXT_LENGTH - max_tokens - CONTEXT_RESERVE - message_cost(system)
    remaining -= sum(message_cost(message) for message in latest)
    if remaining < 0:  # spares a huge message the language scan below
        raise ChatError(MESSAGE_TOO_LONG)
    # A request for another language, direct or pasted, is answered by the reminder coming after it.
    request = language_request(prompt) if partial is None else None
    switching = request is not None and request.code != language
    note = translation_note(translation, language) if translation else None
    if translation and translation.target != language:
        # The note says which language to write in, and the reminder would contradict it.
        reminder = note
        switching = True
    elif note is not None:
        remaining -= message_cost(note)
    reminded = switching or needs_reminder(language, own_words)
    if reminded:
        remaining -= message_cost(reminder)
    if remaining < 0:
        raise ChatError(MESSAGE_TOO_LONG)
    start = len(history)
    recalled = []
    if memory is not None and memory.active:
        floor = memory.floor(len(history))
        room = remaining
        # In this order: the newest exchange word for word, the memory (pins, then summaries), then more exchanges.
        start, remaining, reminded = _keep_exchanges(
            history, start, max(floor, len(history) - 2), remaining, reminded, reminder, language,
        )
        recall = memory.message(history, room=room, available=remaining)
        if recall is not None:
            recall_cost = message_cost(recall)
            if not reminded and needs_reminder(language, [recall]):
                # The record has non-English letters, so it brings the reminder, which also needs room.
                recall = memory.message(history, room=room, available=remaining - message_cost(reminder))
                if recall is not None and needs_reminder(language, [recall]):
                    recall_cost = message_cost(recall) + message_cost(reminder)
                    reminded = True
                elif recall is not None:
                    recall_cost = message_cost(recall)
            if recall is not None:
                remaining -= recall_cost
                recalled = [recall]
        if start == max(len(history) - 2, 0) or len(history) < 2:
            start, remaining, reminded = _keep_exchanges(history, start, floor, remaining, reminded, reminder, language)
    else:
        start, remaining, reminded = _keep_exchanges(history, start, 0, remaining, reminded, reminder, language)
    if reminded:
        latest.insert(len(latest) if switching else -1, reminder)
    if note is not None and note is not reminder:
        latest.append(note)
    return [system, *recalled, *history[start:], *latest]


def chat_messages(history, prompt, max_tokens, partial=None, *, model, language="en", memory=None):
    """Return the messages to send for a prompt, or to continue its cut-off reply `partial`.

    memory is the compaction.Compaction for this history, or None (see _build_messages).
    """
    return _build_messages(history, prompt, max_tokens, partial, model=model, language=language, memory=memory)


def lookup_messages(history, prompt, max_tokens, passages, partial=None, *, model, language="en", memory=None):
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
                history, prompt, max_tokens, partial, model=model, language=language, excerpts=excerpts,
                memory=memory,
            )
        except ChatError:
            used = used[:-1]
        else:
            return messages, used
    return chat_messages(history, prompt, max_tokens, partial, model=model, language=language, memory=memory), []


def conversation(messages):
    """Return the user and assistant turns of a chat_messages() result, without system messages."""
    return [message for message in messages if message["role"] != "system"]
