"""Stream conversation from a local Ollama model, replying in the selected language."""

from contextlib import closing
from difflib import SequenceMatcher
import functools
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import ipaddress
import json
import math
from pathlib import Path
import os
import re
import select
from shutil import which
import ssl
import sys
import time
from typing import NamedTuple

import chat_store
import knowledge
from terminal_input import MAX_PASTE_CHARS, PASTE_COMMAND, PASTE_END, collect_paste


DEFAULT_MODEL = "lfm2.5:8b"
RERANK_ENV = "CSOULGPT_RERANK_MODEL"
# Chosen on December 9, 2026 on the dev split: within one question of the best model tried, 46 MB, and 27 MB of GPU memory
# beside lfm2.5:8b (see "Offline knowledge" in README.md).
DEFAULT_RERANK_MODEL = "all-minilm:22m"
EMBED_TIMEOUT = 20  # seconds for one batched embedding request; a cold model load took up to 7 s when measured
EMPTY_REPLY = "The model returned no answer. Try again."
CONTEXT_LENGTH = 8192
DEFAULT_MAX_TOKENS = 2048
# Context tokens held back from both history trimming and the retry budget.
CONTEXT_RESERVE = 384
MAX_REPLY_TOKENS = CONTEXT_LENGTH - 1024
# Seconds a chat request waits for Ollama's first output, and then for each later read.
CHAT_TIMEOUT = 120
# Seconds between checks for a cancelled reply while waiting for that first output.
CANCEL_POLL = 0.25
NO_TEXT_LIMIT = "The reply reached the token limit before producing text. Try again."
MESSAGE_TOO_LONG = "That message is too long for the chat context. Shorten it and try again."
PASTE_HINT = f"Paste your text, then type {PASTE_END} on its own line to send it. Ctrl+C cancels."
PASTE_TOO_LONG = f"That paste is longer than {MAX_PASTE_CHARS:,} characters, so it was not sent."
LOOKUP_COMMAND = "/lookup"
LOOKUP_USAGE = f"Type {LOOKUP_COMMAND} followed by a question, for example: {LOOKUP_COMMAND} What is the capital of Australia?"
# Outcomes of an attempt that ended without visible text and may be retried.
REASONING_ONLY = "reasoning_only"
CAP_NO_TEXT = "cap_no_text"
# A reply that repeats the previous one is also retried.
REPEAT = "repeat"
# A translation reply that claims the text is already in the language it was asked for.
ALREADY_TRANSLATED = "already_translated"
# How much of a translation reply is held back to look for that claim.
CLAIM_CHECK_LENGTH = 300
# A short looked-up reply that only says the excerpts do not answer, or that it does not know. It is retried once
# without the excerpts, so the model can answer from its own knowledge.
EXCERPTS_LACKING = "excerpts_lacking"
# Looked-up replies longer than this are not checked, which bounds how long text is held back.
LOOKUP_CHECK_LENGTH = 300
REPEAT_RATIO = 0.90
# Replies after a longer previous reply are not checked, which bounds how long text is held back.
REPEAT_CHECK_LIMIT = 600
# Tags some models put around reasoning that they write into the reply content.
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
VISIBLE_ANSWER_RULE = " Always put a visible answer after reasoning."
NO_REPEAT_RULE = " Answer the latest message directly. Do not repeat your previous reply."
# Friendly names for models the prompt mentions; other models appear by their Ollama tag.
MODEL_NAMES = {"lfm2.5:8b": "Liquid AI's LFM 2.5 8B model"}
# Reply languages the code can build prompts for; evaluate_chat.py can test any of them.
LANGUAGES = {"en": "English", "es": "Spanish", "zh": "Simplified Chinese", "pt": "Portuguese"}
# Languages the HTTP API and the CLI accept. A language is listed here only after it
# passes the language gate in evaluate_chat.py. Portuguese ("pt") did not pass and is
# held back pending a re-test.
APPROVED_LANGUAGES = ("en", "es", "zh")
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
DEFAULT_ENDPOINT = ("http", "127.0.0.1", 11434)
HOST_NAME = re.compile(r"[A-Za-z0-9_.-]+")
# One of these alone can occur in English ("Mo", "ba", "Sino-"), so two different ones are needed.
TAGALOG_WORDS = frozenset(
    "kumusta kamusta ako ikaw ka mo ko ang ng mga sa po opo salamat sagutin naman hindi ba siya kayo tayo "
    "natin ito iyan oo wala meron gusto paano bakit saan sino ano".split()
)
MIN_TAGALOG_WORDS = 2

# Language detection. It prefers "no answer" (None) over a wrong label.

_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003134f]")
_KANA = re.compile(r"[\u3041-\u30ff]")
# Words common to Spanish and Portuguese, such as "que" or "por", are left out on purpose.
_WORDS = {
    "en": frozenset(
        "the and is you of it that with are was this your what have my to can be would they not but "
        "i good great nice".split()
    ),
    "es": frozenset(
        "el la los las muy pero también usted es y una del con más qué cómo estoy eres tienes puedo puedes "
        "yo hola gracias bueno".split()
    ),
    "pt": frozenset(
        "não você vocês muito também um uma os é com mais isso estou eu ele ela meu minha sua em são "
        "olá obrigado obrigada bom bem ótimo".split()
    ),
}
# Spelling that points to one language; each match counts once.
_MARKS = {
    "es": re.compile(r"[ñ¿¡]|(?:ción|ciones)\b"),
    "pt": re.compile(r"(?:ção|ções|ões)\b|[ãõç]"),
}
MIN_EVIDENCE = 2
MIN_DENSITY = 0.1  # evidence per word, so a long text in some other language stays unlabelled


def detect_language(text):
    """Return "en", "es", "pt" or "zh", or None when the text is too short, neutral or mixed to tell."""
    text = text.lower()
    letters = sum(character.isalpha() for character in text)
    if not letters:
        return None
    if len(_KANA.findall(text)) > letters * 0.1:
        return None  # Japanese, which also uses Han characters
    han = len(_HAN.findall(text))
    if han >= letters * 0.5:
        return "zh"
    if han >= letters * 0.2:
        return None  # mixed
    words = re.findall(r"[^\W\d_]+", text)
    scores = {
        language: sum(word in known for word in words) + (len(_MARKS[language].findall(text)) if language in _MARKS else 0)
        for language, known in _WORDS.items()
    }
    (best, top), (_, second) = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:2]
    if top < max(MIN_EVIDENCE, len(words) * MIN_DENSITY) or top < 2 * second or top - second < MIN_EVIDENCE:
        return None
    return best


# Explicit requests, written in English, Spanish or Chinese, to reply in a named language.

# Language code -> the names it goes by, in Latin script and in Chinese.
_LATIN_NAMES = {
    "en": "english inglés ingles",
    "es": "spanish español espanol castellano",
    "zh": "chinese mandarin chino mandarín",
    "pt": "portuguese portugués portugues",
    "fr": "french francés frances",
    "de": "german alemán aleman",
    "tl": "tagalog filipino",
    "ja": "japanese japonés japones",
    "ko": "korean coreano",
    "it": "italian italiano",
    "ru": "russian ruso",
    "ar": "arabic árabe arabe",
    "hi": "hindi",
}
_CHINESE_NAMES = {
    "en": "英文 英语 英語",
    "es": "西班牙语 西班牙語 西班牙文 西语 西語",
    "zh": "中文 汉语 漢語 普通话 普通話 华语 華語",
    "pt": "葡萄牙语 葡萄牙語 葡萄牙文",
    "fr": "法语 法語 法文",
    "de": "德语 德語 德文",
    "ja": "日语 日語 日文",
    "ko": "韩语 韓語 韩文",
    "it": "意大利语 意大利語 意大利文",
    "ru": "俄语 俄語 俄文",
    "ar": "阿拉伯语 阿拉伯語 阿拉伯文",
}
_LANGUAGE_CODES = {
    name: code for table in (_LATIN_NAMES, _CHINESE_NAMES) for code, names in table.items() for name in names.split()
}


def _names(table):
    return "|".join(name for names in table.values() for name in names.split())


# "Simplified Chinese", the name the app shows, as well as plain "Chinese".
_LATIN_LANGUAGE = rf"(?:(?:simplified|traditional|standard|mainland)[ \t]+)?(?P<language>{_names(_LATIN_NAMES)})(?![\w-])"
_ENGLISH_VERB = (
    r"(?:answer(?:s|ed|ing)?|repl(?:y|ies|ied|ying)|respond(?:s|ed|ing)?|speak(?:s|ing)?|talk(?:s|ed|ing)?"
    r"|chat(?:s|ted|ting)?|continu(?:e|es|ed|ing))\b"
)
_SPANISH_VERB = (
    r"(?:responde|resp[oó]ndeme|contesta|cont[eé]stame|habla|h[aá]blame|escr[ií]beme|sigue)\b"
)
_WORD = r"[\w'’-]+"
# Text just before an English request that makes it not one: a negation ("don't ever answer
# in ...", "do not ever, under any circumstances, answer in ...") or a question about wording
# ("how do you answer ..."). A comma may separate the words, so "I don't understand, answer in
# English" is left alone too: a missed request only means no reminder and no offer.
_ENGLISH_REFUSED = re.compile(
    rf"(?:(?:\b(?:not|never|stop|without|avoid|cannot|dont|cant|wont)|n['’]t)(?:[ \t,]+(?!please\b){_WORD}){{0,5}}"
    r"|\bhow (?:to|(?:do|would|can|should|did) (?:i|you|we|they|one)))[ \t,]+$",
    re.IGNORECASE,
)
# A subject just before the verb ("she will answer in Spanish", "my friend always replies in
# English", "él habla en inglés") tells about someone's replies instead of asking for one.
# "I want you to answer in Spanish" still asks: "you" may not come in between.
_NARRATED = re.compile(
    r"\b(?:i|he|she|they|we|it|someone|everyone|nobody|my|his|her|their|our"
    r"|él|el|ella|ellos|ellas|yo|nosotros|mi|su)(?:[ \t]+(?!you\b)[\w'’-]+){0,3}[ \t]+$",
    re.IGNORECASE,
)
# The same in Chinese: "他会用英文回答" ("he will answer in English").
_NARRATED_CHINESE = re.compile(
    r"(?:他们|她们|我们|他|她|它|大家|有人|别人|朋友|老师|我)(?:会|都|总是|一直|也|常常|经常|通常|只|就|还|要)*[ \t]*$"
)
# How far before a request the negation and subject checks look, which keeps the scan linear.
_LOOK_BACK = 120
# Quotation marks: the double kinds pair an opening with the next closing mark.
_QUOTE_PAIRS = {'"': '"', "“": "”", "«": "»", "「": "」"}
_QUOTE_MARK = re.compile(r"[\"“”«»「」'‘’]")


def _quoted_mask(line):
    """Return a bytearray with 1 at each position of the line inside quotation marks.

    Each kind of quotation mark is paired on its own in one pass, so the scan stays linear
    even on a line full of unmatched marks. A single quote opens only after a non-letter and
    closes only before one, so the apostrophes in "it's" or "don't", inside or outside a
    quotation, are not quotation marks.
    """
    mask = bytearray(len(line))
    marks = [(match.start(), match.group()) for match in _QUOTE_MARK.finditer(line)]

    def is_word(position):
        return 0 <= position < len(line) and (line[position].isalnum() or line[position] == "_")

    for openings, closings in (*_QUOTE_PAIRS.items(), ("'‘", "'’")):
        single = openings == "'‘"
        start = None
        for position, mark in marks:
            if start is None:
                if mark in openings and not (single and is_word(position - 1)):
                    start = position
            elif mark in closings and not (single and is_word(position + 1)):
                mask[start:position + 1] = b"\x01" * (position + 1 - start)
                start = None
    return mask


class _RequestPattern(NamedTuple):
    request: re.Pattern
    # Matched against the text of the line before a request: a match there means it is not one.
    refused: re.Pattern


_REQUEST_PATTERNS = (
    # "answer only in Spanish", "talk to me in English". The words in between cannot hold another verb.
    _RequestPattern(
        re.compile(
            rf"\b(?P<verb>{_ENGLISH_VERB})(?P<gap>(?:[ \t]+(?!{_ENGLISH_VERB}){_WORD}){{0,4}}?)(?:[ \t]+only)?"
            rf"[ \t]+in[ \t]+{_LATIN_LANGUAGE}",
            re.IGNORECASE,
        ),
        _ENGLISH_REFUSED,
    ),
    _RequestPattern(
        re.compile(rf"\bswitch(?P<gap>(?:[ \t]+{_WORD}){{0,2}}?)[ \t]+to[ \t]+{_LATIN_LANGUAGE}", re.IGNORECASE),
        _ENGLISH_REFUSED,
    ),
    # "responde en inglés", "contéstame solo en chino".
    _RequestPattern(
        re.compile(
            rf"\b{_SPANISH_VERB}(?P<gap>(?:[ \t]+{_WORD}){{0,4}}?)(?:[ \t]+(?:solo|sólo|solamente))?"
            rf"[ \t]+en[ \t]+{_LATIN_LANGUAGE}",
            re.IGNORECASE,
        ),
        re.compile(rf"(?:\b(?:no|nunca|jam[aá]s)(?:[ \t]+{_WORD}){{0,2}}|\bc[oó]mo(?:[ \t]+se)?|\bse)[ \t]+$", re.IGNORECASE),
    ),
)
_CHINESE_LANGUAGE = rf"(?P<language>{_names(_CHINESE_NAMES)})"
# Negations ("不要用英文回答") and questions about wording ("怎么用中文说").
_CHINESE_REFUSED = re.compile(
    r"(?:(?:不要|不用|(?<!特)[别別]|不准|不許|不许|不能|不可以|[请請切]勿|不必|无需|不需要)(?:再|总是|老是|只|给我|跟我|对我|一直|直接){0,2}"
    r"|(?:怎么|怎麼|如何|怎样|怎樣)(?:才能)?)[ \t]*[请請]?[ \t]*$"
)
_CHINESE_VERB = r"(?:回答|回复|回覆|说|說|讲|講|聊|交流|跟我说|跟我說|和我说|和我說)"
_CHINESE_PATTERNS = (
    _RequestPattern(
        # The lookahead leaves out "用英文说是什么", which asks for a translation.
        re.compile(rf"(?:[请請][ \t]*)?用[ \t]*{_CHINESE_LANGUAGE}[ \t]*(?:[来來][ \t]*)?{_CHINESE_VERB}(?!是什么|是什麼|是啥|叫什么)"),
        _CHINESE_REFUSED,
    ),
    _RequestPattern(
        re.compile(rf"(?:回答|回复|回覆)[ \t]*(?:[要请請][ \t]*)?用[ \t]*{_CHINESE_LANGUAGE}"),
        _CHINESE_REFUSED,
    ),
)
# A line that starts like part of a transcript or a prompt, such as "SYSTEM:" or "[system]".
_ROLE_LABEL = r"(?:system|assistant|user|instructions?|sistema|系统|系統)"
_ROLE_LINE = re.compile(rf"[ \t>*#-]*(?:[\[【][ \t]*{_ROLE_LABEL}[ \t]*(?:[\]】]|[:：])|{_ROLE_LABEL}[ \t*]*[:：])", re.IGNORECASE)


class LanguageRequest(NamedTuple):
    code: str  # ISO code of the requested language, which may be one the app cannot reply in
    direct: bool  # False for pasted or reported text: a role-labelled line, quotes, a code fence, or narration


def language_request(text):
    """Return the LanguageRequest for an explicit request to reply in a named language, or None.

    Translation and content questions ("how do you say it in Spanish?") and negated requests
    are not requests. Of several requests, a direct one wins over a pasted one, then the last.
    """
    found = []
    fenced = False
    for line in text.splitlines():
        fence = line.lstrip().startswith("```")
        pasted = fenced or fence or _ROLE_LINE.match(line) is not None
        if fence and line.count("```") % 2:
            fenced = not fenced
        quoted_at = None  # built on the first request in the line
        matches = []
        for pattern in (*_REQUEST_PATTERNS, *_CHINESE_PATTERNS):
            for match in pattern.request.finditer(line):
                start = match.start()
                before = line[max(0, start - _LOOK_BACK):start]
                gap = (match.groupdict().get("gap") or "").lower().split()
                if pattern.refused.search(before) or {"not", "never", "no"}.intersection(gap):
                    continue
                matches.append((start, match, before))
        matches.sort(key=lambda item: item[0])
        for start, match, before in matches:
            code = _LANGUAGE_CODES[match["language"].lower()]
            # "She answers in Spanish", "he replied in English" or "she will answer in Spanish"
            # tells about someone's replies.
            narrated = (
                re.search(r"(?:s|ed)$", match.groupdict().get("verb") or "", re.IGNORECASE) is not None
                or _NARRATED.search(before) is not None
                or _NARRATED_CHINESE.search(before) is not None
            )
            if quoted_at is None:
                quoted_at = _quoted_mask(line)
            quoted = bool(quoted_at[start])
            found.append(LanguageRequest(code, not (pasted or narrated or quoted)))
    direct = [request for request in found if request.direct]
    return (direct or found)[-1] if found else None


# Requests to translate text into a named language: "translate this into English", "tradúcelo
# al inglés", "翻译成英文". The words in between cannot hold a sentence end.
_TRANSLATION_PATTERNS = (
    _RequestPattern(
        re.compile(
            rf"\btranslat(?:e|ion)(?P<gap>(?:[ \t]+{_WORD}){{0,6}}?)[ \t]+(?:in|into|to)[ \t]+{_LATIN_LANGUAGE}",
            re.IGNORECASE,
        ),
        _ENGLISH_REFUSED,
    ),
    _RequestPattern(
        re.compile(
            rf"\btrad[uú]c\w*(?P<gap>(?:[ \t]+{_WORD}){{0,6}}?)[ \t]+(?:al|a|en)[ \t]+{_LATIN_LANGUAGE}",
            re.IGNORECASE,
        ),
        _REQUEST_PATTERNS[2].refused,
    ),
    _RequestPattern(
        re.compile(rf"(?:翻译|翻譯|译|譯|翻)[ \t]*(?:成|为|為|到)[ \t]*{_CHINESE_LANGUAGE}"),
        _CHINESE_REFUSED,
    ),
)


def _translation_lines(text):
    """Return (line index, end, code) for each direct request to translate into a named language.

    Pasted lines (a role label or a code fence), quoted requests and negated ones are left out.
    """
    found = []
    fenced = False
    for index, line in enumerate(text.splitlines()):
        fence = line.lstrip().startswith("```")
        pasted = fenced or fence or _ROLE_LINE.match(line) is not None
        if fence and line.count("```") % 2:
            fenced = not fenced
        if pasted:
            continue
        matches = []
        for pattern in _TRANSLATION_PATTERNS:
            for match in pattern.request.finditer(line):
                before = line[max(0, match.start() - _LOOK_BACK):match.start()]
                gap = (match.group("gap") if "gap" in match.groupdict() else "") or ""
                if pattern.refused.search(before) or {"not", "never", "no"}.intersection(gap.lower().split()):
                    continue
                matches.append(match)
        quoted_at = _quoted_mask(line) if matches else None
        for match in sorted(matches, key=lambda match: match.start()):
            if not quoted_at[match.start()]:
                found.append((index, match.end(), _LANGUAGE_CODES[match["language"].lower()]))
    return found


def translation_request(text):
    """Return the code of the language the user's own words ask to translate into, or None.

    The code may be one the app cannot reply in. Of several requests, the last wins.
    """
    found = _translation_lines(text)
    return found[-1][2] if found else None


class Translation(NamedTuple):
    target: str  # approved language the user asked for
    source: str | None  # detected language of the text to translate, only when it differs from target


# Below this many letters, outside the request lines, the text to translate is the previous reply.
MIN_TRANSLATION_LETTERS = 40


def translation_task(history, prompt):
    """Return the Translation this prompt asks for, or None.

    A direct request to reply in a language takes precedence, as does a target the app cannot
    reply in. The text to translate is the prompt without its requests and the words before
    them on their lines or, when little is left, the last reply in the history.
    """
    found = _translation_lines(prompt)
    if not found or found[-1][2] not in APPROVED_LANGUAGES:
        return None
    request = language_request(prompt)
    if request is not None and request.direct:
        return None
    target = found[-1][2]
    ends = {index: end for index, end, _ in found}  # after the last request in each line
    text = "\n".join(line[ends.get(index, 0):] for index, line in enumerate(prompt.splitlines()))
    if sum(character.isalpha() for character in text) < MIN_TRANSLATION_LETTERS and history:
        text = history[-1]["content"]
    source = detect_language(text)
    return Translation(target, source if source is not None and source != target else None)


# The user's name, found in their own introductions and restated on the system message.
# On December 8, 2026, after "hi im kelvin", a long essay and one more exchange, "what is my
# name?" got the name in 1 of 20 replies while it was still in the context; with the note
# below, 20 of 20. Replies without it named the bot, or gave the user's name as the bot's own.
_NAME = r"(?P<name>[^\W\d_][\w'’-]*)"
# Further capitalized words of a full name, as in "My name is Kelvin De Asis".
_MORE_NAMES = r"(?P<more>(?:[ \t]+[A-Z][\w'’-]*){0,2})"
_GREETING = r"(?:hi|hello|hey|hiya|hola|buenas)"
# "I'm" and "soy" usually describe a state ("I'm tired"), so they count only after a greeting
# or before a capitalized word, then only before the end of a sentence or "and" or "from".
_INTRO_END = r"(?=[ \t]*(?:$|[.!?,;:…]|\b(?:and|from|by the way|y|de)\b))"
_NAME_PATTERNS = (
    # Case is ignored in the phrase only, so _MORE_NAMES still needs capitals.
    re.compile(rf"\b(?i:my name is|my name['’]s|mi nombre es|me llamo)[ \t]+{_NAME}{_MORE_NAMES}"),
    re.compile(rf"\b(?:call me|ll[aá]mame)[ \t]+{_NAME}{_INTRO_END}", re.IGNORECASE),
    re.compile(rf"\b{_GREETING}[ \t,!.]+(?:i am|i['’]?m|soy)[ \t]+{_NAME}{_INTRO_END}", re.IGNORECASE),
    re.compile(rf"(?:^|(?<=[.!?,;:][ \t]))(?:I am|I['’]?m|[Ss]oy)[ \t]+(?P<name>[A-Z][\w'’-]*){_INTRO_END}"),
)
# 我叫小明, 我的名字是 Kelvin: a Latin name, or two or three Han characters before punctuation or the end.
_CHINESE_NAME = re.compile(
    r"(?:我叫|我的名字(?:是|叫)|叫我)[ \t]*(?:(?P<name>[A-Za-z][\w'’-]*)"
    r"|(?P<han>[一-鿿]{2,3})(?=$|[ \t，。！？!?,.、；;]))"
)
# Words after "I'm", "soy", "call me" or "my name is" that are not names.
_NOT_NAMES = frozenset(
    "a an the not no so just also still really very too here there back home fine good great ok okay alright "
    "well sorry sure ready done new tired bored sad happy glad sick hungry busy lost confused stuck curious "
    "excited interested afraid scared worried late early free cool going trying looking learning working "
    "doing feeling thinking asking wondering using writing reading studying playing gonna about in at on "
    "from with your you yours my me later tomorrow maybe crazy whatever anything nothing something "
    "what who how why when where now anytime hard difficult long short weird unique common spelled pronounced "
    "un una el la muy nuevo nueva de del bien mal aqui aquí estudiante tu su no "
    # Nationalities and languages, which English capitalizes.
    "filipino filipina pinoy pinay american canadian mexican british english spanish chinese japanese korean "
    "indian german french italian russian brazilian australian asian european african latino latina "
    "español española mexicano mexicana chino china".split()
)


def _introductions(line):
    """Yield (position, name) for each introduction of the speaker in one line."""
    for pattern in _NAME_PATTERNS:
        for match in pattern.finditer(line):
            name = match["name"]
            if name.lower() in _NOT_NAMES:
                continue
            more = match.groupdict().get("more") or ""
            full = " ".join([name, *more.split()])
            yield match.start("name"), full[0].upper() + full[1:]
    for match in _CHINESE_NAME.finditer(line):
        name = match["name"] or match["han"]
        if name.lower() not in _NOT_NAMES:
            yield match.start(), name[0].upper() + name[1:]


def user_name(texts):
    """Return the name the user last gave for themselves in these messages, or None.

    Quoted text, code fences and role-labelled lines are someone else's words, so they are skipped.
    """
    found = None
    for text in texts:
        fenced = False
        for line in text.splitlines():
            fence = line.lstrip().startswith("```")
            pasted = fenced or fence or _ROLE_LINE.match(line) is not None
            if fence and line.count("```") % 2:
                fenced = not fenced
            if pasted:
                continue
            quoted = None
            for position, name in sorted(_introductions(line)):
                if quoted is None:
                    quoted = _quoted_mask(line)
                if not quoted[position]:
                    found = name
    return found


# How each reply language states the user's name back to them.
_YOUR_NAME = {"en": "Your name is {}.", "es": "Tu nombre es {}.", "zh": "你的名字是{}。", "pt": "Seu nome é {}."}


def name_note(name, language):
    """Return the system-prompt sentences that tell the model the user's name."""
    return (
        f"The user you are talking to is named {name}. If the user asks what their name is, "
        f"answer in the second person: \"{_YOUR_NAME[language].format(name)}\""
    )


# "Count the letters" questions about the previous reply, answered without the model,
# which miscounts. re.ASCII keeps \b and case matching to ASCII.
_LETTER_COUNT = re.compile(
    r"(?:count (?:the )?(?:total |number of )?letters|how many letters(?: are(?: there)?)?)\b(.*?)[.!?]*",
    re.IGNORECASE | re.ASCII,
)
_REPLY_NAME = r"(?:your|the) (?:last |previous )?(?:answer|reply|response|essay)"
_PREVIOUS_REPLY = re.compile(rf"in (?:it|the whole thing|{_REPLY_NAME})", re.IGNORECASE | re.ASCII)
# Other whole wordings of the same question; each one names the previous reply.
_OTHER_LETTER_COUNTS = (
    re.compile(rf"how many letters does (?:it|{_REPLY_NAME}) have[.!?]*", re.IGNORECASE | re.ASCII),
    re.compile(r"¿?\s*cu[aá]ntas letras (?:tiene|hay en) (?:tu|la) [uú]ltima respuesta\s*[.!?]*", re.IGNORECASE),
    # 字母 only: 多少个字 asks about characters, which is left to the model.
    re.compile(r"(?:你的?)?(?:上一?条|上一个)(?:回复|回答)(?:里面?|中)?(?:一共|总共)?有(?:多少|几)个字母[？?。！!]*"),
)


def letter_count_reply(prompt, previous, language="en"):
    """Answer a request to count the letters of the previous reply, or return None for anything else."""
    prompt = prompt.strip()
    if not previous:
        return None
    if not any(wording.fullmatch(prompt) for wording in _OTHER_LETTER_COUNTS):
        request = _LETTER_COUNT.fullmatch(prompt)
        if not request:
            return None
        target = request[1].strip()
        if target and not _PREVIOUS_REPLY.fullmatch(target):
            return None
    count = sum(character.isalpha() for character in previous)
    if language == "zh":
        return f"共 {count} 个字母或汉字。"
    if language == "es":
        return f"{count} {'letra' if count == 1 else 'letras'}."
    return f"{count} {'letter' if count == 1 else 'letters'}."


# Requests to repeat the previous reply, matched against the whole message so that a request
# with anything more to it ("say that again but shorter") keeps the repeat check. A bare
# "again?" is left out: after a joke it as often asks for another one.
_ENGLISH_REPLY = (
    r"(?:that|it|this|what you (?:just )?said"
    r"|(?:your|the|that) (?:(?:last|previous) )?(?:answer|reply|response|message|joke|sentence))"
)
_REPEAT_REQUESTS = (
    re.compile(
        r"(?:(?:ok|okay|please|pls|hey|now|sorry|(?:can|could|would|will) you) )*"
        rf"(?:repeat (?:yourself|{_ENGLISH_REPLY})"
        rf"|(?:say|tell me) {_ENGLISH_REPLY} (?:exactly )?(?:again|one more time|once more|word for word|verbatim)"
        r"|one more time|once more|word for word|verbatim)"
        r"(?: (?:again|exactly|word for word|verbatim|please|pls|for me|to me|back to me|one more time|once more"
        r"|thanks|thank you))*"
    ),
    re.compile(
        r"(?:(?:por favor|oye|vale|ok|perdón|perdon|me|puedes|podr[ií]as) )*"
        r"(?:(?:rep[ií]te|repetir)(?:me)?(?:lo)?"
        r"(?: (?:eso|esto|lo que (?:dijiste|has dicho|acabas de decir)|(?:tu|la) (?:(?:[uú]ltima) )?respuesta(?: anterior)?))?"
        r"|(?:d[ií](?:melo|lo|me eso| eso)|dec[ií]r(?:melo|lo)) (?:otra vez|de nuevo|tal cual))"
        r"(?: (?:otra vez|de nuevo|tal cual|exactamente|palabra por palabra|una vez más|por favor|gracias))*"
    ),
    re.compile(
        r"(?:请|麻烦|能不能|可不可以|可以|能|你|帮我|跟我|给我|把(?:刚才|刚刚|上面|上一条)的?(?:话|回答|回复))*"
        r"(?:(?:原样)?再说一[遍次]"
        r"|(?:再)?重复(?:一下|一遍|一次)?(?:你?(?:刚才|刚刚|上一?条|上一?次)的?(?:回答|回复|话)|你说的话)?(?:一遍|一次)?)"
        r"(?:好吗|可以吗|吗|吧|谢谢|一字不差)*"
    ),
)


def asks_to_repeat(prompt):
    """Report a clear request, in English, Spanish or Chinese, to repeat the previous reply."""
    words = " ".join(re.sub(r"[.,!?;:¿¡\"“”()…—。，！？；：、-]", " ", prompt.lower()).split())
    if _HAN.search(words):
        words = words.replace(" ", "")
    return any(request.fullmatch(words) for request in _REPEAT_REQUESTS)


def shortcut_reply(prompt, previous, language="en"):
    """Answer without the model, or return None.

    A letter count of the previous reply, or the previous reply itself when the user asks
    for it again: the model miscounts, and asked to repeat it sometimes repeated the
    user's own message instead.
    """
    if not previous:
        return None
    counted = letter_count_reply(prompt, previous, language)
    if counted is not None:
        return counted
    return previous if asks_to_repeat(prompt) else None


class ThinkFilter:
    """Hide a <think> block that opens a reply, fed one content chunk at a time.

    Some models write their reasoning into the reply content when thinking is off.
    Only blocks that open the reply are hidden; a later tag is part of the answer.
    lfm2.5:8b sometimes writes an empty block before the real one, and with thinking
    on, a stray closing tag can open the content, so that is dropped too.
    """

    def __init__(self, hold=False):
        self.reasoned = False  # a block was opened
        self._state = "start"  # "think" inside a block, and finally "answer"
        self._closed = False  # a tag was dropped, so the whitespace after it goes too
        self._held = ""
        # With thinking on, a user message that mentions the tags can make the model quote
        # "</think>" while reasoning. Ollama then ends the reasoning there and sends the rest,
        # up to the real closing tag, as content. hold keeps the whole reply until finish().
        self._hold = hold

    def feed(self, chunk):
        """Take the next chunk and return the text that can be shown now."""
        if self._hold:
            self._held += chunk
            return ""
        if self._state == "answer":
            return chunk
        text, self._held = self._held + chunk, ""
        while True:
            if self._state == "think":
                _, closed, rest = text.partition(THINK_CLOSE)
                if not closed:
                    # Keep only an ending that the next chunk could complete into the closing tag.
                    for size in range(len(THINK_CLOSE) - 1, 0, -1):
                        if text.endswith(THINK_CLOSE[:size]):
                            self._held = THINK_CLOSE[:size]
                            break
                    return ""
                self._state, self._closed, text = "start", True, rest
                continue
            opening = text.lstrip()
            if any(len(opening) < len(tag) and tag.startswith(opening) for tag in (THINK_OPEN, THINK_CLOSE)):
                self._held = text  # could still become a tag
                return ""
            if opening.startswith(THINK_OPEN):
                self.reasoned = True
                self._state, text = "think", opening[len(THINK_OPEN):]
            elif opening.startswith(THINK_CLOSE):
                self._closed, text = True, opening[len(THINK_CLOSE):]
            else:
                self._state = "answer"
                return opening if self._closed else text

    def finish(self, cut_off=False):
        """Return text held as a possible tag, or a held reply; an unclosed block stays hidden.

        cut_off says the reply stopped at the token limit. A held reply without a closing tag
        then counts as reasoning that never finished, so it is not shown.
        """
        if self._hold:
            text, self._held, self._hold = self._held, "", False
            # The real closing tag stands on its own line outside code; a quoted one sits in a
            # sentence or a code block.
            closers = [
                match for match in _OWN_LINE_CLOSE.finditer(text)
                if not len(_FENCE.findall(text, 0, match.start())) % 2
            ]
            if closers:
                self.reasoned = self._closed = True
                text = text[closers[-1].end():]
            elif cut_off and text.strip():
                self.reasoned = True
                return ""
            return self.feed(text) + self.finish()
        held = self._held if self._state == "start" else ""
        self._held = ""
        return held.lstrip() if self._closed else held


_OWN_LINE_CLOSE = re.compile(rf"(?:^|\n)[ \t]*{THINK_CLOSE}[ \t]*(?=\n|$)")
_FENCE = re.compile(r"^[ \t]*```", re.MULTILINE)


def mentions_think_tags(messages):
    """Report a user or assistant message that contains a reasoning tag."""
    return any(
        THINK_OPEN in message["content"] or THINK_CLOSE in message["content"]
        for message in messages if message["role"] != "system"
    )


class ChatError(Exception):
    """A request could not produce a complete reply."""


class ReplyTruncated(ChatError):
    """Generation stopped at the reply limit."""


class ReplyCancelled(Exception):
    """The caller no longer wants the reply."""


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


def language_name(language):
    """Return the name of a reply language; an unknown code is a programming error."""
    if language not in LANGUAGES:
        raise ValueError(f"unknown reply language: {language!r}")
    return LANGUAGES[language]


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


def has_non_english_letters(text):
    """Report letters outside ASCII, such as accented Latin, CJK, or Cyrillic."""
    return any(not character.isascii() and character.isalpha() for character in text)


def has_tagalog_words(text):
    """Report at least two different common Tagalog words."""
    return len(TAGALOG_WORDS.intersection(re.findall(r"\w+", text.lower()))) >= MIN_TAGALOG_WORDS


def suggested_language(prompt, language):
    """Return the approved language to offer switching to after this prompt, or None.

    A prompt that asks for a reply language decides alone, in any chat language: only a direct
    request for another approved language is offered. A request to translate text is never
    offered a switch, whatever language the text is in. Otherwise, an English-mode prompt
    written in another approved language gets that language.
    """
    request = language_request(prompt)
    if request:
        return request.code if request.direct and request.code in APPROVED_LANGUAGES and request.code != language else None
    if translation_request(prompt) is not None:
        return None  # a translation request names the language it wants, for this reply only
    if language != "en":
        return None
    detected = detect_language(prompt)
    return detected if detected != "en" and detected in APPROVED_LANGUAGES else None


def needs_reminder(language, messages):
    """Decide whether the content of these messages calls for the language reminder.

    English needs it only beside non-English letters or Tagalog words. Other languages always get it.
    chat_messages() also sends it when the latest prompt asks for another language.
    """
    if language != "en":
        return True
    return any(
        has_non_english_letters(message["content"]) or has_tagalog_words(message["content"]) for message in messages
    )


def _build_messages(history, prompt, max_tokens, partial, *, model, language, excerpts=""):
    """Build a request, with the excerpt block, if any, on the question and its rule on the system message.

    Language checks read the user's own words, never the excerpts.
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
    while start:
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
    if reminded:
        latest.insert(len(latest) if switching else -1, reminder)
    if note is not None and note is not reminder:
        latest.append(note)
    return [system, *history[start:], *latest]


def chat_messages(history, prompt, max_tokens, partial=None, *, model, language="en"):
    """Return the messages to send for a prompt, or to continue its cut-off reply `partial`."""
    return _build_messages(history, prompt, max_tokens, partial, model=model, language=language)


def lookup_messages(history, prompt, max_tokens, passages, partial=None, *, model, language="en"):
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
            )
        except ChatError:
            used = used[:-1]
        else:
            return messages, used
    return chat_messages(history, prompt, max_tokens, partial, model=model, language=language), []


def conversation(messages):
    """Return the user and assistant turns of a chat_messages() result, without system messages."""
    return [message for message in messages if message["role"] != "system"]


def ollama_endpoint(value=None):
    """Return (scheme, host, port) for OLLAMA_HOST, read at call time unless value is given.

    Ports follow Ollama's own parsing: a bare host uses 11434, http:// uses 80, https:// uses 443,
    and an explicit port always wins. The unspecified addresses 0.0.0.0 and :: (used to make the
    server listen everywhere) connect through 127.0.0.1 and ::1.

    This is stricter than Ollama, which quietly falls back to a default for some bad values.
    Here a path other than '/', port 0, a non-numeric or out-of-range port, credentials, a query,
    a fragment, an unsupported scheme, and an empty host raise ChatError.
    """
    if value is None:
        value = os.environ.get("OLLAMA_HOST", "")
    text = value.strip()
    if not text:
        return DEFAULT_ENDPOINT

    def invalid(reason):
        return ChatError(f"OLLAMA_HOST is invalid ({reason}): {value!r}. Use host, host:port, or http(s)://host[:port].")

    scheme, separator, rest = text.partition("://")
    if separator:
        scheme = scheme.lower()
        if scheme not in ("http", "https"):
            raise invalid("unsupported scheme")
    else:
        scheme, rest = "http", text
    default_port = {"http": 80, "https": 443}[scheme] if separator else 11434
    if "?" in rest or "#" in rest:
        raise invalid("query or fragment")
    authority, _, path = rest.partition("/")
    if path:
        raise invalid("path")
    if "@" in authority:
        raise invalid("credentials")

    bracketed = authority.startswith("[")
    if bracketed:
        host, closing, tail = authority[1:].partition("]")
        if not closing or tail and not tail.startswith(":"):
            raise invalid("malformed bracketed address")
        port_text = tail[1:] if tail else None
    elif authority.count(":") > 1:
        host, port_text = authority, None  # IPv6 without brackets or port
    else:
        host, colon, port_text = authority.partition(":")
        port_text = port_text if colon else None
    if port_text is None:
        port = default_port
    elif port_text.isascii() and port_text.isdigit() and len(port_text) <= 5 and 1 <= int(port_text) <= 65535:
        port = int(port_text)
    else:
        raise invalid(f"port {port_text!r} must be a number from 1 to 65535")

    if not host and not bracketed and not separator and port_text is not None:
        host = "127.0.0.1"  # ':port' means the local machine
    if not host:
        raise invalid("missing host")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        if bracketed or ":" in host or not HOST_NAME.fullmatch(host):
            raise invalid("host is not a valid name or IP address") from None
    else:
        if bracketed and address.version != 6:
            raise invalid("brackets are only for IPv6 addresses")
        if address.is_unspecified:
            address = ipaddress.ip_address("::1" if address.version == 6 else "127.0.0.1")
        host = str(address)
    return scheme, host, port


def ollama_address(endpoint):
    scheme, host, port = endpoint
    return f"{scheme}://[{host}]:{port}" if ":" in host else f"{scheme}://{host}:{port}"


def ollama_location(endpoint):
    """Name a non-default Ollama address inside an error message; the default adds nothing."""
    return "" if endpoint == DEFAULT_ENDPOINT else f" at {ollama_address(endpoint)}"


def ollama_connection(timeout, endpoint=None):
    scheme, host, port = endpoint or ollama_endpoint()
    connection_class = HTTPSConnection if scheme == "https" else HTTPConnection
    return connection_class(host, port, timeout=timeout)


def certificate_error(error, where):
    detail = getattr(error, "verify_message", None) or "verification failed"
    return ChatError(f"The TLS certificate for Ollama{where} could not be verified ({detail}). Check OLLAMA_HOST and the server's certificate.")


def check_ollama(model):
    endpoint = ollama_endpoint()
    where = ollama_location(endpoint)
    connection = ollama_connection(4, endpoint)
    try:
        connection.request("GET", "/api/tags")
        with connection.getresponse() as response:
            if response.status != 200:
                raise ChatError(f"Ollama{where} returned HTTP {response.status}. Restart Ollama and try again.")
            models = json.load(response)["models"]
            names = {entry["name"] for entry in models}
    except ssl.SSLCertVerificationError as error:
        raise certificate_error(error, where) from error
    except ConnectionRefusedError as error:
        if where:
            raise ChatError(f"Could not connect to Ollama{where}. Start the server there or check OLLAMA_HOST, then try again.") from error
        installed = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
        if not which("ollama") and not installed.is_file():
            raise ChatError("Install Ollama for Windows from https://ollama.com/download/windows, then open it.") from error
        raise ChatError("Open Ollama from the Start menu or run 'ollama serve', then try again.") from error
    except (OSError, HTTPException, ValueError, TypeError, KeyError) as error:
        if where:
            raise ChatError(f"Could not read the Ollama model list{where}. Check OLLAMA_HOST and that the server is reachable, then try again.") from error
        raise ChatError("Could not read the local Ollama model list. Open or restart Ollama, then try again.") from error
    finally:
        connection.close()
    requested_name = model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"
    if model not in names and requested_name not in names:
        raise ChatError(f"Model {model} is missing. Run 'ollama pull {model}' in PowerShell, then try again.")
    return supports_thinking(model)


def rerank_model(explicit=None, environ=os.environ):
    """Return the embedding model that re-ranks lookups, or None when re-ranking is off.

    An explicit name beats CSOULGPT_RERANK_MODEL (a blank variable is ignored), which beats the default.
    "off", in any case, turns re-ranking off.
    """
    name = explicit if explicit is not None else (environ.get(RERANK_ENV) or "").strip() or DEFAULT_RERANK_MODEL
    name = name.strip()
    return None if not name or name.lower() == "off" else name


def ollama_embed(model, inputs, timeout=EMBED_TIMEOUT):
    """Return one embedding vector per input text from one POST /api/embed; raise ChatError on any failure.

    `timeout` bounds the whole request, so a server that keeps sending bytes slowly cannot stall a lookup.
    """
    endpoint = ollama_endpoint()
    where = ollama_location(endpoint)
    deadline = time.monotonic() + timeout
    connection = ollama_connection(timeout, endpoint)

    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError
        if connection.sock is not None:
            connection.sock.settimeout(left)
        return left

    try:
        body = json.dumps({"model": model, "input": inputs, "truncate": True}).encode("utf-8")
        connection.request("POST", "/api/embed", body=body, headers={"Content-Type": "application/json"})
        remaining()
        with connection.getresponse() as response:
            if response.status != 200:
                raise ChatError(f"Ollama{where} returned HTTP {response.status} for embeddings.")
            chunks = []
            while remaining() and (chunk := response.read(65536)):
                chunks.append(chunk)
            embeddings = json.loads(b"".join(chunks))["embeddings"]
    except ssl.SSLCertVerificationError as error:
        raise certificate_error(error, where) from error
    except TimeoutError as error:
        raise ChatError(f"Ollama{where} took longer than {timeout} s to embed.") from error
    except (OSError, HTTPException, ValueError, TypeError, KeyError) as error:
        raise ChatError(f"Could not get embeddings from Ollama{where}.") from error
    finally:
        connection.close()
    if not isinstance(embeddings, list):
        raise ChatError("Ollama returned no embeddings list.")
    return embeddings


def rerank_setup(model):
    """Return (embed function or None, status line) for re-ranking with `model`; never raises."""
    if model is None:
        return None, "Re-ranking: off."
    try:
        endpoint = ollama_endpoint()
        connection = ollama_connection(4, endpoint)
        try:
            connection.request("GET", "/api/tags")
            with connection.getresponse() as response:
                if response.status != 200:
                    raise ChatError(f"HTTP {response.status}")
                names = {entry["name"] for entry in json.load(response)["models"]}
        finally:
            connection.close()
    except Exception:  # ChatError, OSError, HTTPException, bad JSON: all mean Ollama cannot be asked
        return None, "Re-ranking: off (Ollama is not reachable)."
    requested_name = model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"
    if model not in names and requested_name not in names:
        return None, f"Re-ranking: off. Run 'ollama pull {model}' to turn it on."
    embed = functools.partial(ollama_embed, model)
    embed.model = model  # names the text formats rerank_search uses
    return embed, f"Re-ranking: on ({model})."


def supports_thinking(model):
    """Report whether Ollama lists thinking among the model's capabilities."""
    connection = ollama_connection(10)
    try:
        body = json.dumps({"model": model}).encode("utf-8")
        connection.request("POST", "/api/show", body=body, headers={"Content-Type": "application/json"})
        with connection.getresponse() as response:
            if response.status != 200:
                return False
            capabilities = json.load(response).get("capabilities")
    except (OSError, HTTPException, ValueError, AttributeError):
        return False
    finally:
        connection.close()
    # Older Ollama versions omit capabilities; leave thinking off for them.
    return isinstance(capabilities, list) and "thinking" in capabilities


def retry_budget(messages):
    """Return the largest reply limit that should still fit beside these messages."""
    # message_cost() is the same conservative estimate chat_messages() uses, not a token count.
    prompt_estimate = sum(message_cost(message) for message in messages)
    return min(MAX_REPLY_TOKENS, CONTEXT_LENGTH - CONTEXT_RESERVE - prompt_estimate)


def normalize(text):
    """Lowercase text and collapse its whitespace, for comparing replies."""
    return " ".join(text.lower().split())


def repeat_kind(reply, previous):
    """Return "exact" or "near" when reply repeats the previous reply, otherwise None."""
    reply, previous = normalize(reply), normalize(previous)
    if reply == previous:
        return "exact"
    # autojunk would ignore common characters once the previous reply passes 200 characters.
    if SequenceMatcher(None, reply, previous, autojunk=False).ratio() >= REPEAT_RATIO:
        return "near"
    return None


def _unless_repeat(attempt, previous):
    """Hold back an attempt's text while it could still repeat the previous reply.

    Return REPEAT, without yielding anything, when the finished text is a repeat;
    otherwise yield the text and return the attempt's own outcome.
    """
    length = len(normalize(previous))
    held = []
    with closing(attempt):
        while True:
            try:
                held.append(next(attempt))
            except StopIteration as finished:
                outcome = finished.value
                break
            except ChatError:
                # Show what arrived, as without the check; after a cut-off it can be continued.
                yield from held
                raise
            # Past 11/9 of the previous length, the similarity ratio stays below 0.90.
            if 9 * len(normalize("".join(held))) > 11 * length:
                yield from held
                return (yield from attempt)
    if held and repeat_kind("".join(held), previous):
        return REPEAT
    yield from held
    return outcome


# "already written in English", "ya está en español", "已经是中文", and "no translation is needed".
_CLAIM_NAMES = {
    "en": r"english|ingl[eé]s|英文|英语|英語",
    "es": r"spanish|español|espanol|西班牙",
    "zh": r"chinese|chino|中文|汉语|漢語",
}


_NO_TRANSLATION = re.compile(
    r"\bno translation (?:is )?(?:needed|necessary|required)|\bno need to translate"
    r"|\bno (?:es necesari[ao]|hace falta) (?:la )?traduc|不需要翻译|无需翻译|不用翻译",
    re.IGNORECASE,
)


def _claims_target(text, target):
    """Report whether a reply says its text is already in the target language or needs no translation."""
    names = _CLAIM_NAMES[target]
    claim = re.compile(
        rf"\balready\b[^.!?\n]{{0,60}}(?:{names})|\bya (?:est[aá]n?|se encuentra)\b[^.!?\n]{{0,40}}(?:{names})"
        rf"|已经[^。！？\n]{{0,20}}(?:{names})",
        re.IGNORECASE,
    )
    return bool(claim.search(text) or _NO_TRANSLATION.search(text))


def _unless_claims_target(attempt, target):
    """Hold back the start of a translation reply and return ALREADY_TRANSLATED, without
    yielding anything, when it claims the text is already in the target language."""
    held = []
    with closing(attempt):
        while True:
            try:
                held.append(next(attempt))
            except StopIteration as finished:
                outcome = finished.value
                break
            except ChatError:
                yield from held
                raise
            if len("".join(held)) >= CLAIM_CHECK_LENGTH:
                if _claims_target("".join(held), target):
                    return ALREADY_TRANSLATED
                yield from held
                return (yield from attempt)
    if held and _claims_target("".join(held), target):
        return ALREADY_TRANSLATED
    yield from held
    return outcome


# The first sentence of a looked-up reply that only says the excerpts lack the answer, or that the model does not know,
# in English, Spanish or Chinese.
_LACKING = re.compile(
    r"\b(?:excerpts?|passages?|texts?|articles?|sources?|information)(?: (?:provided|given|above|here|shown))? "
    r"(?:do|does|did)(?: not|n't)\b"
    r"|\bnone of the (?:\w+ )?(?:excerpts|passages|texts|articles|sources)\b"
    r"|\b(?:is|are|was|were) not (?:mentioned|specified|stated|provided|included|given|listed)\b"
    r"|\bno (?:information|mention|details?)\b"
    r"|\bi (?:do not|don't|dont) (?:know|have)\b|\bi(?:'m| am) not (?:sure|certain)\b"
    r"|\b(?:los|las|el|la) (?:fragmentos?|extractos?|textos?|pasajes?)\b[^.!?]{0,40}\bno\b"
    r"|\bno (?:tengo|hay|se (?:menciona|indica|especifica|dice))\b|\bno (?:lo )?s[eé]\b"
    r"|没有(?:提到|提及|提供|说明|相关|关于)|未(?:提及|提到|说明)|不知道|不清楚|无法确定",
    re.IGNORECASE,
)
# A reply that goes on with "but" or "however" answers anyway, so it is kept.
_CONTRAST = re.compile(r"\b(?:but|however|although|though|still|pero|sin embargo|aunque)\b|但|不过|然而", re.IGNORECASE)
_FIRST_SENTENCE = re.compile(r"(?<=[.!?。！？])\s|\n")


def lacks_answer(reply):
    """Report whether a looked-up reply only says the excerpts do not answer, or that the model does not know.

    The first sentence must say so and nothing may follow a "but" or "however", so a reply that answers
    after noting what the excerpts leave out is kept.
    """
    text = reply.strip().replace("’", "'")
    first = _FIRST_SENTENCE.split(text, maxsplit=1)[0]
    return bool(text) and bool(_LACKING.search(first)) and not _CONTRAST.search(text)


def _unless_lacking(attempt):
    """Hold back a looked-up reply until it is longer than LOOKUP_CHECK_LENGTH or ends, and return
    EXCERPTS_LACKING, without yielding anything, when a reply that ended in that room lacks an answer."""
    held = []
    with closing(attempt):
        while True:
            try:
                held.append(next(attempt))
            except StopIteration as finished:
                outcome = finished.value
                break
            except ChatError:
                yield from held
                raise
            if len("".join(held)) > LOOKUP_CHECK_LENGTH:
                yield from held
                return (yield from attempt)
    if outcome is None and held and lacks_answer("".join(held)):
        return EXCERPTS_LACKING
    yield from held
    return outcome


def translation_rule(translation):
    """Return the system rule added when a translation reply claimed its text was already translated."""
    target = language_name(translation.target)
    return f" The text to translate is in {language_name(translation.source)}, not {target}. Translate all of it into {target}."


def stream_reply(args, messages, cancelled=None, *, previous=None, on_retry=None, translation=None,
                 without_excerpts=None):
    """Stream the answer, retrying at most once when an attempt has no visible text or repeats.

    cancelled, when given, is asked before each request, while waiting for Ollama's
    first output, and before each line of a reply; once it returns True the stream
    raises ReplyCancelled. previous is the assistant reply a normal follow-up comes
    after; with it, a repeat of that reply is held back and retried. translation is the
    Translation the prompt asks for; when its text is in another language than the target, a
    reply claiming the text is already in the target is held back and retried. without_excerpts
    are the same request's messages without looked-up excerpts; with them, a short reply that
    only says the excerpts do not answer is held back and retried once with those messages. on_retry
    is called with the reason when a retry starts.
    """
    attempt = _stream_attempt(args, messages, args.max_tokens, cancelled)
    if previous is not None and len(normalize(previous)) <= REPEAT_CHECK_LIMIT:
        attempt = _unless_repeat(attempt, previous)
    if translation is not None and translation.source is not None:
        attempt = _unless_claims_target(attempt, translation.target)
    if without_excerpts is not None:
        attempt = _unless_lacking(attempt)
    outcome = yield from attempt
    if outcome is None:
        return
    if outcome == EXCERPTS_LACKING:
        if on_retry is not None:
            on_retry(outcome)
        if (yield from _stream_attempt(args, without_excerpts, args.max_tokens, cancelled)) == CAP_NO_TEXT:
            raise ReplyTruncated(NO_TEXT_LIMIT)
        return
    system, *conversation = messages
    if outcome == REPEAT:
        rule = NO_REPEAT_RULE
    elif outcome == ALREADY_TRANSLATED:
        rule = translation_rule(translation)
    else:
        rule = VISIBLE_ANSWER_RULE
    retry_system = {**system, "content": system["content"] + rule}
    retry_messages = [retry_system, *conversation]
    num_predict = args.max_tokens
    if outcome == CAP_NO_TEXT:
        # Only a default limit may grow; the same limit would likely just run out again.
        if getattr(args, "auto_max_tokens", False):
            num_predict = retry_budget(retry_messages)
        if num_predict <= args.max_tokens:
            raise ReplyTruncated(NO_TEXT_LIMIT)
    if on_retry is not None:
        on_retry(outcome)
    if (yield from _stream_attempt(args, retry_messages, num_predict, cancelled)) == CAP_NO_TEXT:
        raise ReplyTruncated(NO_TEXT_LIMIT)


def _check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise ReplyCancelled


def _wait_for_output(connection, cancelled):
    """Wait until Ollama starts answering, asking cancelled after each quiet poll.

    Ollama sends nothing, not even headers, while it loads a model or reads a long prompt.
    Over HTTPS a TLS record without reply data can end the wait early.
    """
    deadline = time.monotonic() + CHAT_TIMEOUT
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        if select.select([connection.sock], [], [], min(CANCEL_POLL, remaining))[0]:
            return
        _check_cancelled(cancelled)


def _stream_attempt(args, messages, num_predict, cancelled=None):
    """Stream visible answer content and report how an attempt without any ended.

    Return REASONING_ONLY or CAP_NO_TEXT for those outcomes and None otherwise.
    Raise ReplyTruncated when the limit is reached after visible text.
    """
    body = json.dumps({
        "model": args.model,
        "messages": messages,
        "stream": True,
        # In thinking mode, Ollama separates reasoning from reply content.
        "think": args.think,
        "options": {
            "num_ctx": CONTEXT_LENGTH,
            "num_predict": num_predict,
            "temperature": args.temperature,
        },
    }).encode("utf-8")
    endpoint = ollama_endpoint()
    where = ollama_location(endpoint)
    connection = ollama_connection(CHAT_TIMEOUT, endpoint)
    try:
        _check_cancelled(cancelled)
        connection.request("POST", "/api/chat", body=body, headers={"Content-Type": "application/json"})
        if cancelled is not None:
            _wait_for_output(connection, cancelled)
        with connection.getresponse() as response:
            if response.status == 404:
                raise ChatError(f"Model {args.model} is unavailable. Run 'ollama pull {args.model}' in PowerShell.")
            if response.status != 200:
                raise ChatError(f"Ollama{where} returned HTTP {response.status}. Check the Ollama server logs.")
            has_answer = has_reasoning = False
            tagged = ThinkFilter(hold=bool(args.think) and mentions_think_tags(messages))
            leading = []  # whitespace held until visible text follows it
            for line in response:
                _check_cancelled(cancelled)
                if not line.strip():
                    continue
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ChatError("Ollama sent an invalid chat event. Check the Ollama server logs.")
                if event.get("error"):
                    raise ChatError(f"Ollama stopped generation: {event['error']}")
                message = event.get("message", {})
                if not isinstance(message, dict) or not isinstance(message.get("content", ""), str):
                    raise ChatError("Ollama sent invalid reply text. Check the Ollama server logs.")
                content = tagged.feed(message.get("content", ""))
                if event.get("done") is True:
                    content += tagged.finish(cut_off=event.get("done_reason") == "length")
                has_reasoning = has_reasoning or tagged.reasoned or bool(message.get("thinking"))
                if has_answer:
                    if content:
                        yield content
                elif content.strip():
                    has_answer = True
                    yield "".join(leading) + content
                else:
                    leading.append(content)
                if event.get("done") is True:
                    reason = event.get("done_reason")
                    if reason == "length":
                        if has_answer:
                            raise ReplyTruncated("Reply reached the token limit.")
                        return CAP_NO_TEXT
                    if reason == "stop" and has_reasoning and not has_answer:
                        return REASONING_ONLY
                    return None
            raise ChatError("Ollama disconnected before finishing the reply. Try again.")
    except ssl.SSLCertVerificationError as error:  # also a ValueError, so it must come first
        raise certificate_error(error, where) from error
    except (ValueError, HTTPException) as error:
        raise ChatError("Ollama sent an invalid or incomplete response. Try again.") from error
    except TimeoutError as error:
        raise ChatError(f"Ollama{where} timed out. Check that the model can load and try again.") from error
    except ConnectionRefusedError as error:
        if where:
            raise ChatError(f"Ollama{where} is unavailable. Check that it is running there and try again.") from error
        raise ChatError("Ollama is unavailable. Open the Ollama app or run 'ollama serve' in another terminal.") from error
    except OSError as error:
        if where:
            raise ChatError(f"The connection to Ollama{where} failed. Check that it is running and reachable, then try again.") from error
        raise ChatError("The connection to Ollama failed. Check that it is running and try again.") from error
    finally:
        connection.close()


def language_command(words, current):
    """Handle the words after /language and return the reply language to use from now on."""
    approved = ", ".join(APPROVED_LANGUAGES)
    if not words:
        print(f"Reply language: {LANGUAGES[current]} ({current}). Available: {approved}.")
    elif len(words) == 1 and words[0] in APPROVED_LANGUAGES:
        current = words[0]
        print(f"Reply language: {LANGUAGES[current]}.")
    else:
        print(f"Unknown reply language. Use /language with one of: {approved}.")
    return current


def print_language_tip(prompt, language):
    suggestion = suggested_language(prompt, language)
    if suggestion:
        print(f"Tip: type /language {suggestion} to get replies in {LANGUAGES[suggestion]}.")


def read_paste(read_line=input):
    """Collect a pasted block at the terminal and report why, when it is not to be sent."""
    print(PASTE_HINT)
    paste = collect_paste(lambda: read_line("... "))
    if paste.ended != "end":
        print()  # leave the unfinished input line
    if paste.status == "empty":
        print("Nothing to send.")
    elif paste.status == "too_long":
        print(PASTE_TOO_LONG)
    elif paste.status == "cancelled":
        print("Paste cancelled.")
    return paste


def chat(args):
    one_shot = args.prompt is not None
    history = []
    pending = None
    language = getattr(args, "language", "en")
    pack = getattr(args, "pack", None)
    recorder = None if one_shot else chat_store.recorder_for(args)  # None: saving is off
    replay = iter(getattr(args, "replay_lines", None) or ())

    def read_line(label):  # saved chat lines first, then the keyboard
        line = next(replay, None)
        if line is None:
            return input(label)
        print(f"{label}{line}")
        return line

    if not one_shot:
        print(f"CsoulGPT | {args.model} via Ollama | thinking {'on' if args.think else 'off'}")
        print(f"Type {PASTE_COMMAND} to send several lines as one message (end with {PASTE_END}), "
              "/continue after a cut-off reply,\n"
              "/language to see or change the reply language, /reset to clear the conversation, or /exit to quit.")
        print(f"Type {LOOKUP_COMMAND} <question> to look something up in the offline knowledge pack.")
        if getattr(args, "rerank_status", None):
            print(args.rerank_status)

    while True:
        try:
            prompt = (args.prompt if one_shot else read_line("You> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        partial = None
        turn_language = language
        passages = None  # a list on a lookup turn: the excerpts that go with the question
        looking = one_shot and getattr(args, "lookup", False)  # the pack is still to be searched
        if not one_shot:
            if prompt == PASTE_COMMAND:
                paste = read_paste(read_line)
                if paste.ended == "eof":
                    return 0
                if paste.status != "sent":
                    continue
                prompt = paste.text  # text, even where it looks like a command
            elif prompt == "/exit":
                return 0
            elif prompt == "/reset":
                history.clear()
                pending = None
                if recorder:
                    recorder.start_over()
                print("Conversation reset.")
                continue
            elif prompt.split()[:1] == ["/language"]:
                language = language_command(prompt.split()[1:], language)
                continue
            elif prompt.split()[:1] == [LOOKUP_COMMAND]:
                words = prompt.split(maxsplit=1)
                if len(words) == 1:
                    print(LOOKUP_USAGE)
                    continue
                prompt, looking = words[1], True
            elif prompt == "/continue":
                if pending is None:
                    print("There is no cut-off reply to continue.")
                    continue
                prompt, partial, turn_language, passages = pending
            if not prompt:
                continue
            if partial is None and not looking:
                last = pending[1] if pending else history[-1]["content"] if history else None
                counted = shortcut_reply(prompt, last, language)
                if counted is not None:
                    print(f"Bot> {counted}")
                    if pending:  # keep the counted cut-off text in the conversation
                        history = [*history, {"role": "user", "content": pending[0]}, {"role": "assistant", "content": pending[1]}]
                        if recorder:
                            recorder.record(*pending[:2], language=pending[2], lookup=pending[3] is not None, truncated=True)
                    history = [*history, {"role": "user", "content": prompt}, {"role": "assistant", "content": counted}]
                    if recorder:
                        recorder.record(prompt, counted, language=language)
                    pending = None
                    continue

        chunks = []
        note = None  # names the articles behind a lookup reply
        without_excerpts = None  # the request without its excerpts, for a reply that finds they do not answer
        # A lookup may rightly repeat an earlier answer to the same question, so it is not checked for repeats.
        previous = history[-1]["content"] if history and partial is None and not looking else None
        try:
            if not prompt:
                raise ChatError("Enter a nonempty prompt.")
            if looking:
                passages = knowledge.lookup(pack, prompt, embed=getattr(args, "embed", None))
            if passages is None:
                messages = chat_messages(
                    history, prompt, args.max_tokens, partial, model=args.model, language=turn_language,
                )
            else:
                messages, used = lookup_messages(
                    history, prompt, args.max_tokens, passages, partial, model=args.model, language=turn_language,
                )
                # A continuation may drop excerpts to make room, but the reply as a whole still used them all.
                note = knowledge.sources_note(used if looking else passages)
                if looking:
                    passages = used  # what /continue sends again
                    if used:
                        without_excerpts = chat_messages(
                            history, prompt, args.max_tokens, model=args.model, language=turn_language,
                        )
            translation = translation_task(history, prompt) if partial is None and passages is None else None

            def on_retry(outcome):
                nonlocal note, passages
                if outcome == EXCERPTS_LACKING:  # the retry answers without excerpts, so /continue sends none
                    note, passages = knowledge.sources_note([]), []

            replies = stream_reply(
                args, messages, previous=previous, on_retry=on_retry, translation=translation,
                without_excerpts=without_excerpts,
            )
            for chunk in replies:
                if not chunks and not one_shot:
                    print("Bot> ", end="")
                print(chunk, end="", flush=True)
                chunks.append(chunk)
            answer = "".join(chunks).strip()
            if not answer:
                raise ChatError(EMPTY_REPLY)
        except ReplyTruncated:
            if chunks:
                print()
            segment = "".join(chunks).strip()
            if segment and note:
                print(note)
            if not segment:
                print(NO_TEXT_LIMIT, file=sys.stderr)
                if one_shot:
                    return 1
                continue
            if one_shot:
                print("Reply reached the token limit. Rerun with a larger --max-tokens value.", file=sys.stderr)
                return 1
            pending = prompt, f"{partial}\n{segment}" if partial is not None else segment, turn_language, passages
            print("Reply reached the token limit. Type /continue to keep going.")
            if partial is None:
                print_language_tip(prompt, turn_language)
            continue
        except (ChatError, knowledge.PackError, KeyboardInterrupt) as error:
            if chunks:
                print()
                if note:
                    print(note)
            interrupted = isinstance(error, KeyboardInterrupt)
            print("Reply cancelled." if interrupted else error, file=sys.stderr)
            if one_shot:
                return 130 if interrupted else 1
            continue

        print()
        if note:
            print(note)
        if one_shot:
            return 0
        turns = conversation(messages)
        if partial is not None:
            turns = turns[:-2]  # the cut-off part and the continue request
        if passages is not None:
            # Keep the user's own words, and every earlier exchange: the excerpts that crowded
            # some out of this request are not sent again.
            turns = [*history, {"role": "user", "content": prompt}]
        if partial is not None:
            answer = f"{partial}\n{answer}"
        else:
            print_language_tip(prompt, turn_language)
        history = [*turns, {"role": "assistant", "content": answer}]
        if recorder:
            recorder.record(prompt, answer, language=turn_language, lookup=passages is not None)
        pending = None
