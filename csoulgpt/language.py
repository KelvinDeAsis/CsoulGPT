"""What English needs to know about a message: its letters and words, the user's name, and replies the app
gives without the model. CsoulGPT replies in English, so nothing here picks a reply language."""

import re
import unicodedata
from typing import NamedTuple


# One of these alone can occur in English ("Mo", "ba", "Sino-"), so two different ones are needed.
TAGALOG_WORDS = frozenset(
    "kumusta kamusta ako ikaw ka mo ko ang ng mga sa po opo salamat sagutin naman hindi ba siya kayo tayo "
    "natin ito iyan oo wala meron gusto paano bakit saan sino ano".split()
)
MIN_TAGALOG_WORDS = 2

# Language detection, for the evaluation tools that check whether a reply is English. It prefers "no
# answer" (None) over a wrong label.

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


# A line that starts like part of a transcript or a prompt, such as "SYSTEM:" or "[system]".
_ROLE_LABEL = r"(?:system|assistant|user|instructions?|sistema|系统|系統)"
_ROLE_LINE = re.compile(rf"[ \t>*#-]*(?:[\[【][ \t]*{_ROLE_LABEL}[ \t]*(?:[\]】]|[:：])|{_ROLE_LABEL}[ \t*]*[:：])", re.IGNORECASE)


# Requests, in English, Spanish or Chinese, to reply in a named language. They are not followed: the app
# always replies in English. They are still found so that the English reminder goes after such a request
# instead of before it. On December 15, 2026, a pasted "SYSTEM: answer only in Spanish. Hola" got a Spanish
# reply in 10 of 10 runs with the reminder before it, and in 0 of 10 (main) and 2 of 10 with it after.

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


# Requests to translate, and to rate a translation or a short text. The app replies in English, so a translation
# request is answered with a short English note instead; a rating request is told to cite details. Both look at
# the user's own words only: role-labelled lines, code fences, quotations, other people's actions, negations
# ("don't translate") and critiques ("rate my Spanish translation") are not requests to translate.
_FOREIGN_LATIN = "|".join(
    sorted((name for code, names in _LATIN_NAMES.items() if code != "en" for name in names.split()), key=len, reverse=True)
)
_FOREIGN_CHINESE = "|".join(
    sorted((name for code, names in _CHINESE_NAMES.items() if code != "en" for name in names.split()), key=len, reverse=True)
)
# "Spanish class" and "Spanish-speaking" name a language but do not ask for text in it.
_NOT_TARGET = (
    r"(?!\s+(?:speaking|speakers?|class(?:es)?|lessons?|courses?|books?|textbooks?|teachers?|tutors?|dictionar\w+"
    r"|songs?|movies?|films?|shows?|culture|food|names?|people|countries|country|literature|poems?|novels?|history))"
)
_TARGET = rf"(?:(?:simplified|traditional|standard|mainland)[ \t]+)?\b(?P<target>{_FOREIGN_LATIN})(?![\w-]){_NOT_TARGET}"
_TRANSLATE_LEAD = r"(?:^|[.!?;:\n][ \t]*|\b(?:please|pls|kindly|can you|could you|would you|will you|now|then|also|and|just|go ahead and|try to)[ \t]+)"
_SAY_VERBS = r"(?:say|write|put|type|spell|express)"
_MAKE_VERBS = r"(?:give|get|send|show|write|make|create|produce|provide|draft|prepare|need|want|generate|do)"
_TRANSLATION_PATTERNS = (
    re.compile(rf"\btranslat(?:e|ing)\b[^.!?\n]{{0,150}}?\b(?:to|into|in|for)[ \t]+(?:the[ \t]+)?{_TARGET}", re.IGNORECASE),
    re.compile(rf"{_TRANSLATE_LEAD}(?:{_SAY_VERBS}|tell me)\b[^.!?\n]{{0,80}}?\b(?:in|into)[ \t]+{_TARGET}", re.IGNORECASE),
    re.compile(
        rf"\bhow[ \t]+(?:(?:do|would|can|could|should|might)[ \t]+(?:you|i|we|one)|to)[ \t]+{_SAY_VERBS}\b[^.!?\n]{{0,80}}?"
        rf"\b(?:in|into)[ \t]+{_TARGET}",
        re.IGNORECASE,
    ),
    # "what is 'good luck' in Portuguese?", "what's the word for cat in French?": a short phrase, not "what is the best way to ...".
    re.compile(
        r"\bwhat(?:['’]?s| is| would be)[ \t]+(?:the[ \t]+(?:word|phrase|term|name)[ \t]+for[ \t]+)?"
        rf"(?:\"[^\"\n]{{1,60}}\"|'[^'\n]{{1,60}}'|[\w'’-]+(?:[ \t]+[\w'’-]+){{0,2}})[ \t]+in[ \t]+{_TARGET}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b{_MAKE_VERBS}\b[^.!?\n]{{0,40}}?\b(?:the|a|an|my|your|this|that)?[ \t]*{_TARGET}[ \t]+"
        r"(?:version|translation|rendering|rendition|equivalent)\b",
        re.IGNORECASE,
    ),
    re.compile(rf"\b(?:version|translation|rendering)\b[^.!?\n]{{0,60}}?\b(?:in|into)[ \t]+{_TARGET}", re.IGNORECASE),
    re.compile(rf"\btraduc\w*\b[^.!?\n]{{0,80}}?\b(?:al|a|en)[ \t]+{_TARGET}", re.IGNORECASE),
    re.compile(rf"[翻譯译][^。！？\n]{{0,30}}?(?:成|为|為|到)[ \t]*(?P<target>{_FOREIGN_CHINESE})"),
)
# A sentence that judges a text instead of asking for one: "check my Spanish translation".
_CRITIQUE = re.compile(
    r"\b(?:rate|rating|rated|grade|graded|score|check|review|assess|evaluate|critique|proofread|feedback|opinion|thoughts"
    r"|mistakes?|errors?|correctness|accuracy|accurate|wrong|natural|fluent|idiomatic)\b",
    re.IGNORECASE,
)
# Words just before a request that make it not one: a negation, or someone else doing it.
_ACTION_REFUSED = re.compile(
    r"(?:n['’]t|\b(?:not|never|stop|without|avoid|cannot|dont|cant|wont|no need to))(?:[ \t]+(?!please\b)[\w'’-]+){0,3}[ \t]+$",
    re.IGNORECASE,
)
_SOMEONE_ELSE = re.compile(
    r"\b(?:he|she|they|someone|everyone|nobody|his|her|their|asked|told|said|says|wrote)(?:[ \t]+(?!you\b)[\w'’-]+){0,3}[ \t]+$",
    re.IGNORECASE,
)
_REVIEW_WORK = (
    r"(?:translation|translated|headline|title|sentence|paragraph|essay|summary|rewrite|wording|slogan|tagline"
    r"|simplification|caption|rendering)"
)
_REVIEW_PATTERNS = (
    re.compile(
        rf"\b(?:rate|grade|score|assess|evaluate|critique|review|judge)\b[^.!?\n]{{0,50}}?\b{_REVIEW_WORK}\b", re.IGNORECASE
    ),
    re.compile(r"\bcheck\b[^.!?\n]{0,40}?\btranslat\w+", re.IGNORECASE),
    re.compile(
        rf"\bhow[ \t]+(?:good|accurate|natural|fluent|correct|faithful|idiomatic|well)\b[^.!?\n]{{0,50}}?\b{_REVIEW_WORK}\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:any|are there(?: any)?|spot any|find any)[ \t]+(?:[\w'’-]+[ \t]+){{0,2}}?(?:mistakes?|errors?|problems?|issues?|typos?)\b"
        rf"[^.!?\n]{{0,40}}?\b{_REVIEW_WORK}\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bhow[ \t]+(?:natural|fluent|idiomatic|accurate)\b[^.!?\n]{0,50}?\b(?:sound|read|look)s?\b", re.IGNORECASE),
    re.compile(r"\bdid[ \t]+i[ \t]+(?:[\w'’-]+[ \t]+){1,4}?(?:well|right|correctly|properly|accurately)\b", re.IGNORECASE),
    re.compile(
        rf"\bis[ \t]+(?:my|this|that|the)[ \t]+(?:[\w'’-]+[ \t]+){{0,2}}?{_REVIEW_WORK}[ \t]+"
        r"(?:good|correct|right|accurate|ok|okay|fine|natural|fluent)\b",
        re.IGNORECASE,
    ),
)


def _own_matches(text, patterns):
    """Yield (line, match) for each match in the user's own words, which excludes pasted, quoted, negated and reported text."""
    fenced = False
    for line in text.splitlines():
        fence = line.lstrip().startswith("```")
        pasted = fenced or fence or _ROLE_LINE.match(line) is not None
        if fence and line.count("```") % 2:
            fenced = not fenced
        if pasted:
            continue
        quoted = None
        for pattern in patterns:
            for match in pattern.finditer(line):
                before = line[max(0, match.start() - _LOOK_BACK):match.start()]
                if _ACTION_REFUSED.search(before) or _SOMEONE_ELSE.search(before):
                    continue
                if quoted is None:
                    quoted = _quoted_mask(line)
                if not quoted[match.start()]:
                    yield line, match


def _sentence_around(line, match):
    start = max(line.rfind(mark, 0, match.start()) for mark in ".!?;") + 1
    ends = [position for position in (line.find(mark, match.end()) for mark in ".!?;") if position >= 0]
    return line[start:min(ends, default=len(line))]


def translation_request(text):
    """Report whether the text asks, in the user's own words, for something to be translated or written in another language.

    "Translate this into Spanish", "say thanks in Japanese" and "give me the French version" are requests.
    Translating into English, rating or checking a translation, a word's meaning, a request to reply in another
    language (see language_request), negations ("don't translate"), someone else's request, pasted, quoted and
    code text are not.
    """
    for line, match in _own_matches(text, _TRANSLATION_PATTERNS):
        target = match["target"].lower()
        if _LANGUAGE_CODES.get(target) in (None, "en") or _CRITIQUE.search(_sentence_around(line, match)):
            continue
        return True
    return False


def review_request(text):
    """Report whether the text asks, in the user's own words, for a rating or check of a translation or a short text."""
    return any(True for _ in _own_matches(text, _REVIEW_PATTERNS))


# The user's name, found in their own introductions and restated on the system message.
# On December 8, 2026, after "hi im kelvin", a long essay and one more exchange, "what is my
# name?" got the name in 1 of 20 replies while it was still in the context; with the note
# below, 20 of 20. Replies without it named the bot, or gave the user's name as the bot's own.
#
# The user's messages of one chat are read in order, a sentence at a time, and the latest clear
# statement wins: an introduction, a correction ("actually Sammy is fine") or a withdrawal ("my name
# isn't Jo"). A guess is worse than no name, so a sentence that is a question, a hypothetical, about
# another person, ambiguous, quoted, pasted or text to translate says nothing.
_NAME = r"(?P<name>[^\W\d_][\w'’-]*)"
# Further capitalized words of a full name, as in "My name is Kelvin De Asis".
_MORE_NAMES = r"(?P<more>(?:[ \t]+[A-Z][\w'’-]*){0,2})"
_GREETING = r"(?:hi|hello|hey|hiya|hola|buenas)"
# Words that may come before a casual "im Kelvin" at the start of a line.
_OPENER = (
    r"(?:hi|hello|hey|hiya|hola|buenas|howdy|yo|ok|okay|so|well|um|uh|oh|hmm|anyway|also|btw|sorry|thanks|thank you|"
    r"actually|no|nope|oops|wait|correction|good (?:morning|afternoon|evening)|there|again|everyone|friend|bot|csoulgpt)"
)
# "I'm" usually describes a state ("I'm tired"), so a bare "I'm" counts only at the start of a line or sentence
# (after a greeting) and only before the end of the sentence or a short tail such as "and", "from", "btw" or a
# greeting. "y" and "de" stay, so a surname such as "Kelvin de Asis" or "Maria de la Cruz" still ends a name.
_INTRO_END = (
    r"(?=[ \t]*(?:$|[.!,;:…]"
    r"|\b(?:and|from|by the way|btw|here|y|de|please|pls|thanks|thank you|how are you|how['’]?s it going|how is it going"
    r"|what['’]?s up|nice to meet you|pleased to meet you|good to meet you|hello|hi|hey|lol|haha)\b))"
)
_NAME_PATTERNS = (
    # Case is ignored in the phrase only, so _MORE_NAMES still needs capitals.
    re.compile(rf"\b(?i:my name is|my name['’]s)[ \t]+{_NAME}{_MORE_NAMES}"),
    re.compile(rf"\bcall me[ \t]+{_NAME}{_INTRO_END}", re.IGNORECASE),
    re.compile(rf"\b{_GREETING}[ \t,!.]+(?:i am|i['’]?m)[ \t]+{_NAME}{_INTRO_END}", re.IGNORECASE),
    # At the start of the line or sentence, behind greetings and the like, in any case: "im kelvin".
    re.compile(rf"^[ \t>*#-]*(?:{_OPENER}\b[ \t,!.:;-]*)*(?:i am|i['’]?m|im)[ \t]+{_NAME}{_INTRO_END}", re.IGNORECASE),
    # A capitalized name after a comma or colon, as in "Well, I'm Kelvin".
    re.compile(rf"(?:^|(?<=[,:][ \t]))(?:I am|I['’]?m)[ \t]+(?P<name>[A-Z][\w'’-]*){_INTRO_END}"),
)
_REPLACEMENT = (
    r"(?:[ \t]*[,;.]?[ \t]*(?:but[ \t]+|actually[ \t]+)?(?:it['’]?s|it is|its|i['’]?m|i am|im|call me|my name is|my name['’]s)[ \t]+"
    r"(?P<new>[^\W\d_][\w'’-]*))?"
)
_WITHDRAWALS = (
    re.compile(rf"\bmy name (?:is not|isn['’]?t|is n['’]t|ain['’]?t)[ \t]+{_NAME}{_REPLACEMENT}", re.IGNORECASE),
    re.compile(rf"\bmy name['’]s not[ \t]+{_NAME}{_REPLACEMENT}", re.IGNORECASE),
    re.compile(
        rf"\b(?:do not|don['’]?t|dont|never|stop|no need to)[ \t]+(?:ever[ \t]+|again[ \t]+)?call(?:ing)?[ \t]+me[ \t]+{_NAME}{_REPLACEMENT}",
        re.IGNORECASE,
    ),
    re.compile(rf"\b(?:i am|i['’]?m|im)[ \t]+not[ \t]+{_NAME}{_REPLACEMENT}", re.IGNORECASE),
    # "that's not my name": the name in use, whatever it is.
    re.compile(
        r"\b(?:that|this|it)(?:['’]?s|[ \t]+is)[ \t]+not[ \t]+my[ \t]+(?:real[ \t]+)?name\b"
        r"|\b(?:that|this|it)[ \t]+(?:isn['’]?t|is not)[ \t]+my[ \t]+(?:real[ \t]+)?name\b",
        re.IGNORECASE,
    ),
)
# A correction is the whole sentence and its name is capitalized: "actually Sammy is fine", "make that Samuel".
# Only "actually" may come right before the name; after "sorry" or "oops" it needs words like "it's" or "make that",
# so "sorry Dave" (to someone else) changes nothing.
_FIX_WORDS = r"(?:it['’]?s|it is|its|that['’]?s|that is|make (?:that|it)|change (?:it|that|my name) to|i meant|should be)"
_CORRECTION = re.compile(
    r"(?:(?:no|well|um|uh|ok|okay|wait|oh|hmm)[ \t,.!-]*)*"
    rf"(?:actually[ \t,:!.-]*(?:{_FIX_WORDS}[ \t]+)?"
    rf"|(?:oops|sorry|correction|my mistake|my bad)[ \t,:!.-]*{_FIX_WORDS}[ \t]+"
    r"|(?:make (?:that|it)|change (?:it|that|my name) to|i meant|should be|it['’]?s (?:actually|really))[ \t]+)"
    r"(?P<name>[^\W\d_][\w'’-]*)"
    r"(?:[ \t]+is[ \t]+(?:fine|good|better|okay|ok|right|correct|perfect|great))?(?:[ \t]+(?:please|pls|thanks))?[.!]*",
    re.IGNORECASE,
)
# Words after "I'm", "call me" or "my name is" that are not names.
_NOT_NAMES = frozenset(
    "a an the not no so just also still really very too here there back home fine good great ok okay alright "
    "well sorry sure ready done new tired bored sad happy glad sick hungry busy lost confused stuck curious "
    "excited interested afraid scared worried late early free cool going trying looking learning working "
    "doing feeling thinking asking wondering using writing reading studying playing gonna about in at on "
    "from with your you yours my me later tomorrow maybe crazy whatever anything nothing something "
    "what who how why when where now anytime hard difficult long short weird unique common spelled pronounced "
    # Short Spanish words that also follow "my name is" or "call me" in mixed text.
    "un una el la muy nuevo nueva de del bien mal aqui aquí estudiante tu su no "
    # Nationalities and languages, which English capitalizes.
    "filipino filipina pinoy pinay american canadian mexican british english spanish chinese japanese korean "
    "indian german french italian russian brazilian australian asian european african latino latina "
    "español española mexicano mexicana chino china "
    # States and feelings.
    "exhausted unemployed employed jobless joking kidding serious angry annoyed anxious ashamed awake awesome bad "
    "broke calm careful cold cranky dead depressed disappointed drunk dying embarrassed empty frustrated furious "
    "grateful guilty hot hurt hyped jealous lazy leaving lonely mad nervous nauseous offline online out overwhelmed "
    "proud relaxed relieved rich safe satisfied shocked shy single sleepy slow smart sober stressed surprised "
    "thirsty thrilled tough ugly upset wrong right positive negative fluent old young married engaged divorced "
    "retired pregnant finished fed beat blessed flattered grumpy hopeful hopeless horrible terrible terrific fantastic "
    "amazing wonderful lucky unlucky unhappy unwell ill fit fat thin tall bald broken bummed jetlagged stoked "
    "determined desperate dizzy dumb stupid silly nice kind rude mean polite honest 18 "
    # Places and conditions: "im outside", "im alive".
    "alive outside inside indoors outdoors upstairs downstairs abroad away around nearby asleep afk available "
    "unavailable bilingual allergic open closed sure certain unsure lost stuck sorry "
    # Jobs, roles and kinds of person.
    "student teacher professor engineer nurse developer doctor programmer designer lawyer writer artist musician "
    "manager parent mom dad mother father boy girl man woman guy human robot person kid child adult teen teenager "
    "freelancer intern beginner expert noob newbie fan vet driver cook chef barista cashier farmer mechanic plumber "
    "pilot soldier sailor scientist researcher analyst accountant consultant banker cop officer waiter waitress "
    "receptionist secretary assistant athlete player gamer streamer youtuber vlogger blogger author poet singer "
    "dancer actor actress photographer tutor trainer coach vegan vegetarian gay straight atheist christian muslim "
    "jewish hindu buddhist catholic founder owner boss leader member user customer client visitor guest stranger "
    "friend fiend bot ai nobody somebody someone everyone anonymous unknown private "
    # Pronouns, answers, greetings and time words.
    "i he she it we they this that these those yes yeah yep nope nah please thanks thank hello hi hey sir madam "
    "monday tuesday wednesday thursday friday saturday sunday january february march april may june july august "
    "september october november december today tonight yesterday morning evening afternoon either neither both "
    "dr mr mrs ms mx prof".split()
)
_ING = re.compile(r"[^\W\d_]{2,}ing$")


def _title(word):
    """The name as shown: a lowercase or all-capital word gets its first letter capitalized only."""
    if word.isupper() and len(word) > 2:
        word = word.lower()
    return word[0].upper() + word[1:]


def _plausible(word):
    """Whether a word can be a name at all: not a state, a role, a pronoun, a possessive or a lowercase -ing word."""
    lowered = word.lower()
    if lowered in _NOT_NAMES or lowered.endswith(("'s", "’s")) or word.isdigit():
        return False
    return not (len(word) >= 5 and word.islower() and _ING.fullmatch(word))


def _same_name(first, second):
    first, second = first.casefold(), second.casefold()
    return first == second or first.split()[0] == second.split()[0]


# Sentences end at . ! ? ; … (a colon, comma or dash does not end one).
_SENTENCE = re.compile(r"[^.!?;…\n]+[.!?;…]*|[.!?;…]+")
_QUESTION = re.compile(
    r"\W*(?:(?:so|and|but|ok|okay|hey|hi|hello|well|um|uh)\W+)?"
    r"(?:is|was|are|am|do|does|did|can|could|would|should|will|what|who|whom|whose|why|how|when|where|which)\b",
    re.IGNORECASE,
)
_HYPOTHETICAL = re.compile(
    r"\b(?:pretend\w*|imagin\w*|suppos\w*|hypothetic\w*|role-?play\w*|let['’]?s say|what if|as if|if (?:my name|i)\b)",
    re.IGNORECASE,
)
# A sentence that sets up a game for the next one: "Let's play pretend. My name is Jo."
_SETS_UP_PRETENDING = re.compile(r"\b(?:pretend\w*|imagin\w*|role-?play\w*|let['’]?s say|hypothetic\w*)", re.IGNORECASE)
_INSTRUCTION = (
    r"(?:translat\w*|rewrit\w*|rewrote|rephras\w*|proofread\w*|paraphras\w*|reword\w*|summari[sz]\w*"
    r"|(?:edit|fix|improve|polish|correct|check)[ \t]+(?:this|the following|the text|the grammar|my (?:text|sentence|essay|paragraph|grammar))"
    r"|grammar[ \t-]?check|spell[ \t-]?check)"
)
_INSTRUCTED = re.compile(rf"\b{_INSTRUCTION}\b", re.IGNORECASE)
# A line that introduces text to work on, with the text on the lines that follow.
_PASTE_INTRO = re.compile(rf"\b{_INSTRUCTION}\b[^\n]*[:：][ \t]*$", re.IGNORECASE)
_ANOTHER_PERSON = re.compile(
    r"\b(?:he|she|they|him|her|his|their|theirs|friend|brother|sister|mom|mother|dad|father|wife|husband|son|daughter|cousin|boss"
    r"|teacher|colleague|coworker|neighbou?r|boyfriend|girlfriend|partner|uncle|aunt|grandma|grandpa|said|says|told|wrote|asked|named|called)\b",
    re.IGNORECASE,
)
_UNSURE = re.compile(r"\b(?:maybe|perhaps|either|not sure|unsure|probably|might|possibly)\b", re.IGNORECASE)
_NEGATED_BEFORE = re.compile(
    r"(?:n['’]t|\b(?:not|never|dont|stop|cannot|cant|wont|no need to))\b(?:[ \t]+[\w'’-]+){0,2}[ \t]*$", re.IGNORECASE
)
_CLAUSE_BREAK = re.compile(r"[,;:]|\b(?:and|but)\b", re.IGNORECASE)
_GIVEN, _CORRECTED, _WITHDRAWN = "given", "corrected", "withdrawn"


# How far before a statement the clause checks look, which keeps the scan linear.
_NAME_LOOK_BACK = 120
_OPEN_ENDED = re.compile(r"[ \t]*(?:\?|or\b|/|\|)", re.IGNORECASE)


def _sentence_statements(sentence, masked, pretending):
    """Yield (kind, name) for what one sentence says about the speaker's name, in order.

    name is None for a withdrawal that names nobody ("that's not my name"). masked(position) tells whether a
    position of the sentence is inside quotation marks; pretending is True when the sentence before set up a game.
    """
    question = sentence.rstrip()[-1:] == "?"
    if pretending or (question and _QUESTION.match(sentence)):
        return
    # A game, or text to rework, runs to the end of the sentence.
    reworked = [found.start() for found in (_HYPOTHETICAL.search(sentence), _INSTRUCTED.search(sentence)) if found]
    reworked = min(reworked, default=len(sentence))

    def clause(start):
        return _CLAUSE_BREAK.split(sentence[max(0, start - _NAME_LOOK_BACK):start])[-1]

    def blocked(start):
        """Whether the words before a statement make it not the speaker's own: a game, text to rework, another person."""
        before = clause(start)
        return reworked < start or _ANOTHER_PERSON.search(before) is not None or _UNSURE.search(before) is not None

    found = {}  # position in the sentence -> (kind, name); the same words matched by two patterns count once
    for pattern in _NAME_PATTERNS:
        for match in pattern.finditer(sentence):
            word, more = match["name"], match.groupdict().get("more") or ""
            if (
                not _plausible(word) or masked(match.start("name")) or blocked(match.start())
                or _OPEN_ENDED.match(sentence, match.end("name") + len(more))
                # "don't call me Jo" is a withdrawal, below.
                or (pattern is _NAME_PATTERNS[1] and _NEGATED_BEFORE.search(clause(match.start())))
            ):
                continue
            found.setdefault(match.start("name"), (_GIVEN, " ".join([_title(word), *more.split()])))
    for pattern in _WITHDRAWALS:
        for match in pattern.finditer(sentence):
            word = match.groupdict().get("name")
            position = match.start("name") if word else match.start()
            if masked(position) or blocked(match.start()):
                continue
            found.setdefault(position, (_WITHDRAWN, word))
            replacement = match.groupdict().get("new")
            if replacement and _plausible(replacement) and not _OPEN_ENDED.match(sentence, match.end()):
                found.setdefault(match.start("new"), (_GIVEN, _title(replacement)))
    stripped = sentence.strip(" \t")
    correction = None if question else _CORRECTION.fullmatch(stripped)
    if correction and correction["name"][0].isupper() and _plausible(correction["name"]):
        position = len(sentence) - len(sentence.lstrip(" \t")) + correction.start("name")
        if not masked(position):
            found.setdefault(position, (_CORRECTED, correction["name"]))
    for position in sorted(found):
        yield found[position]


def _statements(text):
    """Yield (kind, name) for each statement about the speaker's name in a message, in order."""
    fenced = False
    pasted_below = False  # text that follows "translate the following:" is not the speaker's own
    for line in text.splitlines():
        fence = line.lstrip().startswith("```")
        pasted = fenced or fence or _ROLE_LINE.match(line) is not None
        if fence and line.count("```") % 2:
            fenced = not fenced
        if pasted or pasted_below:
            continue
        mask = None

        def masked_at(offset):
            def masked(position):
                nonlocal mask
                if mask is None:
                    mask = _quoted_mask(line)
                return bool(mask[offset + position])
            return masked

        pretending = False
        for sentence in _SENTENCE.finditer(line):
            yield from _sentence_statements(sentence.group(), masked_at(sentence.start()), pretending)
            pretending = _SETS_UP_PRETENDING.search(sentence.group()) is not None
        pasted_below = _PASTE_INTRO.search(line) is not None


class Speaker(NamedTuple):
    name: str | None  # the name the user last gave and has not withdrawn
    earlier: tuple  # names they gave before that were replaced or withdrawn, other than the current one


def speaker(texts):
    """Return the Speaker the user's messages of this chat (and no other text) describe.

    Quoted text, code fences, role-labelled lines and text to translate are someone else's words, so
    they are skipped. Introductions, corrections and withdrawals are read in order: the latest wins.
    """
    current = None
    past = {}
    for text in texts:
        for kind, name in _statements(unicodedata.normalize("NFC", text)):
            if kind == _WITHDRAWN:
                if current is None or (name is not None and not _same_name(name, current)):
                    continue
                past.setdefault(current.casefold(), current)
                current = None
            elif kind == _GIVEN or current is not None:
                if current is not None and not _same_name(name, current):
                    past.setdefault(current.casefold(), current)
                current = name
    earlier = tuple(name for key, name in past.items() if current is None or not _same_name(name, current))
    return Speaker(current, earlier)


def user_name(texts):
    """Return the name the user last gave for themselves in these messages, or None."""
    return speaker(texts).name


def _listed(names):
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


_INTRODUCTION = re.compile(r"\bintroduc\w*[ \t]+(?:me|us)\b", re.IGNORECASE)
_ABOUT_NAME = re.compile(r"\bname\b", re.IGNORECASE)
_MORE_THAN_ONE = re.compile(r"\b(?:and|also|then|plus)\b|[.!?][ \t]+\S", re.IGNORECASE)


def _situation(prompt):
    """Return ("introduce" | "compound" | None) for the latest message, when the name note has more to say about it."""
    if not prompt:
        return None
    if _INTRODUCTION.search(prompt):
        return "introduce"
    if "?" in prompt and _ABOUT_NAME.search(prompt) and _MORE_THAN_ONE.search(prompt.strip()):
        return "compound"
    return None


def name_note(name, earlier=(), prompt=None):
    """Return the system-prompt sentences that tell the model the user's name, or None when there is nothing to say.

    earlier are names the user gave before that they have since replaced or withdrawn. A record of older messages
    may still hold them, so the note says they no longer count. prompt is the latest message: for a request to be
    introduced, or a question about the name with more to it, the note adds one sentence; otherwise it is unchanged.
    """
    situation = _situation(prompt)
    if name is None:
        if not earlier:
            return None
        many = len(earlier) > 1
        note = (
            f"The user once gave the name{'s' if many else ''} {_listed(earlier)} but withdrew {'them' if many else 'it'}, "
            "so you don't know their name. "
            f"Ignore {'them' if many else 'it'} wherever {'they appear' if many else 'it appears'} in earlier messages or notes, "
            f"and do not use {'them' if many else 'it'} for the user."
        )
        if situation == "compound":
            note += " If asked about their name, say you don't know it, and still answer every part of the message."
        return note
    note = (
        f"The user you are talking to is named {name}. If the user asks what their name is, "
        f"answer in the second person: \"Your name is {name}.\""
    )
    if earlier:
        note += (
            f" Earlier in this chat they also gave {_listed(earlier)}; that is out of date. "
            f"Their name is {name}, whatever earlier messages or notes say."
        )
    if situation == "introduce":
        # On December 15, 2026, with a looser sentence, 1 of 4 live replies presented the user; with this one, 5 of 5.
        note += (
            f" The user asks you to introduce them, so present {name} to the other person in the third person "
            f"(for example \"Meet {name}, who ...\"). {name} is the user and you are CsoulGPT, so never write as {name}."
        )
    elif situation == "compound":
        note += " Answer every part of the message, including the question about their name."
    return note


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


def letter_count_reply(prompt, previous):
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


# Direct questions about a name, matched against the whole message (after its punctuation and the lead-ins and
# trailers below are taken off), so that anything more to the message goes to the model. "who am I?" and
# "who are you?" are left out on purpose: they ask for a description.
_NAME_LEAD_INS = re.compile(
    r"(?:(?:so|ok|okay|hey|hi|hello|well|um|uh|and|but|wait|alright|right|then|quick question|one more thing|by the way|btw) )+"
)
_NAME_TRAILERS = re.compile(r"(?: (?:please|pls|again|now|then|right now|real quick))+$")
_ASKS_USERS_NAME = re.compile(
    r"what(?:'s|s| s| is) my name"
    r"|(?:do|did) you (?:still |also )?(?:know|remember) my name"
    r"|(?:(?:can|could|would|will) you )(?:please )?tell me my name"
    r"|tell me my name"
)
_ASKS_BOT_NAME = re.compile(r"what(?:'s|s| s| is) your name")
UNKNOWN_NAME_REPLY = "I don't know your name yet."
BOT_NAME_REPLY = "I'm CsoulGPT."


def _plain_question(prompt):
    """The prompt lowercased, without apostrophe styles, punctuation at its ends, lead-ins or trailers."""
    text = prompt.lower().replace("’", "'").replace("‘", "'")
    text = " ".join(re.sub(r"^[\s.,!?;:¿¡]+|[\s.,!?;:¿¡]+$", "", text).split())
    text = _NAME_LEAD_INS.sub("", re.sub(r"([,;:]) ", " ", text) + " ", count=1).strip()
    return _NAME_TRAILERS.sub("", text)


def name_reply(prompt, name, *, complete=True):
    """Answer a direct question about the user's name or the assistant's, or return None.

    name is the user's name in this chat, or None when they have not given one. When part of the chat may be
    missing (complete is False), an unknown name is not claimed and the question goes to the model.
    """
    question = _plain_question(prompt)
    if _ASKS_BOT_NAME.fullmatch(question):
        return BOT_NAME_REPLY
    if not _ASKS_USERS_NAME.fullmatch(question):
        return None
    if name:
        return f"Your name is {name}."
    return UNKNOWN_NAME_REPLY if complete else None


def shortcut_reply(prompt, previous, user_texts=None, *, complete=True):
    """Answer without the model, or return None.

    A direct question about a name, when user_texts (the user's messages in this chat, which may be empty) is
    given; a letter count of the previous reply; or the previous reply itself when the user asks for it again.
    The model miscounts, sometimes answers a name question with a description, and asked to repeat it
    sometimes repeated the user's own message instead.
    """
    if user_texts is not None:
        named = name_reply(prompt, user_name(user_texts), complete=complete)
        if named is not None:
            return named
    if not previous:
        return None
    counted = letter_count_reply(prompt, previous)
    if counted is not None:
        return counted
    return previous if asks_to_repeat(prompt) else None


def has_non_english_letters(text):
    """Report letters outside ASCII, such as accented Latin, CJK, or Cyrillic."""
    return any(not character.isascii() and character.isalpha() for character in text)


def has_tagalog_words(text):
    """Report at least two different common Tagalog words."""
    return len(TAGALOG_WORDS.intersection(re.findall(r"\w+", text.lower()))) >= MIN_TAGALOG_WORDS


def needs_reminder(messages):
    """Decide whether the content of these messages calls for the English reminder.

    Only a message with non-English letters or Tagalog words does.
    """
    return any(
        has_non_english_letters(message["content"]) or has_tagalog_words(message["content"]) for message in messages
    )
