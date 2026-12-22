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


def _lines(text):
    """Yield (line, pasted) for each line of the text: pasted is True for a role-labelled line or a line in or on a code fence.

    A fence is a line that starts with ``` or ~~~; one kind of fence is not closed by the other.
    """
    fenced = None
    for line in text.splitlines():
        stripped = line.lstrip()
        marker = "```" if stripped.startswith("```") else "~~~" if stripped.startswith("~~~") else None
        pasted = fenced is not None or marker is not None or _ROLE_LINE.match(line) is not None
        if marker and (fenced is None or fenced == marker) and line.count(marker) % 2:
            fenced = None if fenced else marker
        yield line, pasted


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
    for line, pasted in _lines(text):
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
# More languages people ask to translate into. They are not in _LATIN_NAMES, which also decides what counts as a
# request to reply in a language, so those requests and their reminder stay as they were.
_MORE_LATIN = (
    "dutch swedish norwegian danish polish turkish greek hebrew vietnamese thai indonesian malay swahili ukrainian czech "
    "romanian hungarian finnish latin bengali urdu persian farsi catalan croatian serbian bulgarian slovak slovenian "
    "lithuanian latvian estonian icelandic irish welsh tamil telugu punjabi cantonese afrikaans zulu hawaiian esperanto "
    "yiddish nepali gujarati marathi basque galician albanian armenian georgian mongolian khmer burmese sinhala amharic "
    "somali yoruba hausa maori samoan"
).split()
_TRANSLATE_CODES = {**_LANGUAGE_CODES, **{name: name for name in _MORE_LATIN}}
_FOREIGN_LATIN = "|".join(
    sorted(
        [*(name for code, names in _LATIN_NAMES.items() if code != "en" for name in names.split()), *_MORE_LATIN],
        key=len, reverse=True,
    )
)
_FOREIGN_CHINESE = "|".join(
    sorted((name for code, names in _CHINESE_NAMES.items() if code != "en" for name in names.split()), key=len, reverse=True)
)
# "Spanish class" and "Spanish-speaking" name a language but do not ask for text in it. Neither does a language word
# that starts a proper name ("Spanish Fork", "Greek Town"); words that can follow a request, such as "Please", do not
# make one.
_NOT_TARGET = (
    r"(?!\s+(?:speaking|speakers?|class(?:es)?|lessons?|courses?|books?|textbooks?|teachers?|tutors?|dictionar\w+"
    r"|songs?|movies?|films?|shows?|culture|food|names?|people|countries|country|literature|poems?|novels?|history"
    r"|america\w*|bros|brothers|fork|harlem|town|hill|springs|river|bay|creek|lake|island|village|park|quarter))"
    r"(?![ \t]+(?-i:(?!(?i:please|pls|thanks?|thx|and|or|then|now|for|but|so|if|i|it|the|a|an|as|also|today|tomorrow|tonight"
    r"|ok|okay|asap)\b)[A-Z]))"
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
    # "what is 'good luck' in Portuguese?", "what's the word for cat in French?": a quoted phrase, or one named as a word.
    re.compile(
        r"\bwhat(?:['’]?s| is| would be)[ \t]+(?:the[ \t]+(?:word|phrase|term|name)[ \t]+for[ \t]+"
        r"(?:\"[^\"\n]{1,60}\"|'[^'\n]{1,60}'|[\w'’-]+(?:[ \t]+[\w'’-]+){0,2})"
        rf"|\"[^\"\n]{{1,60}}\"|'[^'\n]{{1,60}}')[ \t]+in[ \t]+{_TARGET}",
        re.IGNORECASE,
    ),
    # "what's hello in Spanish?": a short bare phrase, and only when the language ends the question, so "what is taught
    # in French at your school?" and "what is the best way to ..." are left alone.
    re.compile(
        r"\bwhat(?:['’]?s| is| would be)[ \t]+(?!the[ \t]+(?:word|phrase|term|name)[ \t]+for\b)"
        r"(?!(?:taught|spoken|written|said|used|sold|made|done|offered|required|allowed|available|served|known|seen"
        r"|published|printed|released|stored|shown|sung|played|open|closed)\b)"
        r"[\w'’-]+(?:[ \t]+[\w'’-]+){0,2}[ \t]+in[ \t]+"
        rf"{_TARGET}(?=[ \t]*(?:[?.!,;:]|$|(?i:please|pls|thanks?|thx)\b))",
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
# Words that make "rate" a noun or the start of some other phrase: "the rate of a title loan", "rate limits".
_NOT_A_VERB = r"(?![ \t]+(?:of|is|are|was|were|per|on|at|in|for|has|have|will|would|can|may|limits?|limiting|limited)\b)"
# A work noun that starts a longer noun: "title loan", "title deed".
_NOT_COMPOUND = r"(?![ \t]+(?:loans?|deeds?|insurance|compan(?:y|ies)|fees?|searches|holders?|bar|bouts?|fights?|tracks?|screens?|cards?|pages?))"
_REVIEW_PATTERNS = (
    # The first two name an action, so the verb must be one asked for: "Rate my essay", "could you review this essay".
    re.compile(
        rf"\b(?P<verb>rate|grade|score|assess|evaluate|critique|review|judge)\b{_NOT_A_VERB}"
        rf"[^.!?\n]{{0,50}}?\b{_REVIEW_WORK}\b{_NOT_COMPOUND}",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?P<verb>check)\b[^.!?\n]{0,40}?\btranslat\w+", re.IGNORECASE),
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
    # "Did I simplify this well?" asks about a text; "Did I install it correctly?" does not.
    re.compile(
        r"\bdid[ \t]+i[ \t]+(?:simplif\w+|translat\w+|paraphras\w+|rephras\w+|rewr\w+|summari[sz]\w+|shorten\w*|phras\w+|word\w*"
        r"|writ\w+|wrote|spell\w*|punctuat\w*|conjugat\w*|edit\w*)[ \t]+(?:[\w'’-]+[ \t]+){0,3}?"
        r"(?:well|right|correctly|properly|accurately)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bis[ \t]+(?:my|this|that|the)[ \t]+(?:[\w'’-]+[ \t]+){{0,2}}?{_REVIEW_WORK}[ \t]+"
        r"(?:good|correct|right|accurate|ok|okay|fine|natural|fluent)\b",
        re.IGNORECASE,
    ),
)


def _quotes_apart(line, hide):
    """Return the line and its quoted-text mask, with the quoted text taken out of the way of the patterns.

    Quoted text is the source of a translation or the text under review, not the instruction, so a "?" or "." in
    it must not end the instruction. With hide, the quoted letters become "x"; otherwise only the sentence marks in
    them become commas. Positions do not move.
    """
    quoted = _quoted_mask(line) if _QUOTE_MARK.search(line) else None
    if quoted is None or not any(quoted):
        return line, quoted
    marks = {position for position in (match.start() for match in _QUOTE_MARK.finditer(line))}
    chars = list(line)
    for position, inside in enumerate(quoted):
        if inside and position not in marks:
            if hide:
                chars[position] = "x" if not chars[position].isspace() else chars[position]
            elif chars[position] in ".!?;":
                chars[position] = ","
    return "".join(chars), quoted


def _own_matches(text, patterns, *, hide_quoted=False):
    """Yield (line, match) for each match in the user's own words, which excludes pasted, quoted, negated and reported text.

    The line is the one the match was found in, with its quoted text out of the way (see _quotes_apart).
    """
    for original, pasted in _lines(text):
        if pasted:
            continue
        line, quoted = _quotes_apart(original, hide_quoted)
        for pattern in patterns:
            for match in pattern.finditer(line):
                before = line[max(0, match.start() - _LOOK_BACK):match.start()]
                if _ACTION_REFUSED.search(before) or _SOMEONE_ELSE.search(before):
                    continue
                if quoted is None or not quoted[match.start()]:
                    yield line, match


# How far around a match the sentence and clause checks look, which keeps them from rescanning a long line per match.
_AROUND = 300
# Where one task ends and another starts: "Translate it into Spanish and make it natural" asks for two things.
_TASK_BREAK = re.compile(r"[,:]|\b(?:and|then|but|also|plus|while|because|so)\b", re.IGNORECASE)


def _clause_around(line, match):
    """The part of the sentence around a match that is the same task as the match: it stops at ",", ":" or "and"."""
    low, high = max(0, match.start() - _AROUND), min(len(line), match.end() + _AROUND)
    start = max(line.rfind(mark, low, match.start()) for mark in ".!?;") + 1 or low
    ends = [position for position in (line.find(mark, match.end(), high) for mark in ".!?;") if position >= 0]
    end = min(ends, default=high)
    breaks = list(_TASK_BREAK.finditer(line, start, match.start()))
    if breaks:
        start = breaks[-1].end()
    after = _TASK_BREAK.search(line, match.end(), end)
    return line[start:after.start() if after else end]


def translation_request(text):
    """Report whether the text asks, in the user's own words, for something to be translated or written in another language.

    "Translate this into Spanish", "say thanks in Japanese" and "give me the French version" are requests.
    Translating into English, rating or checking a translation, a word's meaning, a request to reply in another
    language (see language_request), negations ("don't translate"), someone else's request, pasted, quoted and
    code text are not.
    """
    for line, match in _own_matches(text, _TRANSLATION_PATTERNS, hide_quoted=True):
        target = match["target"].lower()
        if _TRANSLATE_CODES.get(target) in (None, "en") or _CRITIQUE.search(_clause_around(line, match)):
            continue
        return True
    return False


# What comes right before a verb that asks for something: the start of a sentence or clause, "please", "can you", "I want
# you to", "and". After "the" or "a" it is a noun ("the rate of ...").
_ASKS = re.compile(
    r"(?:^|[.!?;:,\n…(\[]|\b(?:please|pls|kindly|and|then|also|just|now|first|next|ok|okay|hey|hi|so|well|actually|quickly|briefly"
    r"|(?:can|could|would|will)[ \t]+you|you[ \t]+(?:can|could|should|may|might|must)"
    r"|(?:want|need|like|ask|expect|wish)(?:[ \t]+you)?[ \t]+to|help[ \t]+me(?:[ \t]+to)?|let['’]?s|go[ \t]+ahead(?:[ \t]+and)?"
    r"|try[ \t]+to|to)\b)[ \t,]*$",
    re.IGNORECASE,
)


def review_request(text):
    """Report whether the text asks, in the user's own words, for a rating or check of a translation or a short text."""
    for line, match in _own_matches(text, _REVIEW_PATTERNS):
        # Only the words just before the verb matter, and a slice keeps this linear on a long line.
        if match.groupdict().get("verb") and not _ASKS.search(line[max(0, match.start() - 40):match.start()]):
            continue
        return True
    return False


def _class_of(wanted):
    """The inside of a regex character class that lists each character below U+20000 (and the variation selectors)
    that wanted accepts. re has no \\p{Lu}, so the class is listed once, at import."""
    ranges = []
    for code in (*range(0x20000), *range(0xE0100, 0xE01F0)):
        if wanted(chr(code)):
            if ranges and ranges[-1][1] == code - 1:
                ranges[-1][1] = code
            else:
                ranges.append([code, code])
    return "".join(f"\\U{low:08x}" if low == high else f"\\U{low:08x}-\\U{high:08x}" for low, high in ranges)


# The user's name, found in their own introductions and restated on the system message.
# On December 8, 2026, after "hi im kelvin", a long essay and one more exchange, "what is my
# name?" got the name in 1 of 20 replies while it was still in the context; with the note
# below, 20 of 20. Replies without it named the bot, or gave the user's name as the bot's own.
#
# The user's messages of one chat are read in order, a sentence at a time, and the latest clear
# statement wins: an introduction, a correction ("actually Sammy is fine") or a withdrawal ("my name
# isn't Jo"). A guess is worse than no name, so a sentence that is a question, a hypothetical, about
# another person, ambiguous, quoted, pasted or text to translate says nothing.
# Combining marks (Mn, Mc), which \w leaves out: "प्रिया" has six characters, three of them marks. Capital letters, so
# that the surname words of "I'm Zoë Ångström" are told apart from lowercase ones by str.isupper(), not by [A-Z].
_MARKS = _class_of(lambda character: unicodedata.category(character) in ("Mn", "Mc"))
_UPPER = _class_of(lambda character: character.isalpha() and character.isupper())
_NAME_WORD = rf"[^\W\d_][\w{_MARKS}'’-]*"
_CAP_WORD = rf"(?-i:[{_UPPER}])[\w{_MARKS}'’-]*"
_NAME = rf"(?P<name>{_NAME_WORD})"
# Further capitalized words of a full name, as in "My name is Kelvin De Asis".
_MORE_NAMES = rf"(?P<more>(?:[ \t]+{_CAP_WORD}){{0,2}})"
_GREETING = r"(?:hi|hello|hey|hiya|hola|buenas)"
# Words that may come before a casual "im Kelvin" at the start of a line.
_OPENER = (
    r"(?:hi|hello|hey|hiya|hola|buenas|howdy|yo|ok|okay|so|well|um|uh|oh|hmm|anyway|also|btw|sorry|thanks|thank you|"
    r"actually|no|nope|oops|wait|correction|good (?:morning|afternoon|evening)|there|again|everyone|friend|bot|csoulgpt)"
)
# "I'm" usually describes a state ("I'm tired"), so a bare "I'm" counts only at the start of a line or sentence
# (after a greeting) and only before the end of the sentence or a short tail such as "and", "from", "btw" or a
# greeting. "y" and "de" stay, so a surname such as "Kelvin de Asis" or "Maria de la Cruz" still ends a name.
_INTRO_TAIL = (
    r"(?:and|from|by the way|btw|here|y|de|instead|please|pls|thanks|thank you|how are you|how['’]?s it going|how is it going"
    r"|what['’]?s up|nice to meet you|pleased to meet you|good to meet you|hello|hi|hey|lol|haha)"
)
_INTRO_END = rf"(?=[ \t]*(?:$|[.!,;:…]|\b{_INTRO_TAIL}\b))"
# Up to two more capitalized words after the name of a casual introduction ("I'm Ana Luisa from Lisbon"). A word that
# ends an introduction (see _INTRO_END), or "or", is never one of them, so "I'm Kelvin De Asis" is still "Kelvin".
_MORE_CASUAL = rf"(?P<more>(?:[ \t]+(?!(?i:{_INTRO_TAIL}|or)\b){_CAP_WORD}){{0,2}})"
# The same for a withdrawal, which runs to the end of the name or a comma.
_MORE_FULL = rf"(?P<more>(?:[ \t]+(?!(?i:and|or|but|here|please|pls|thanks|thank)\b){_CAP_WORD}){{0,2}})"
_NAME_PATTERNS = (
    # Case is ignored in the phrase only, so _MORE_NAMES still needs capitals. "my name is actually Kel" names Kel.
    re.compile(rf"\b(?i:my name is|my name['’]s)[ \t]+(?:(?i:actually|really)[ \t]+)?{_NAME}{_MORE_NAMES}"),
    re.compile(rf"\bcall me[ \t]+{_NAME}{_MORE_CASUAL}{_INTRO_END}", re.IGNORECASE),
    re.compile(rf"\b{_GREETING}[ \t,!.]+(?:i am|i['’]?m)[ \t]+{_NAME}{_MORE_CASUAL}{_INTRO_END}", re.IGNORECASE),
    # At the start of the line or sentence, behind greetings and the like, in any case: "im kelvin".
    re.compile(rf"^[ \t>*#-]*(?:{_OPENER}\b[ \t,!.:;-]*)*(?:i am|i['’]?m|im)[ \t]+{_NAME}{_MORE_CASUAL}{_INTRO_END}", re.IGNORECASE),
    # A capitalized name after a comma or colon, as in "Well, I'm Kelvin".
    re.compile(rf"(?:^|(?<=[,:][ \t]))(?:I am|I['’]?m)[ \t]+(?P<name>{_CAP_WORD}){_MORE_CASUAL}{_INTRO_END}"),
)
# One run of spaces, then an optional mark and the spaces after it: two adjacent [ \t]* would split a long run of
# spaces every possible way (7.8 s for "my name isn't Jo" and 10,000 spaces).
_REPLACEMENT = (
    r"(?:[ \t]*(?:[,;.][ \t]*)?(?:but[ \t]+|actually[ \t]+)?(?:it['’]?s|it is|its|i['’]?m|i am|im|call me|my name is|my name['’]s)[ \t]+"
    rf"(?P<new>{_NAME_WORD}))?"
)
_WITHDRAWALS = (
    re.compile(rf"\bmy name (?:is not|isn['’]?t|is n['’]t|ain['’]?t)[ \t]+{_NAME}{_MORE_FULL}{_REPLACEMENT}", re.IGNORECASE),
    re.compile(rf"\bmy name['’]s not[ \t]+{_NAME}{_MORE_FULL}{_REPLACEMENT}", re.IGNORECASE),
    re.compile(
        rf"\b(?:do not|don['’]?t|dont|never|stop|no need to)[ \t]+(?:ever[ \t]+|again[ \t]+)?call(?:ing)?[ \t]+me[ \t]+{_NAME}{_MORE_FULL}{_REPLACEMENT}",
        re.IGNORECASE,
    ),
    re.compile(rf"\b(?:i am|i['’]?m|im)[ \t]+not[ \t]+{_NAME}{_MORE_FULL}{_REPLACEMENT}", re.IGNORECASE),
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
# A bare "make it X" is never one: "Make it Lavender" is an edit request, and "it" is no one's name.
_FIX_WORDS = r"(?:it['’]?s|it is|its|that['’]?s|that is|make that|change (?:it|that|my name) to|i meant|should be)"
_CORRECTION = re.compile(
    r"(?:(?:no|well|um|uh|ok|okay|wait|oh|hmm)[ \t,.!-]*)*"
    rf"(?:actually[ \t,:!.-]*(?:{_FIX_WORDS}[ \t]+)?"
    rf"|(?:oops|sorry|correction|my mistake|my bad)[ \t,:!.-]*{_FIX_WORDS}[ \t]+"
    r"|(?:make that|change (?:it|that|my name) to|i meant|should be|it['’]?s (?:actually|really))[ \t]+)"
    rf"(?P<name>{_NAME_WORD})"
    r"(?:[ \t]+is[ \t]+(?:fine|good|better|okay|ok|right|correct|perfect|great))?(?:[ \t]+(?:please|pls|thanks))?[.!]*",
    re.IGNORECASE,
)
# "It's Anna, not Ana": a correction that names the name it replaces, so it needs no name turn before it.
_NAME_CONTRAST = re.compile(
    r"(?:(?:no|well|um|uh|ok|okay|wait|oh|hmm|actually|sorry|oops)[ \t,.!-]*)*"
    rf"(?:it['’]?s|it is|its|that['’]?s|that is)[ \t]+(?P<name>{_NAME_WORD})(?:[ \t]*,)?[ \t]*(?:and[ \t]+)?not[ \t]+"
    rf"(?P<old>{_NAME_WORD}(?:[ \t]+{_CAP_WORD}){{0,2}})[.!]*",
    re.IGNORECASE,
)
# Words after "I'm", "call me" or "my name is" that are not names.
_NOT_NAMES = frozenset(
    "a an the not no so just also still really very too here there back home fine good great ok okay alright "
    "well sorry sure ready done new tired bored sad happy glad sick hungry busy lost confused stuck curious "
    "excited interested afraid scared worried late early free cool going trying looking learning working "
    "doing feeling thinking asking wondering using writing reading studying playing gonna about in at on "
    "from with your you yours my me later tomorrow maybe crazy whatever anything nothing something "
    "actually really instead what who how why when where now anytime hard difficult long short weird unique common spelled pronounced "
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
    "downtown uptown midtown overseas upstate offshore somewhere anywhere everywhere nowhere elsewhere "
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
    "dr mr mrs ms mx prof mister miss".split()
)
_ING = re.compile(r"[^\W\d_]{2,}ing$")
# Ordinary English words that follow a casual "im" or "call me" in lowercase far more often than a name does. They only
# count against a lowercase word, so "im Will" and "im rose" stay introductions, as do names that are also words.
_COMMON_WORDS = frozenset(
    "up down over off under above below behind near far close beside beyond within across along through between toward "
    "onto upon apart together alone aside ahead forward backward local rural urban remote global dry wet warm full half "
    "double blue red green yellow orange purple pink black white gray grey brown silver gold dying starving freezing "
    "boiling cooked toast gone wiped fried pumped psyched impressed amazed amused annoyed baffled charmed disgusted "
    "fired flustered fuming grounded insulted intrigued irritated mortified offended puzzled sleeping eating drinking "
    "single taken booked swamped slammed covered packed loaded stuffed wasted hammered trashed partial present absent "
    "next last first second third one two three four five six seven eight nine ten important relevant impressed".split()
)
# Words that are never a corrected name: "Make it Blue", "make that Shorter", "make it Five", "make it Markdown".
_NOT_CORRECTIONS = frozenset(
    "blue red green yellow orange purple pink black white gray grey brown silver gold teal cyan magenta beige navy maroon "
    "turquoise lime zero one two three four five six seven eight nine ten eleven twelve twenty thirty hundred thousand "
    "first second third last next once twice half double triple formal informal casual funny shorter longer shorter short "
    "simple simpler brief concise bold italic detailed polite friendly professional rhyme rhyming public private urgent "
    "clear clearer better worse bigger smaller larger louder softer faster slower darker lighter warmer colder cheaper "
    "stronger harder easier happier nicer kinder plain fancy neutral literal spicy sweet mild extra less more most least "
    "all none text markdown json python java javascript html css csv sql table list bullets code yaml xml pdf "
    "lavender crimson indigo salmon burgundy ivory khaki azure aqua fuchsia charcoal mustard "
    "arial helvetica calibri verdana tahoma roboto courier times cambria garamond futura impact consolas monaco menlo "
    "lato comic sans serif monospace bolder thinner wider narrower".split()
)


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
    """Whether two names are the same person's: equal, or one is the other's first name. Two full names differ unless equal."""
    first, second = first.casefold().split(), second.casefold().split()
    return first == second or (min(len(first), len(second)) == 1 and first[0] == second[0])


def _withdraws(withdrawn, current):
    """Whether "I'm not <withdrawn>" is about the current name: equal, or just its first name."""
    withdrawn, current = withdrawn.casefold().split(), current.casefold().split()
    return withdrawn == current or (len(withdrawn) == 1 and withdrawn[0] == current[0])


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
_REVIEW_PASTE = re.compile(
    r"\b(?:rate|grade|score|assess|evaluate|critique|review|proofread|edit|check)\s+"
    r"(?:(?:this|my|the|following)\s+){1,2}"
    r"(?:email|message|letter|text|draft|essay|paragraph|sentence|translation|passage)\b",
    re.IGNORECASE,
)


def _introduces_paste(line):
    """Whether a line introduces material for a task on the lines that follow.

    Two steps, because one pattern for both backtracked over a long line once per instruction in it (45 s for a
    pasted line of 20,000 "translate this into Spanish").
    """
    ending = line.rstrip(" \t")[-1:]
    return (ending in (":", "：") and _INSTRUCTED.search(line) is not None) or _REVIEW_PASTE.search(line) is not None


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
_GIVEN, _CORRECTED, _CONTRASTED, _WITHDRAWN, _DENIED = "given", "corrected", "contrasted", "withdrawn", "denied"


# How far before a statement the clause checks look, which keeps the scan linear.
_NAME_LOOK_BACK = 120
_OPEN_ENDED = re.compile(r"[ \t]*(?:\?|or\b|/|\|)", re.IGNORECASE)


def _full_name(word, more=""):
    return " ".join([_title(word), *more.split()])


def _likely_name(word, pattern=None):
    """Whether a word after "I'm" or "call me" may be a name: not a state, a place, or a common word typed in lowercase."""
    if not _plausible(word):
        return False
    return not (pattern is not _NAME_PATTERNS[0] and (word.islower() or word.isupper()) and word.casefold() in _COMMON_WORDS)


def _sentence_statements(sentence, masked, pretending):
    """Yield (kind, name, old) for what one sentence says about the speaker's name, in order.

    kind is _GIVEN, _CORRECTED, _CONTRASTED (a correction that names the name it replaces, as old), _WITHDRAWN (it
    counts only against the name in use) or _DENIED (it counts even with no such name in view). name is None for a
    withdrawal that names nobody ("that's not my name"). masked(position) tells whether a position of the sentence is
    inside quotation marks; pretending is True when the sentence before set up a game.
    """
    question = sentence.rstrip()[-1:] == "?"
    if pretending or (question and _QUESTION.match(sentence)):
        return
    # A game, or text to rework, runs to the end of the sentence.
    reworked = [found.start() for pattern in (_HYPOTHETICAL, _INSTRUCTED, _REVIEW_PASTE)
                if (found := pattern.search(sentence))]
    reworked = min(reworked, default=len(sentence))

    def clause(start):
        return _CLAUSE_BREAK.split(sentence[max(0, start - _NAME_LOOK_BACK):start])[-1]

    def blocked(start):
        """Whether the words before a statement make it not the speaker's own: a game, text to rework, another person."""
        before = clause(start)
        return reworked < start or _ANOTHER_PERSON.search(before) is not None or _UNSURE.search(before) is not None

    found = {}  # position in the sentence -> (kind, name, old); the same words matched by two patterns count once
    for pattern in _NAME_PATTERNS:
        for match in pattern.finditer(sentence):
            word, more = match["name"], match.groupdict().get("more") or ""
            if (
                not _likely_name(word, pattern) or masked(match.start("name")) or blocked(match.start())
                or (pattern is not _NAME_PATTERNS[0] and not all(_plausible(other) for other in more.split()))
                or _OPEN_ENDED.match(sentence, match.end("name") + len(more))
                # "don't call me Jo" is a withdrawal, below.
                or (pattern is _NAME_PATTERNS[1] and _NEGATED_BEFORE.search(clause(match.start())))
            ):
                continue
            found.setdefault(match.start("name"), (_GIVEN, _full_name(word, more), None))
    for number, pattern in enumerate(_WITHDRAWALS):
        for match in pattern.finditer(sentence):
            word = match.groupdict().get("name")
            position = match.start("name") if word else match.start()
            if masked(position) or blocked(match.start()):
                continue
            name = _full_name(word, match.groupdict().get("more") or "") if word else None
            # "my name isn't Jo" says Jo is not their name with or without an earlier introduction. "I'm not Jo" does
            # so for a capitalized word only, which is not a state or an -ing verb ("I'm not Googling it").
            strong = word is not None and _likely_name(word, pattern) and (
                number < 3 or (word[0].isupper() and not (len(word) >= 5 and _ING.fullmatch(word.lower())))
            )
            found.setdefault(position, (_DENIED if strong else _WITHDRAWN, name, None))
            replacement = match.groupdict().get("new")
            if replacement and _plausible(replacement) and not _OPEN_ENDED.match(sentence, match.end()):
                found.setdefault(match.start("new"), (_GIVEN, _title(replacement), None))
    stripped = sentence.strip(" \t")
    indent = len(sentence) - len(sentence.lstrip(" \t"))
    correction = None if question else _CORRECTION.fullmatch(stripped)
    if (
        correction and correction["name"][0].isupper() and _plausible(correction["name"])
        and correction["name"].casefold() not in _NOT_CORRECTIONS
    ):
        position = indent + correction.start("name")
        if not masked(position):
            found.setdefault(position, (_CORRECTED, correction["name"], None))
    contrast = None if question else _NAME_CONTRAST.fullmatch(stripped)
    if contrast and _plausible(contrast["name"]) and contrast["name"].casefold() not in _NOT_CORRECTIONS:
        position = indent + contrast.start("name")
        if not masked(position):
            old = contrast["old"].split()
            found.setdefault(position, (_CONTRASTED, _title(contrast["name"]), _full_name(old[0], " ".join(old[1:]))))
    for position in sorted(found):
        yield found[position]


_BLOCKQUOTE = re.compile(r"[ \t]*>")
_BACKTICKS = re.compile(r"`+")


def _blank_code(line):
    """Return the line with each inline code span (`like this`, ``or this``) replaced by spaces of the same length."""
    if "`" not in line:
        return line
    spans = []
    opening = None
    for run in _BACKTICKS.finditer(line):
        if opening is None:
            opening = run
        elif run.end() - run.start() == opening.end() - opening.start():
            spans.append((opening.start(), run.end()))
            opening = None
    if not spans:
        return line
    characters = list(line)
    for start, end in spans:
        characters[start:end] = " " * (end - start)
    return "".join(characters)


def _statements(text, tick=None):
    """Yield (kind, name, old) for each statement about the speaker's name in a message, in order.

    Role-labelled lines, code (fenced or inline), quoted blocks ("> ...") and text to translate are someone else's.
    tick, when given, is told the length of each line and sentence before it is read (recall uses it to check Stop).
    """
    pasted_below = False  # text that follows "translate the following:" is not the speaker's own
    for line, pasted in _lines(text):
        if tick is not None:
            tick(len(line) // 4 + 1)
        if pasted or pasted_below or _BLOCKQUOTE.match(line):
            continue
        line = _blank_code(line)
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
            if tick is not None:
                tick(len(sentence.group()) + 1)
            yield from _sentence_statements(sentence.group(), masked_at(sentence.start()), pretending)
            pretending = _SETS_UP_PRETENDING.search(sentence.group()) is not None
        pasted_below = _introduces_paste(line)


class Speaker(NamedTuple):
    name: str | None  # the name the user last gave and has not withdrawn
    earlier: tuple  # names they gave before that were replaced or withdrawn, other than the current one


# How many earlier names the note lists (the most recent ones): more only make a long chat's request longer.
MAX_EARLIER = 3


def speaker(texts, tick=None):
    """Return the Speaker the user's messages of this chat (and no other text) describe.

    tick, when given, hears how much text is about to be read (see _statements); it never changes the result.

    Quoted text, code, role-labelled lines and text to translate are someone else's words, so they are skipped.
    Introductions, corrections and withdrawals are read in order: the latest wins. A correction such as "make that
    Anna" or "actually Anna" counts only right after a message in which the user gave a name in their own words (as
    these rules read it: not quoted, pasted or translated, not a question), or when it says which name it replaces
    ("it's Anna, not Ana"). So "Make it Blue" never renames the user, and "make that Arial" after a quoted "call me
    Riley" does not either. A withdrawal naming a name counts also when that name was never introduced in these
    messages: an older record may still hold it.
    """
    current = None
    past = {}  # earlier names, oldest first; a name given again moves to the end
    after_name_turn = False  # the message before gave a name

    def remember(name):
        past.pop(name.casefold(), None)
        past[name.casefold()] = name

    def take(name):
        nonlocal current
        if current is not None and not _same_name(name, current):
            remember(current)
        current = name

    for text in texts:
        recent = after_name_turn
        after_name_turn = False
        for kind, name, old in _statements(unicodedata.normalize("NFC", text), tick):
            if kind in (_WITHDRAWN, _DENIED):
                if current is not None and (name is None or _withdraws(name, current)):
                    remember(current)
                    current = None
                elif kind == _DENIED:
                    remember(name)
                continue
            if kind == _CONTRASTED:
                if current is None or not _withdraws(old, current):
                    continue
            elif kind == _CORRECTED and (current is None or not recent):
                continue
            take(name)
            recent = after_name_turn = True
    earlier = tuple(name for name in past.values() if current is None or not _same_name(name, current))
    return Speaker(current, earlier[-MAX_EARLIER:])


def user_name(texts):
    """Return the name the user last gave for themselves in these messages, or None."""
    return speaker(texts).name


def _recent(names):
    """The last MAX_EARLIER different names, oldest first: a name given twice counts at its latest place."""
    return tuple(dict.fromkeys(reversed(tuple(names))))[:MAX_EARLIER][::-1]


def _listed(names):
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


_INTRODUCTION = re.compile(r"\bintroduc\w*[ \t]+(?:me|us)\b", re.IGNORECASE)
_ABOUT_NAME = re.compile(r"\bname\b", re.IGNORECASE)
_MORE_THAN_ONE = re.compile(r"\b(?:and|also|then|plus)\b|[.!?][ \t]+\S", re.IGNORECASE)


def _situation(prompt):
    """Return ("introduce" | "compound" | None) for the latest message, when the name note has more to say about it."""
    if not prompt:
        return None
    if any(delimiter in prompt for delimiter in ("\n", "\r", ":", "：")):
        lines = []
        for line, pasted in _lines(prompt):
            if pasted or _BLOCKQUOTE.match(line):
                continue
            if _introduces_paste(line):
                lines.append(re.split(r"[:：]", line, maxsplit=1)[0])
                break
            lines.append(line)
        prompt = "\n".join(lines)
    if _INTRODUCTION.search(prompt):
        return "introduce"
    if "?" in prompt and _ABOUT_NAME.search(prompt) and _MORE_THAN_ONE.search(prompt.strip()):
        return "compound"
    return None


def name_note(name, earlier=(), prompt=None, *, withdrawn=False):
    """Return the system-prompt sentences that tell the model the user's name, or None when there is nothing to say.

    earlier are names the user gave before that they have since replaced or withdrawn. A record of older messages
    may still hold them, so the note says they no longer count. prompt is the latest message: for a request to be
    introduced, or a question about the name with more to it, the note adds one sentence; otherwise it is unchanged.
    """
    situation = _situation(prompt)
    earlier = _recent(earlier)
    if name is None:
        if not earlier and not withdrawn:
            return None
        many = len(earlier) > 1
        note = (
            f"The user once gave the name{'s' if many else ''} {_listed(earlier)} but withdrew {'them' if many else 'it'}, "
            "so you don't know their name. "
            f"Ignore {'them' if many else 'it'} wherever {'they appear' if many else 'it appears'} in earlier messages or notes, "
            f"and do not use {'them' if many else 'it'} for the user."
        ) if earlier else (
            "The user withdrew their earlier name, so you don't know their name. Ignore names they withdrew."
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


# Whitespace (what \s matches) and the punctuation around a question.
_EDGE_CHARACTERS = "".join(character for character in map(chr, range(0x3001)) if character.isspace()) + ".,!?;:¿¡"


def _plain_question(prompt):
    """The prompt lowercased, without apostrophe styles, punctuation at its ends, lead-ins or trailers."""
    text = prompt.lower().replace("’", "'").replace("‘", "'")
    # strip() takes the edges in one pass; a regex ending in "$" retried from every space of a long run of them.
    text = " ".join(text.strip(_EDGE_CHARACTERS).split())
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
