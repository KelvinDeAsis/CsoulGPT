"""Reply languages: detecting a language, requests for one or for a translation, the user's name, and
replies the app gives without the model."""

import re
from typing import NamedTuple


# Reply languages the code can build prompts for; evaluate_chat.py can test any of them.
LANGUAGES = {"en": "English", "es": "Spanish", "zh": "Simplified Chinese", "pt": "Portuguese"}
# Languages the HTTP API and the CLI accept. A language is listed here only after it
# passes the language gate in evaluate_chat.py. Portuguese ("pt") did not pass and is
# held back pending a re-test.
APPROVED_LANGUAGES = ("en", "es", "zh")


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


def language_name(language):
    """Return the name of a reply language; an unknown code is a programming error."""
    if language not in LANGUAGES:
        raise ValueError(f"unknown reply language: {language!r}")
    return LANGUAGES[language]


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
