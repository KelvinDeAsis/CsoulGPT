"""Streaming a reply from Ollama: hiding reasoning, and retrying a reply that is empty, repeated,
claims its text is already translated, or says looked-up excerpts do not answer."""

from contextlib import closing
from difflib import SequenceMatcher
from http.client import HTTPException
import json
import re
import select
import ssl
import time

from .errors import ChatError, ReplyCancelled, ReplyTruncated
from .language import language_name
from .ollama import certificate_error, ollama_connection, ollama_endpoint, ollama_location
from .prompts import CONTEXT_LENGTH, CONTEXT_RESERVE, MAX_REPLY_TOKENS, message_cost


EMPTY_REPLY = "The model returned no answer. Try again."


# Seconds a chat request waits for Ollama's first output, and then for each later read.
CHAT_TIMEOUT = 120
# Seconds between checks for a cancelled reply while waiting for that first output.
CANCEL_POLL = 0.25
NO_TEXT_LIMIT = "The reply reached the token limit before producing text. Try again."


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
