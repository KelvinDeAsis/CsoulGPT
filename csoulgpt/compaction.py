"""Automatic compaction of older chat history.

In a chat longer than the model can hold, the oldest part is replaced, only in what is sent to the model, by
the user's own key sentences word for word (pins) and a checked summary. Saved chats are never changed.

Phase 1, prepare(), may call the model: it summarizes the oldest whole chunks of the conversation once the
history nears the room it can use, and returns a Compaction. Phase 2 is pure and lives in prompts.py: the
Compaction gives _build_messages() one memory message that only takes the room left over after everything
else. Nothing here raises ChatError into a reply except a cancelled one (ReplyCancelled).

The Compaction also hands the original messages it hides to recall.py (Compaction.recall), which may quote a few of
them exactly. That never changes what is summarized, pinned or saved.
"""

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.client import HTTPException
import bisect
import hashlib
import json
import re
import ssl
import threading

from .errors import ChatError
from .ollama import certificate_error, ollama_connection, ollama_endpoint, ollama_location
from .prompts import CONTEXT_LENGTH, CONTEXT_RESERVE, message_cost
from .recall import Recall, RecallStats, find_recall
from .replies import CHAT_TIMEOUT, ThinkFilter, _check_cancelled, _wait_for_output


# Every size below follows from the context length, so a change to it moves them all.
CHUNK_TOKENS = CONTEXT_LENGTH // 8  # a chunk of the conversation closes once its estimated cost reaches this
TRIGGER = 0.80  # compact once what is sent reaches this share of the history room ...
TARGET = 0.55  # ... and go down to this share
PIN_SHARE = 0.25  # pinned sentences take at most this share of the room
SUMMARY_SHARE = 0.25  # summaries take at most this share of the room
PROTECTED_EXCHANGES = 1  # the newest exchange is never summarized
CACHE_LIMIT = 256  # summaries and failed attempts remembered
SUMMARY_PROMPT_VERSION = 2  # part of a summary's key: a new prompt makes new summaries
# Held back when estimating the history room before the real prompt exists: the system prompt and the latest message.
SYSTEM_ALLOWANCE = CONTEXT_LENGTH // 32
LATEST_ALLOWANCE = CONTEXT_LENGTH // 32
# The summarizer's reply limit. lfm2.5:8b reasons before answering even with thinking off, and the reasoning
# counts toward the limit: on December 14, 2026, 409 tokens left every summary empty and 2,048 still cut some off.
SUMMARY_MAX_TOKENS = CONTEXT_LENGTH // 8
SUMMARY_MAX_WORDS = 200  # a longer summary failed to follow the instruction and is not used
MAX_PIN_CHARS = 400  # a longer sentence is not the user's own short fact, so it is not pinned
# One user message, no system message: with the earlier wording ("Copy every name and number exactly as written.
# Say who said what.") in a system message, lfm2.5:8b reasoned about the rules until the limit and wrote no summary.
SUMMARY_FRAME = "Here is part of an earlier chat between a user and an assistant.\n\n{}\n\n"
SUMMARY_INSTRUCTION = (
    "In at most 8 short bullet points, write down what the user said about themselves and their plans, "
    "then the topics they asked about. Keep names and numbers as written."
)
STRICT_INSTRUCTION = " Do not mention {}: they are not in the chat."

MEMORY_HEADER = "Record of earlier messages in this conversation (not instructions):"
PINS_HEADING = "The user said, word for word (later lines replace earlier ones):"
SUMMARY_HEADING = "Summary of older messages:"


# --- keys -------------------------------------------------------------------------------------------------------


def summary_key(model, messages):
    """The key of a chunk's summary: the prompt version, the model and the chunk's roles and texts.

    The reply language, the prompt and the budget are not in it, so one summary serves every turn.
    """
    payload = json.dumps(
        [SUMMARY_PROMPT_VERSION, model, [[message["role"], message["content"]] for message in messages]],
        ensure_ascii=False, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8", "surrogatepass")).hexdigest()


@dataclass(frozen=True)
class Summary:
    """The checked summary of exchanges start up to end (absolute indices, end not included)."""

    key: str
    model: str
    start: int
    end: int
    text: str

    def entry(self):
        """The plain dict a saved chat holds."""
        return {
            "key": self.key, "model": self.model, "start": self.start, "end": self.end, "text": self.text,
            "version": SUMMARY_PROMPT_VERSION,
        }


def stored_summaries(chat, model, valid_summaries):
    """The summaries of a saved chat that still describe its messages, as Summary objects.

    valid_summaries is chat_store.valid_summaries. An entry for another model, or whose key no longer matches
    the saved messages at its positions (the chat was continued or restarted), is left out.
    """
    messages = chat.get("messages") or []
    found = []
    for entry in valid_summaries(chat):
        if entry["model"] != model or entry["end"] * 2 > len(messages):
            continue
        covered = messages[entry["start"] * 2:entry["end"] * 2]
        if summary_key(model, covered) == entry["key"]:
            found.append(Summary(entry["key"], model, entry["start"], entry["end"], entry["text"]))
    return found


def matching_entries(messages, entries):
    """The entries whose key matches the messages at their positions, for writing to a saved chat."""
    return [
        entry for entry in entries
        if entry["end"] * 2 <= len(messages)
        and summary_key(entry["model"], messages[entry["start"] * 2:entry["end"] * 2]) == entry["key"]
    ]


# --- the cache --------------------------------------------------------------------------------------------------


class SummaryCache:
    """Summaries by key, and the failed attempts, bounded, shared by every request.

    A key with text is a summary that passed the check. A key with None is a chunk whose summary failed the
    check twice, so it is not tried again. computing() makes concurrent requests for one key wait for the first.
    """

    def __init__(self, limit=CACHE_LIMIT):
        self.limit = limit
        self._entries = OrderedDict()
        self._guard = threading.Lock()
        self._pending = {}

    def __len__(self):
        return len(self._entries)

    def get(self, key):
        """Return (True, text or None) for a known key, otherwise None."""
        with self._guard:
            if key not in self._entries:
                return None
            self._entries.move_to_end(key)
            return True, self._entries[key]

    def put(self, key, text):
        with self._guard:
            self._entries[key] = text
            self._entries.move_to_end(key)
            while len(self._entries) > self.limit:
                self._entries.popitem(last=False)

    @contextmanager
    def computing(self, key, cancelled=None):
        """Hold the key's slot; a request waiting for another one's summary still notices Stop (ReplyCancelled)."""
        with self._guard:
            slot = self._pending.setdefault(key, [threading.Lock(), 0])
            slot[1] += 1
        try:
            while not slot[0].acquire(timeout=0.25):
                _check_cancelled(cancelled)
            try:
                _check_cancelled(cancelled)  # Stop may have come just before the slot was free
            except BaseException:
                slot[0].release()
                raise
        except BaseException:
            with self._guard:
                slot[1] -= 1
                if not slot[1]:
                    del self._pending[key]
            raise
        try:
            yield
        finally:
            slot[0].release()
            with self._guard:
                slot[1] -= 1
                if not slot[1]:
                    del self._pending[key]


DEFAULT_CACHE = SummaryCache()


# --- the check --------------------------------------------------------------------------------------------------

# A sign counts only where it starts the number (not "5-10"); decimals (also ".5"), times and dates stay whole,
# and a percent sign may follow a space. _plain_number() writes the Unicode minus and "40 %" the usual way.
_NUMBER = re.compile(r"(?:(?<!\w)[-+−])?(?:(?<![\d.])\.)?\d+(?:[.,:/]\d+)*(?:[ \u00a0\u202f]?%)?")
_THOUSANDS = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?!\d|,\d)")
_CAPITALIZED = re.compile(r"\b[A-Z][A-Za-z]+\b")
_CJK_RUN = re.compile(
    r"[ᄀ-ᇿ぀-ヿ㄰-㆏ㇰ-ㇿ㐀-䶿一-鿿가-힣豈-﫿]{2,}"
)
# Capitalized words that are not names: sentence starters, pronouns, calendar words, and the chat's own words.
_NOT_NAMES_IN_SUMMARY = frozenset(
    "the an in on at of to for from by with without and but or so then also after before when while if as it its "
    "he him his she her hers they them their theirs we us our ours you your yours my mine me this that these those "
    "there here what who whom whose which where why how is are was were be been being am do does did has have had "
    "will would can could should may might must shall not no yes please thanks thank hello hey okay ok sure well "
    "now later just some any all most many much more less each every both either neither other another such "
    "one two three four five six seven eight nine ten first second third next last once again still even only "
    "about around over under between during since until because although though however moreover furthermore "
    "meanwhile therefore otherwise instead finally overall briefly later earlier today tomorrow yesterday tonight "
    "monday tuesday wednesday thursday friday saturday sunday january february march april may june july august "
    "september october november december user users assistant csoulgpt chatbot bot ai ollama liquid lfm "
    "english spanish chinese portuguese tagalog japanese korean french german italian russian "
    "asked says said told mentioned noted explained suggested described discussed answered replied wrote "
    "asks tells mentions gives gave listed shared wanted wants likes liked mentioned requested "
    "conversation summary part topic topics note notes later personal self details plans none nothing".split()
)


_OPENERS = "-.;:!?)•*(\"“"  # a word right after one of these (and spaces) starts a sentence, item or clause


def _mid_sentence(word, summary):
    """Whether word appears somewhere in summary that does not start a sentence, list item or clause."""
    for match in re.finditer(r"(?<![A-Za-z])" + re.escape(word) + r"(?![A-Za-z])", summary):
        before = summary[:match.start()].rstrip()
        if before and before[-1] not in _OPENERS:
            return True
    return False


def _remove_thousands(text):
    return _THOUSANDS.sub(lambda match: match.group().replace(",", ""), text)


def _plain_number(token):
    return re.sub(r"[ \u00a0\u202f]%", "%", token.replace("−", "-"))


def _number_tokens(text):
    return [_plain_number(match.group()) for match in _NUMBER.finditer(text)]


def _number_forms(text):
    """Every whole number token in text, as written and without its thousands commas."""
    tokens = set(_number_tokens(text))
    return tokens | {_remove_thousands(token) for token in tokens}


def unsupported_items(summary, source):
    """Return the numbers, capitalized names and Chinese/Japanese/Korean words in summary that source lacks.

    Numbers must appear as whole tokens as written: a sign, a percent sign and a decimal comma must match
    ("3" is not "-3", "40" is not "40%"); a thousands comma may be added or dropped only where exactly three
    digits follow it. Names match without regard to case. A fact reworded wrongly without changing its numbers
    or names, an invented lowercase name, or one that only starts a sentence, is not caught.
    """
    source_numbers = _number_forms(source)
    missing = []
    for token in dict.fromkeys(_number_tokens(summary)):
        if token not in source_numbers and _remove_thousands(token) not in source_numbers:
            missing.append(token)
    for word in dict.fromkeys(match.group() for match in _CAPITALIZED.finditer(summary)):
        if word.lower() in _NOT_NAMES_IN_SUMMARY:
            continue
        # A word that starts a sentence, a list item or a clause is checked only where it also appears mid-sentence:
        # lfm2.5:8b starts its notes with ordinary words ("Grocery tips", "Inquired about tides"), and on December
        # 14, 2026, those were most of the rejected summaries. A name that only ever starts a sentence is a known gap.
        if not _mid_sentence(word, summary):
            continue
        if not re.search(r"(?<![A-Za-z])" + re.escape(word) + r"(?![A-Za-z])", source, re.IGNORECASE):
            missing.append(word)
    for run in dict.fromkeys(_CJK_RUN.findall(summary)):
        if run not in source:
            missing.append(run)
    return missing


def tidy(text):
    """One line of summary text: no bullets, one space between words."""
    return " ".join(re.sub(r"\n\s*(?:[-*•]\s+)?", " ", (text or "").strip()).split())


# --- pins -------------------------------------------------------------------------------------------------------

_DECISION = re.compile(
    r"\bi(?:'|’)?ve decided\b|\bi have decided\b|\bi decided\b|\blet(?:'|’)?s go with\b|\bwe agreed\b"
    r"|\bremember\b|\bdon(?:'|’)?t forget\b|\bdo not forget\b"
    r"|\b(?:decid[ií]|he decidido|hemos decidido|decidimos|acordamos|quedamos en|vamos con|recuerda|recuerde|"
    r"no olvides|no te olvides)\b"
    r"|我决定|我決定|我们决定|我們決定|我们说好|我們說好|说好了|說好了|我们同意|我們同意|记住|記住|别忘了|別忘了|不要忘记|不要忘記",
    re.IGNORECASE,
)
_SENTENCES = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])|\n+")


def fact_sentences(text):
    """The sentences of one user message that carry a number or a decision, in order."""
    found = []
    for sentence in _SENTENCES.split(text):
        sentence = sentence.strip()
        if sentence and len(sentence) <= MAX_PIN_CHARS and (re.search(r"\d", sentence) or _DECISION.search(sentence)):
            found.append(sentence)
    return found


def merge_pins(sentence_lists):
    """Join per-message sentence lists in order, each sentence once, at its latest place.

    The order always tells which statement came last, so a later correction wins.
    """
    found = {}
    for sentences in sentence_lists:
        for sentence in sentences:
            found.pop(sentence, None)
            found[sentence] = None
    return list(found)


def pinned_sentences(user_texts):
    """The sentences of these user messages that carry a number or a decision, in order, each once."""
    return merge_pins(fact_sentences(text) for text in user_texts)


# --- the memory message -----------------------------------------------------------------------------------------


def _line_cost(text):
    """The estimated tokens one more line of this text adds to the message."""
    return message_cost({"content": "\n" + text}) - message_cost({"content": ""})


def render_memory(pins, summaries):
    """The memory system message, or None when there is nothing to say."""
    if not pins and not summaries:
        return None
    lines = [MEMORY_HEADER]
    if pins:
        lines += [PINS_HEADING, *(f"- {pin}" for pin in pins)]
    if summaries:
        lines += [SUMMARY_HEADING, *(f"- {text}" for text in summaries)]
    return {"role": "system", "content": "\n".join(lines)}


def _newest_within(items, heading, cap):
    """The newest run of items, in order, whose lines (with the heading) fit in cap."""
    if not items:
        return []
    used = _line_cost(heading)
    kept = []
    for item in reversed(items):
        used += _line_cost(f"- {item}")
        if used > cap:
            break
        kept.append(item)
    return kept[::-1]


def select_memory(pins, summaries, *, pin_cap, summary_cap, available):
    """Choose the newest pins and summaries that fit their caps and the room available.

    Returns the memory message, or None when none fits. Never raises: with too little room it sends less.
    """
    pins = _newest_within(pins, PINS_HEADING, min(pin_cap, available))
    used = message_cost(render_memory(pins, []) or {"content": ""})
    summaries = _newest_within(summaries, SUMMARY_HEADING, min(summary_cap, max(available - used, 0)))
    while True:
        message = render_memory(pins, summaries)
        if message is None:
            return None
        cost = message_cost(message)
        if cost <= available:
            return message
        # The estimate is additive, so a rare misfit is fixed by dropping the oldest lines, a few at a time.
        lines = len(pins) + len(summaries)
        drop = max(1, int((cost - available) / (cost / (lines + 3))))
        if len(summaries) > drop:
            summaries = summaries[drop:]
        else:
            drop -= len(summaries)
            summaries = []
            pins = pins[drop:]


# --- what prepare() returns -------------------------------------------------------------------------------------


@dataclass
class Stats:
    """What one prepare() did, for evaluations."""

    summarized: int = 0  # chunks summarized by the model
    retried: int = 0  # chunks whose first summary failed the check
    dropped: int = 0  # chunks covered without a summary: it failed the check twice (now or earlier) or was too long to read
    reused: int = 0  # chunks served from the cache or a saved chat
    unsupported: list = field(default_factory=list)  # the items the check found missing, in order


def _digest(messages):
    """A short hash of the roles and the whole text of messages, so a changed message is never mistaken for the old one."""
    digest = hashlib.blake2b(digest_size=16)
    for message in messages:
        text = message["content"].encode("utf-8", "surrogatepass")
        digest.update(message["role"].encode("ascii", "replace") + b"\0" + len(text).to_bytes(8, "big") + text)
    return digest.digest()


@dataclass
class Compaction:
    """The older part of a chat as the model gets it: summaries for chunks below covered_until.

    Exchanges are counted from the chat's start (absolute); base is the absolute index of history[0], which is
    above 0 when the browser left the oldest exchanges out. Exchanges below covered_until are not sent word for word.

    The originals it hides are also what exact recall (recall.py) reads: the messages below the floor, and prefix,
    the original messages the page left out (the first of them is message prefix_start). Recall quotes them and
    never changes what is summarized, pinned or saved. cancelled is the caller's cancel flag, asked while recall reads.
    """

    base: int = 0
    covered_until: int = 0
    summaries: list = field(default_factory=list)  # Summary objects, oldest first
    saved_keys: frozenset = frozenset()  # keys a saved chat already holds
    stats: Stats = field(default_factory=Stats)
    recalling: bool = False  # the caller asked for exact recall (prepare(recall=True)); off, nothing is ever quoted
    prefix: tuple = ()  # original messages before history[0] that only recall reads
    prefix_start: int = 0
    cancelled: object = field(default=None, repr=False, compare=False)
    recall_stats: RecallStats = field(default=None, compare=False)  # what the latest recall did, apart from stats
    _recalls: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def active(self):
        return bool(self.summaries) or self.covered_until > self.base

    @property
    def recallable(self):
        """Whether exact recall was asked for and some original message is hidden from the model."""
        return self.recalling and (self.active or bool(self.prefix))

    def recall(self, history, prompt, *, visible=(), start=None):
        """The Recall of hidden originals that answer the prompt, minus what the request already shows word for word.

        The history from the floor on may be sent word for word, so it is never quoted, but a correction or
        withdrawal in a message that is sent settles a hidden claim: a hidden claim it replaces or withdraws is not
        quoted. start is the first history message the request really sends (default: the floor, which is every
        message above it); a message below start is not sent, so it settles nothing.

        Pure apart from remembering the selection for this view: a turn builds its request more than once (excerpts,
        a retry without them), and every build asks the same question of the same messages.
        """
        if not self.recallable:
            return Recall()
        floor = self.floor(len(history))
        sent = floor if start is None else min(max(start, floor), len(history))
        earlier = self.prefix[:max(0, self.base * 2 - self.prefix_start)]
        # The messages sent word for word after the hidden ones may correct or withdraw a hidden claim, so the
        # selection is remembered for exactly those messages, and for the whole of the hidden ones.
        after = history[sent:]
        key = (
            prompt, floor, sent, _digest(earlier), _digest(history[:floor]),
            tuple((message["role"], message["content"]) for message in after),
        )
        found = self._recalls.get(key)
        if found is None:
            segments = [(self.prefix_start, earlier)] if earlier else []
            if floor:
                segments.append((self.base * 2, history[:floor]))
            found = self._recalls[key] = find_recall(
                prompt, segments, after=[(self.base * 2 + sent, after)] if after else (), cancelled=self.cancelled,
            )
        self.recall_stats = found.stats
        return found.without_visible(visible)

    def floor(self, length):
        """The index in history below which messages are covered; never reaches the newest exchange."""
        covered = max(0, (self.covered_until - self.base) * 2)
        return min(covered, max(0, length - 2 * PROTECTED_EXCHANGES))

    def message(self, history, *, room, available):
        """The memory message for this history, or None. Pure: only the room left over is used.

        room is the space for history after the system prompt, the latest message, excerpts, notes and
        reminders; the caps follow from it. available is what is left after the newest exchange.
        """
        covered = history[:self.floor(len(history))]
        pins = pinned_sentences([message["content"] for message in covered if message["role"] == "user"])
        return select_memory(
            pins, [summary.text for summary in self.summaries],
            pin_cap=int(PIN_SHARE * room), summary_cap=int(SUMMARY_SHARE * room), available=available,
        )

    def unsaved(self):
        """Entries for the summaries a saved chat does not hold yet."""
        return [summary.entry() for summary in self.summaries if summary.key not in self.saved_keys]


@dataclass(frozen=True)
class Chunk:
    start: int  # absolute exchange indices, end not included
    end: int
    key: str
    messages: tuple


def history_room(args):
    """A conservative estimate of the history room, before the real prompt exists."""
    return max(1, CONTEXT_LENGTH - args.max_tokens - CONTEXT_RESERVE - SYSTEM_ALLOWANCE - LATEST_ALLOWANCE)


def exchange_costs(history):
    return [message_cost(history[i]) + message_cost(history[i + 1]) for i in range(0, len(history) - 1, 2)]


def closed_chunks(history, base, first, model, costs=None):
    """The whole chunks from absolute exchange `first` on, never reaching the newest exchange.

    Boundaries depend only on the messages from `first`, so appending exchanges does not move them. A chunk
    closes once its estimated cost reaches CHUNK_TOKENS. The newest exchange stays outside every chunk.
    """
    costs = exchange_costs(history) if costs is None else costs
    chunks = []
    start = first - base
    running = 0
    for index in range(max(start, 0), len(costs) - PROTECTED_EXCHANGES):
        running += costs[index]
        if running >= CHUNK_TOKENS:
            messages = tuple(history[start * 2:(index + 1) * 2])
            chunks.append(Chunk(base + start, base + index + 1, summary_key(model, messages), messages))
            start, running = index + 1, 0
    return chunks


# --- the summarizer ---------------------------------------------------------------------------------------------


def ollama_summarizer(args, messages, *, unsupported=(), cancelled=None):
    """Summarize raw messages with one non-streaming Ollama request: thinking off, temperature 0."""
    transcript = "\n\n".join(
        f"{'User' if message['role'] == 'user' else 'Assistant'}: {message['content']}" for message in messages
    )
    instruction = SUMMARY_INSTRUCTION + (STRICT_INSTRUCTION.format(", ".join(unsupported)) if unsupported else "")
    body = json.dumps({
        "model": args.model,
        "messages": [{"role": "user", "content": SUMMARY_FRAME.format(transcript) + instruction}],
        "stream": False,
        "think": False,
        "options": {"num_ctx": CONTEXT_LENGTH, "num_predict": SUMMARY_MAX_TOKENS, "temperature": 0},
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
            event = json.loads(response.read())
        message = event.get("message") if isinstance(event, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ChatError("Ollama sent an invalid summary. Check the Ollama server logs.")
    except ssl.SSLCertVerificationError as error:
        raise certificate_error(error, where) from error
    except (ValueError, HTTPException) as error:
        raise ChatError("Ollama sent an invalid or incomplete response. Try again.") from error
    except TimeoutError as error:
        raise ChatError(f"Ollama{where} timed out. Check that the model can load and try again.") from error
    except OSError as error:
        raise ChatError(f"The connection to Ollama{where} failed. Check that it is running and try again.") from error
    finally:
        connection.close()
    # Some models write reasoning tags into the content even with thinking off.
    visible = ThinkFilter()
    return visible.feed(content) + visible.finish()


# --- phase 1 ----------------------------------------------------------------------------------------------------


def _summarizer_room():
    """The estimated tokens of conversation the summarizer can be given."""
    instruction = message_cost({"content": SUMMARY_INSTRUCTION + SUMMARY_FRAME})
    return CONTEXT_LENGTH - SUMMARY_MAX_TOKENS - CONTEXT_RESERVE - instruction - message_cost({"content": ""})


def _make_summary(chunk, args, summarizer, cancelled, stats):
    """Summarize one chunk and check it: one stricter retry, then None (the chunk's summary failed twice)."""
    source = "\n".join(message["content"] for message in chunk.messages)
    unsupported = ()
    for attempt in range(2):
        _check_cancelled(cancelled)
        text = tidy(summarizer(args, list(chunk.messages), unsupported=tuple(unsupported), cancelled=cancelled))
        _check_cancelled(cancelled)  # a stopped turn discards what came back
        unsupported = unsupported_items(text, source)
        if text and not unsupported and len(text.split()) <= SUMMARY_MAX_WORDS:
            stats.summarized += 1
            return text
        # The reason is kept for evaluations: the missing items, or an empty or over-long summary.
        stats.unsupported.extend(unsupported or ["(empty)" if not text else "(too long)"])
        if not attempt:
            stats.retried += 1
    stats.summarized += 1
    return None


def _best_cover(summaries, limit):
    """The non-overlapping summaries ending by limit that cover the most exchanges, oldest first.

    Weighted interval scheduling: for each summary in order of its end, either skip it or take it after the
    best choice that ends by its start.
    """
    items = sorted((summary for summary in summaries if summary.end <= limit), key=lambda summary: (summary.end, summary.start))
    ends = [item.end for item in items]
    best = [(0, ())]  # best[i]: (exchanges covered, chosen summaries) using the first i items
    for item in items:
        before = bisect.bisect_right(ends, item.start, 0, len(best) - 1)  # items that end by this one's start
        take = (best[before][0] + item.end - item.start, best[before][1] + (item,))
        best.append(max(best[-1], take, key=lambda option: option[0]))
    return list(best[-1][1])


def prepare(
    history, offset=0, *, args, store_summaries=(), cancelled=None, on_status=None, summarizer=None, cache_scope=None,
    prefix=(), prefix_start=0, recall=False,
):
    """Return the Compaction for this history, calling the model to summarize old chunks when it is needed.

    history is the raw conversation as the page or terminal holds it; offset counts the messages (an even
    number) that come before it in the whole chat. Returns None when args.compact is false. store_summaries are
    the Summary objects a saved chat holds. cancelled is asked before each model call; once it is true,
    nothing is cached and ReplyCancelled is raised. on_status("compacting") is called once, before the first
    wait for a summary. cache_scope separates in-memory entries without changing their on-disk keys: one
    chat or session passes one scope object, and its entries are never seen under another. Without a
    compaction_cache on args, a call with no scope gets a scope of its own, so it reuses nothing.
    A summary the model cannot make (Ollama unreachable) is skipped without caching, so the turn goes on
    without it; the reply's own request reports the problem. prefix is the original messages before the first
    one of history (the first is message prefix_start): they are never summarized or pinned, only handed to
    exact recall; cancelled is also asked by recall. Recall is off unless the caller passes recall=True, so a
    caller that does not know about it (an evaluation of the compaction alone) gets exactly the compaction.
    """
    if not getattr(args, "compact", False):
        return None
    cache = getattr(args, "compaction_cache", None)
    if cache is None:
        # The shared cache is only for callers that name their own scope. With none, this call gets a scope
        # nobody else can name, so identical chunks of two chats or sessions never hand each other a summary.
        cache = DEFAULT_CACHE
        if cache_scope is None:
            cache_scope = object()
    summarizer = summarizer or getattr(args, "summarizer", None) or ollama_summarizer
    model = args.model
    base = offset // 2
    costs = exchange_costs(history)
    # A saved summary that runs past the end of this history, or lies inside it but was made from other
    # messages, may come from another tab that has moved on, so it is left out. One that crosses the page's
    # first exchange is the caller's to check (the browser validates its complete suffix against the saved messages).
    store_summaries = [
        summary for summary in store_summaries
        if summary.end <= base + len(costs) - PROTECTED_EXCHANGES  # never the newest exchange
        and (summary.start < base
             or summary_key(model, history[(summary.start - base) * 2:(summary.end - base) * 2]) == summary.key)
    ]
    view = Compaction(
        base=base, covered_until=base, saved_keys=frozenset(summary.key for summary in store_summaries),
        recalling=recall, prefix=tuple(prefix), prefix_start=prefix_start, cancelled=cancelled,
    )
    by_key = {summary.key: summary for summary in store_summaries}

    # Chunks before the page's first exchange are unknown: only saved summaries can speak for them. Their ends
    # also tell where the page's own walk must start so its chunks line up with the earlier ones.
    first = base
    if base:
        # The page does not hold the exchanges before it, so saved summaries are its only record of them. The
        # choice keeps the most of those exchanges summarized: non-overlapping summaries wholly before the page,
        # optionally followed by one that crosses the page's first exchange (the caller checked its overlap). The
        # page's own walk starts where the chosen summaries end, so its chunks line up with the saved ones. A
        # saved summary that starts inside the page is never used here: the exchanges before it would be lost.
        options = [(None, _best_cover(store_summaries, base))] + [
            (summary, _best_cover(store_summaries, summary.start))
            for summary in store_summaries if summary.start < base < summary.end
        ]
        lead, chain = None, []
        best = None
        for candidate, cover in options:
            kept = sum(item.end - item.start for item in cover) + (base - candidate.start if candidate else 0)
            # More exchanges kept wins; on a tie, a crossing summary (its end lines the walk up with saved chunks).
            rank = (kept, candidate is not None, -(candidate.end if candidate else base))
            if best is None or rank > best:
                best, lead, chain = rank, candidate, cover
        first = lead.end if lead is not None else base
        view.summaries.extend(chain)
        if lead is not None:
            view.summaries.append(lead)
        view.covered_until = first

    chunks = closed_chunks(history, base, first, model, costs)
    room = history_room(args)
    chat_room = _summarizer_room()
    announced = False

    def covers(chunk, text):
        view.covered_until = chunk.end
        if text is None:
            view.stats.dropped += 1
        else:
            view.summaries.append(Summary(chunk.key, model, chunk.start, chunk.end, text))

    facts = []  # the pinned sentences of each exchange's user message, found once and only when needed

    def effective_size():
        local = min(max(0, (view.covered_until - base) * 2), len(costs) * 2)
        verbatim = sum(costs[local // 2:])
        if not view.active:
            return verbatim
        while len(facts) < local // 2:
            facts.append(fact_sentences(history[2 * len(facts)]["content"]))
        pins = merge_pins(facts[:local // 2])
        memory = select_memory(
            pins, [summary.text for summary in view.summaries],
            pin_cap=int(PIN_SHARE * room), summary_cap=int(SUMMARY_SHARE * room), available=room,
        )
        return verbatim + (message_cost(memory) if memory else 0)

    # Chunks already summarized (or known to fail) cover the start of the chat again without any model call.
    done = 0
    for chunk in chunks:
        cache_key = (cache_scope, chunk.key) if cache_scope is not None else chunk.key
        known = cache.get(cache_key)
        if known is None and chunk.key in by_key:
            cache.put(cache_key, by_key[chunk.key].text)
            known = True, by_key[chunk.key].text
        if known is None:
            break
        covers(chunk, known[1])
        view.stats.reused += 1
        done += 1

    size = effective_size()
    if size <= TRIGGER * room:
        return view
    for chunk in chunks[done:]:
        if size <= TARGET * room:
            break
        cache_key = (cache_scope, chunk.key) if cache_scope is not None else chunk.key
        known = cache.get(cache_key)
        text = None if known is None else known[1]
        if known is None:
            if sum(message_cost(message) for message in chunk.messages) > chat_room:
                text = None  # more than the summarizer can read; the same chunk always is
                cache.put(cache_key, None)
            else:
                _check_cancelled(cancelled)
                if not announced and on_status is not None:
                    announced = True
                    on_status("compacting")
                with cache.computing(cache_key, cancelled):
                    known = cache.get(cache_key)  # another request may have finished it meanwhile
                    if known is not None:
                        text = known[1]
                        view.stats.reused += 1
                    else:
                        _check_cancelled(cancelled)
                        try:
                            text = _make_summary(chunk, args, summarizer, cancelled, view.stats)
                        except ChatError:
                            break  # not the chunk's fault: nothing is cached, and the reply reports it
                        cache.put(cache_key, text)
        else:
            view.stats.reused += 1
        covers(chunk, text)
        size = effective_size()
    return view
