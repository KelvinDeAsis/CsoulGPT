"""Tests for automatic compaction: chunks, pins, the check, the cache, cancelling, and the messages sent."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import replace
import io
import json
import random
import threading
import time
import unicodedata
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from http.client import HTTPConnection

import chat_store
import knowledge
import local_chat
from csoulgpt import compaction
from csoulgpt.compaction import (
    CHUNK_TOKENS, PIN_SHARE, SUMMARY_SHARE, TARGET, TRIGGER, Compaction, Summary, SummaryCache, closed_chunks,
    exchange_costs, history_room, matching_entries, pinned_sentences, prepare, stored_summaries, summary_key,
    unsupported_items,
)
from csoulgpt.errors import ChatError, ReplyCancelled
from csoulgpt.language import language_request, name_note, needs_reminder, speaker, user_name
from csoulgpt.prompts import (
    CONTEXT_LENGTH, CONTEXT_RESERVE, CONTINUE_PROMPT, ENGLISH_REMINDER, MESSAGE_TOO_LONG, RATING_NOTE, RECALL_TOKENS,
    TRANSLATION_NOTE, _build_messages, _keep_exchanges, _mentions_name, _task_note, lookup_messages, message_cost,
    system_prompt,
)
from csoulgpt.recall import RECALL_RULE, RECALL_SCAN_MESSAGES, Recall, Span


# What main (68a27e3) did for English, with the translation path removed: with compaction off or not needed, the messages
# must be the same. It calls today's helpers (user_name, needs_reminder, language_request), so it checks how they are
# combined; their own tests compare them with main's behaviour.
def legacy_build_messages(history, prompt, max_tokens, partial, *, model, excerpts=""):
    """Build a request, with the excerpt block, if any, on the question and its rule on the system message.

    The reminder check reads the user's own words, never the excerpts.
    """
    system = {"role": "system", "content": system_prompt(model)}
    reminder = ENGLISH_REMINDER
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
        system["content"] += " " + name_note(name)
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
        remaining -= message_cost(reminder)
    if remaining < 0:
        raise ChatError(MESSAGE_TOO_LONG)
    start = len(history)
    while start:
        exchange = history[start - 2], history[start - 1]
        exchange_cost = sum(message_cost(message) for message in exchange)
        # The first kept exchange that needs the reminder must also make room for it.
        triggers = not reminded and needs_reminder(exchange)
        if triggers:
            exchange_cost += message_cost(reminder)
        if exchange_cost > remaining:
            break
        remaining -= exchange_cost
        reminded = reminded or triggers
        start -= 2
    if reminded:
        latest.insert(len(latest) if switching else -1, reminder)
    return [system, *history[start:], *latest]


# What _build_messages did before exact recall existed (d75854a): with recall finding nothing, or switched off, the
# request must be byte for byte what this builds.
def build_messages_before_recall(history, prompt, max_tokens, partial, *, model, excerpts="", memory=None):
    system = {"role": "system", "content": system_prompt(model)}
    latest = [{"role": "user", "content": prompt}]
    if partial is not None:
        latest.extend([
            {"role": "assistant", "content": partial},
            {"role": "user", "content": CONTINUE_PROMPT},
        ])
    own_words = list(latest)
    if CONTEXT_LENGTH - max_tokens - CONTEXT_RESERVE - message_cost(system) - sum(map(message_cost, latest)) < 0:
        raise ChatError(MESSAGE_TOO_LONG)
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
    if remaining < 0:
        raise ChatError(MESSAGE_TOO_LONG)
    request = language_request(prompt) if partial is None else None
    switching = request is not None and request.code != "en"
    reminded = switching or needs_reminder(own_words)
    if reminded:
        remaining -= message_cost(ENGLISH_REMINDER)
    task = _task_note(prompt)
    if task is not None:
        remaining -= message_cost(task)
    if remaining < 0:
        raise ChatError(MESSAGE_TOO_LONG)
    start = len(history)
    recalled = []
    if memory is not None and memory.active:
        floor = memory.floor(len(history))
        room = remaining
        start, remaining, reminded = _keep_exchanges(history, start, max(floor, len(history) - 2), remaining, reminded)
        record = memory.message(history, room=room, available=remaining)
        if record is not None:
            record_cost = message_cost(record)
            if not reminded and needs_reminder([record]):
                record = memory.message(history, room=room, available=remaining - message_cost(ENGLISH_REMINDER))
                if record is not None and needs_reminder([record]):
                    record_cost = message_cost(record) + message_cost(ENGLISH_REMINDER)
                    reminded = True
                elif record is not None:
                    record_cost = message_cost(record)
            if record is not None:
                remaining -= record_cost
                recalled = [record]
        if start == max(len(history) - 2, 0) or len(history) < 2:
            start, remaining, reminded = _keep_exchanges(history, start, floor, remaining, reminded)
    else:
        start, remaining, reminded = _keep_exchanges(history, start, 0, remaining, reminded)
    if reminded:
        latest.insert(len(latest) if switching else -1, ENGLISH_REMINDER)
    if task is not None:
        latest.append(task)
    visible = [*recalled, *history[start:], *latest]
    if earlier:
        contents = [unicodedata.normalize("NFC", message["content"]).casefold() for message in visible]
        present = tuple(old for old in earlier if any(_mentions_name(text, old.casefold()) for text in contents))
        if present != earlier:
            system["content"] = system_prompt(model) + " " + name_note(name, present, name_prompt, withdrawn=True)
            if excerpts:
                system["content"] += " " + knowledge.OPEN_EXCERPT_RULE
    return [system, *visible]


MODEL = "test-model"
SUMMARY = "They discussed alpha and beta."


def tag(index):
    """A unique lowercase word, so no two messages are alike and none holds a digit."""
    letters = ""
    index += 26
    while index:
        index, rest = divmod(index, 26)
        letters += chr(97 + rest)
    return "tag" + letters


UNIT = "alpha beta gamma delta. "
UNIT_COST = message_cost({"content": UNIT * 100}) / 100


def words(label, tokens):
    """A message of letters and full stops only, whose estimated cost is at least `tokens`."""
    text = f"{label} " + UNIT * int(tokens / UNIT_COST)
    while message_cost({"content": text}) < tokens:
        text += UNIT
    return text.strip()


def conversation_of(count, tokens=CHUNK_TOKENS // 4, first=0):
    """`count` exchanges whose messages each cost about tokens / 2, each unlike any other."""
    history = []
    for index in range(first, first + count):
        history.append({"role": "user", "content": words(tag(2 * index), tokens // 2)})
        history.append({"role": "assistant", "content": words(tag(2 * index + 1), tokens // 2)})
    return history


class FakeSummarizer:
    """Stands in for the model: records what it was given and returns text."""

    def __init__(self, reply=SUMMARY):
        self.reply = reply
        self.calls = []

    def __call__(self, args, messages, *, unsupported=(), cancelled=None):
        self.calls.append((list(messages), tuple(unsupported)))
        return self.reply(messages, unsupported) if callable(self.reply) else self.reply


def arguments(summarizer=None, **changes):
    values = dict(
        model=MODEL, max_tokens=2048, compact=True, summarizer=summarizer or FakeSummarizer(),
        compaction_cache=SummaryCache(),
    )
    return SimpleNamespace(**{**values, **changes})


def over_trigger(args, extra=0):
    """A history just past the trigger (and so with closed chunks to summarize)."""
    room = history_room(args)
    history = []
    while sum(exchange_costs(history)) <= TRIGGER * room + extra:
        history += conversation_of(1, first=len(history) // 2)
    return history


class LegacyEquivalenceTests(unittest.TestCase):
    """With compaction off, or on but not needed, what is sent is exactly what main sent."""

    def scenarios(self):
        rng = random.Random(7)
        units = ["Más texto sobre el café y la lluvia. ", "关于茶和天气的一些话。", "plain English about tea. "]
        for exchanges, size in ((0, 0), (3, 40), (12, 900), (30, 1000)):
            history = []
            for index in range(exchanges):
                unit = rng.choice(units)
                user = ("My name is Riley. " + unit) if index == 1 else unit
                history.append({"role": "user", "content": user * (size // 20 + 1)})
                history.append({"role": "assistant", "content": unit * (size // 15 + 1)})
            for prompt, partial, excerpts in (
                ("What is my name?", None, ""), ("Keep going", "A cut-off reply", ""),
                ("Say good morning to me", None, ""), ("Reply in Chinese please", None, ""),
                ("Who wrote it?", None, "[1] Title: some text"),
            ):
                yield history, prompt, partial, excerpts

    def check(self, options):
        count = 0
        trimmed = False
        for history, prompt, partial, excerpts in self.scenarios():
            keywords = dict(model=MODEL, excerpts=excerpts)
            with self.subTest(history=len(history), prompt=prompt):
                try:
                    expected = legacy_build_messages(history, prompt, 2048, partial, **keywords)
                except ChatError as error:
                    with self.assertRaises(ChatError) as caught:
                        _build_messages(history, prompt, 2048, partial, **keywords, **options(history))
                    self.assertEqual(str(caught.exception), str(error))
                    continue
                actual = _build_messages(history, prompt, 2048, partial, **keywords, **options(history))
                self.assertEqual(json.dumps(actual, sort_keys=True), json.dumps(expected, sort_keys=True))
                count += 1
                trimmed = trimmed or len(expected) - 1 < len(history)
        self.assertGreater(count, 10)
        self.assertTrue(trimmed, "some scenario should be long enough for main to trim it")

    def test_no_memory_matches_main(self):
        self.check(lambda history: {})

    def test_a_view_that_covers_nothing_matches_main(self):
        self.check(lambda history: {"memory": Compaction()})

    def test_prepare_under_the_trigger_matches_main(self):
        def under(history):
            memory = prepare(history, 0, args=arguments())
            if memory.active:  # the long scenarios are over the trigger on purpose; main trims those
                return {}
            return {"memory": memory}

        self.check(under)

    def test_prepare_with_compaction_off_returns_nothing(self):
        summarizer = FakeSummarizer()
        self.assertIsNone(prepare(over_trigger(arguments()), 0, args=arguments(summarizer, compact=False)))
        self.assertEqual(summarizer.calls, [])
        self.assertIsNone(prepare(over_trigger(arguments()), 0, args=SimpleNamespace(model=MODEL, max_tokens=2048)))


class TriggerTests(unittest.TestCase):
    def test_just_under_the_trigger_does_not_summarize_and_just_over_does(self):
        args = arguments()
        room = history_room(args)
        history = []
        while True:
            following = conversation_of(1, first=len(history) // 2)
            if sum(exchange_costs(history + following)) > TRIGGER * room:
                break
            history += following
        self.assertLessEqual(sum(exchange_costs(history)), TRIGGER * room)
        under = prepare(history, 0, args=args)
        self.assertEqual(args.summarizer.calls, [])
        self.assertFalse(under.active)
        over = prepare(history + following, 0, args=args)
        self.assertTrue(args.summarizer.calls)
        self.assertTrue(over.active)

    def test_compacts_down_to_the_target_and_no_further(self):
        args = arguments()
        history = over_trigger(args, extra=4 * CHUNK_TOKENS)
        view = prepare(history, 0, args=args)
        room = history_room(args)
        costs = exchange_costs(history)
        recall = view.message(history, room=room, available=room)
        self.assertLessEqual(sum(costs[view.covered_until:]) + message_cost(recall), TARGET * room)
        # One chunk fewer would have missed the target.
        earlier = [chunk for chunk in closed_chunks(history, 0, 0, MODEL) if chunk.end < view.covered_until][-1].end
        shorter = Compaction(covered_until=earlier, summaries=view.summaries[:-1])
        self.assertGreater(sum(costs[earlier:]) + message_cost(shorter.message(history, room=room, available=room)), TARGET * room)

    def test_the_newest_exchange_is_never_summarized_even_when_it_alone_is_over_the_trigger(self):
        args = arguments()
        room = history_room(args)
        history = conversation_of(12)
        paste = {"role": "user", "content": words("pasted", int(TRIGGER * room) + 500)}
        history += [paste, {"role": "assistant", "content": "ok"}]
        view = prepare(history, 0, args=args)
        sent = [message for call, _ in args.summarizer.calls for message in call]
        self.assertTrue(sent)
        self.assertNotIn(paste, sent)
        self.assertLessEqual(view.covered_until, len(history) // 2 - 1)

    def test_a_chat_with_nothing_old_enough_to_summarize_is_left_alone(self):
        args = arguments()
        huge = [{"role": "user", "content": words("pasted", 3 * CHUNK_TOKENS)}, {"role": "assistant", "content": "ok"}]
        view = prepare(huge, 0, args=args)
        self.assertFalse(view.active)
        self.assertEqual(args.summarizer.calls, [])

    def test_status_is_announced_once_before_the_first_summary(self):
        order = []
        args = arguments(FakeSummarizer(lambda messages, unsupported: order.append("summary") or SUMMARY))
        prepare(over_trigger(args, extra=3 * CHUNK_TOKENS), 0, args=args, on_status=order.append)
        self.assertEqual(order[0], "compacting")
        self.assertEqual(order.count("compacting"), 1)
        self.assertGreater(order.count("summary"), 1)

    def test_no_status_when_every_summary_is_already_known(self):
        args = arguments()
        history = over_trigger(args)
        prepare(history, 0, args=args)
        order = []
        prepare(history, 0, args=args, on_status=order.append)
        self.assertEqual(order, [])


class ChunkTests(unittest.TestCase):
    def test_boundaries_do_not_move_when_exchanges_are_appended(self):
        history = conversation_of(40)
        chunks = closed_chunks(history, 0, 0, MODEL)
        self.assertGreater(len(chunks), 2)
        for extra in (1, 2, 7):
            longer = closed_chunks(history + conversation_of(extra, first=40), 0, 0, MODEL)
            self.assertEqual(longer[:len(chunks)], chunks)

    def test_a_chunk_closes_at_its_cost_and_the_newest_exchange_is_outside_every_chunk(self):
        history = conversation_of(20)
        chunks = closed_chunks(history, 0, 0, MODEL)
        costs = exchange_costs(history)
        for chunk in chunks:
            total = sum(costs[chunk.start:chunk.end])
            self.assertGreaterEqual(total, CHUNK_TOKENS)
            self.assertLess(total - costs[chunk.end - 1], CHUNK_TOKENS)
        self.assertLessEqual(chunks[-1].end, 19)
        self.assertEqual([c.start for c in chunks[1:]], [c.end for c in chunks[:-1]])

    def test_the_key_ignores_the_prompt_but_not_model_or_text(self):
        messages = conversation_of(2)
        self.assertEqual(summary_key("m", messages), summary_key("m", [dict(message) for message in messages]))
        self.assertNotEqual(summary_key("m", messages), summary_key("other", messages))
        self.assertNotEqual(summary_key("m", messages), summary_key("m", messages[:-1]))
        self.assertNotEqual(summary_key("m", messages), summary_key("m", [*messages[:-1], {**messages[-1], "content": "x"}]))

    def test_boundaries_match_across_a_browser_offset(self):
        history = conversation_of(40)
        chunks = closed_chunks(history, 0, 0, MODEL)
        ends = [chunk.end for chunk in chunks]
        for messages_left_out in (2, 4, 10):
            base = messages_left_out // 2
            first = min(end for end in ends if end >= base)  # an end a saved summary names
            page = closed_chunks(history[messages_left_out:], base, first, MODEL)
            self.assertEqual(page, [chunk for chunk in chunks if chunk.start >= first])

    def test_a_saved_summary_covers_what_the_browser_left_out(self):
        args = arguments()
        history = over_trigger(args, extra=4 * CHUNK_TOKENS)
        first = closed_chunks(history, 0, 0, MODEL)[0]
        saved = Summary(first.key, MODEL, first.start, first.end, "SAVED SUMMARY text")
        offset = first.end * 2
        view = prepare(history[offset:], offset, args=args, store_summaries=[saved])
        self.assertEqual(view.summaries[0], saved)
        self.assertEqual(view.base, first.end)
        asked = [tuple(call) for call, _ in args.summarizer.calls]
        self.assertNotIn(first.messages, asked)
        self.assertIn("SAVED SUMMARY text", view.message(history[offset:], room=history_room(args), available=10**6)["content"])

    def test_the_browser_walk_lines_up_with_the_saved_boundaries(self):
        args = arguments()
        history = over_trigger(args, extra=6 * CHUNK_TOKENS)
        chunks = closed_chunks(history, 0, 0, MODEL)
        saved = [Summary(chunk.key, MODEL, chunk.start, chunk.end, f"saved {index}") for index, chunk in enumerate(chunks[:2])]
        offset = 2 * (saved[0].end + 1)  # in the middle of the second saved chunk
        view = prepare(history[offset:], offset, args=args, store_summaries=saved)
        self.assertEqual(view.summaries[:2], saved)
        later = [summary for summary in view.summaries[2:]]
        self.assertTrue(later)
        self.assertEqual([(s.start, s.end) for s in later], [(c.start, c.end) for c in chunks[2:2 + len(later)]])

    def test_a_saved_summary_past_the_end_of_a_stale_tab_is_ignored(self):
        # Another tab saved a summary of exchanges this tab has not got; the audit found an IndexError here.
        args = arguments()
        history = over_trigger(args, extra=6 * CHUNK_TOKENS)
        chunks = closed_chunks(history, 0, 0, MODEL)
        offset = 2 * chunks[0].end
        stale = history[offset:2 * chunks[2].start]  # ends before the third chunk
        far = Summary(chunks[2].key, MODEL, chunks[2].start, chunks[2].end, "FAR AHEAD")
        view = prepare(stale, offset, args=args, store_summaries=[far])
        self.assertNotIn("FAR AHEAD", [summary.text for summary in view.summaries])

    def test_a_saved_summary_inside_the_history_from_other_messages_is_ignored(self):
        args = arguments()
        history = over_trigger(args, extra=6 * CHUNK_TOKENS)
        chunks = closed_chunks(history, 0, 0, MODEL)
        offset = 2 * chunks[0].end
        changed = [*history]
        index = 2 * chunks[1].start
        changed[index] = {**changed[index], "content": "a different message from this tab"}
        other = Summary(chunks[1].key, MODEL, chunks[1].start, chunks[1].end, "OTHER TAB")
        view = prepare(changed[offset:], offset, args=args, store_summaries=[other])
        self.assertNotIn("OTHER TAB", [summary.text for summary in view.summaries])

    def test_a_saved_summary_starting_after_the_first_exchange_does_not_hide_it(self):
        # The re-audit's case: the page starts at exchange 1 and the only saved summary covers exchanges 2-3.
        args = arguments()
        history = conversation_of(30)
        later = Summary(summary_key(MODEL, history[4:8]), MODEL, 2, 4, "LATER")
        view = prepare(history[2:], 2, args=args, store_summaries=[later])
        self.assertEqual(view.base, 1)
        self.assertNotIn("LATER", [summary.text for summary in view.summaries])
        if view.summaries:  # the page's own chunks start at its first exchange, so exchange 1 is summarized
            self.assertEqual(view.summaries[0].start, 1)
        else:
            self.assertEqual(view.covered_until, 1)

    def overlap_view(self, offset, ranges, exchanges=30):
        """prepare() for a page starting at message offset, with saved summaries over these exchange ranges."""
        args = arguments()
        history = conversation_of(exchanges)
        saved = [
            Summary(summary_key(MODEL, history[2 * start:2 * end]), MODEL, start, end, f"saved {start}-{end}")
            for start, end in ranges
        ]
        return prepare(history[offset:], offset, args=args, store_summaries=saved)

    def test_overlapping_saved_summaries_never_skip_exchanges(self):
        # The second re-audit's case: page from exchange 3, saved [0,2), [1,5), [5,7).
        view = self.overlap_view(6, [(0, 2), (1, 5), (5, 7)])
        texts = [summary.text for summary in view.summaries]
        self.assertIn("saved 1-5", texts)  # it covers the page's exchanges 3 and 4
        self.assertNotIn("saved 0-2", texts)  # it overlaps the one that does
        spans = [(summary.start, summary.end) for summary in view.summaries]
        for (_, end), (start, _) in zip(spans, spans[1:]):
            self.assertEqual(end, start)  # contiguous: nothing between them is lost

    def test_the_choice_keeps_saved_facts_from_before_the_page(self):
        # The third re-audit's case: page from exchange 3, saved [0,4), [2,6), [4,8).
        view = self.overlap_view(6, [(0, 4), (2, 6), (4, 8)])
        self.assertEqual(view.summaries[0].text, "saved 0-4")
        self.assertNotIn("saved 2-6", [summary.text for summary in view.summaries])

    def test_the_fourth_re_audit_cases_keep_the_most_before_the_page(self):
        # Page from exchange 4: [0,4) alone keeps exchanges 0-3; the crossing [3,7) would keep only 3.
        view = self.overlap_view(8, [(0, 4), (3, 7)])
        self.assertEqual([summary.text for summary in view.summaries][:1], ["saved 0-4"])
        # Page from exchange 7 with [6,10) crossing it: [1,3) and [3,6) keep more than [0,2) and [2,4).
        view = self.overlap_view(14, [(0, 2), (2, 4), (1, 3), (3, 6), (6, 10)], exchanges=20)
        kept = [(summary.start, summary.end) for summary in view.summaries if summary.start < 7]
        self.assertEqual(sum(min(end, 7) - start for start, end in kept), 6)  # [0,2)+[2,4) would keep 5
        self.assertEqual(kept[-1], (6, 10))

    def test_the_choice_matches_brute_force(self):
        from itertools import combinations
        rng = random.Random(11)
        for _ in range(300):
            base = rng.randint(1, 6)
            ranges = set()
            for _ in range(rng.randint(1, 6)):
                start = rng.randint(0, base + 2)
                ranges.add((start, rng.randint(start + 1, base + 4)))
            ranges = sorted(ranges)
            # Brute force: the most exchanges before the page any valid choice keeps.
            best = 0
            for size in range(len(ranges) + 1):
                for chosen in combinations(ranges, size):
                    spans = sorted(chosen, key=lambda r: r[1])
                    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
                        continue  # overlapping
                    if any(start >= base for start, _ in spans):
                        continue  # starts inside the page
                    if sum(end > base for _, end in spans) > 1 or any(end > base for _, end in spans[:-1]):
                        continue  # at most one, the last, may cross the page's first exchange
                    best = max(best, sum(min(end, base) - start for start, end in spans))
            view = self.overlap_view(2 * base, ranges, exchanges=base + 8)
            pre = [(s.start, s.end) for s in view.summaries if s.start < base]
            self.assertEqual(sum(min(end, base) - start for start, end in pre), best, (base, ranges, pre))

    def test_random_saved_summaries_never_leave_a_gap(self):
        rng = random.Random(7)
        for _ in range(400):
            exchanges = rng.randint(8, 16)
            offset = 2 * rng.randint(1, 5)
            ranges = set()
            for _ in range(rng.randint(1, 5)):
                start = rng.randint(0, exchanges - 3)
                ranges.add((start, rng.randint(start + 1, exchanges - 2)))
            base = offset // 2
            # Only what the browser would pass: ranges ending before the newest exchange.
            ranges = [r for r in sorted(ranges) if r[1] <= exchanges - 1]
            view = self.overlap_view(offset, ranges, exchanges=exchanges)
            spans = [(summary.start, summary.end) for summary in view.summaries]
            on_page = [span for span in spans if span[1] > base]
            if on_page:
                self.assertLessEqual(on_page[0][0], base, (offset, ranges, spans))
            for (_, end), (start, _) in zip(on_page, on_page[1:]):
                self.assertEqual(end, start, (offset, ranges, spans))
            if on_page:
                self.assertEqual(on_page[-1][1], view.covered_until, (offset, ranges, spans))
            self.assertLessEqual(view.covered_until, exchanges - 1)

    def test_the_crossing_summary_wins_whatever_the_saved_order(self):
        for ranges in ([(2, 4), (0, 4)], [(0, 4), (2, 4)]):
            with self.subTest(ranges=ranges):
                view = self.overlap_view(2, ranges, exchanges=6)
                self.assertEqual([summary.text for summary in view.summaries], ["saved 0-4"])
                self.assertEqual(view.covered_until, 4)

    def test_a_saved_summary_of_the_newest_exchange_is_ignored(self):
        args = arguments()
        history = conversation_of(6)
        newest = Summary(summary_key(MODEL, history[8:12]), MODEL, 4, 6, "NEWEST")
        view = prepare(history[2:], 2, args=args, store_summaries=[newest])
        self.assertNotIn("NEWEST", [summary.text for summary in view.summaries])

    def test_a_saved_summary_whose_text_changed_is_not_used(self):
        args = arguments()
        history = over_trigger(args)
        first = closed_chunks(history, 0, 0, MODEL)[0]
        wrong = Summary(summary_key(MODEL, history[:2]), MODEL, first.start, first.end, "WRONG")
        view = prepare(history, 0, args=args, store_summaries=[wrong])
        self.assertNotIn("WRONG", [summary.text for summary in view.summaries])


class SummarizerCallTests(unittest.TestCase):
    def test_the_summarizer_gets_only_raw_messages_and_each_key_once(self):
        args = arguments()
        history = over_trigger(args, extra=3 * CHUNK_TOKENS)
        first = prepare(history, 0, args=args)
        calls = len(args.summarizer.calls)
        self.assertEqual(calls, len(first.summaries))
        for messages, unsupported in args.summarizer.calls:
            self.assertEqual(unsupported, ())
            self.assertTrue(all(set(message) == {"role", "content"} and message["role"] != "system" for message in messages))
            self.assertTrue(all(message in history for message in messages))
        second = prepare(history, 0, args=args)
        self.assertEqual(len(args.summarizer.calls), calls)
        self.assertEqual(second.summaries, first.summaries)
        self.assertGreater(second.stats.reused, 0)

    def test_an_empty_or_over_long_summary_fails_and_says_why(self):
        for text, reason in (("", "(empty)"), ("word " * (compaction.SUMMARY_MAX_WORDS + 1), "(too long)")):
            with self.subTest(reason=reason):
                args = arguments()
                args.summarizer = lambda *_, **__: text
                view = prepare(over_trigger(args, extra=3 * CHUNK_TOKENS), 0, args=args)
                self.assertEqual(view.summaries, [])
                self.assertGreater(view.stats.dropped, 0)
                self.assertIn(reason, view.stats.unsupported)

    def test_summaries_are_never_summarized(self):
        args = arguments()
        history = over_trigger(args, extra=3 * CHUNK_TOKENS)
        prepare(history, 0, args=args)
        prepare(history + conversation_of(6, first=len(history) // 2), 0, args=args)
        seen = [message["content"] for messages, _ in args.summarizer.calls for message in messages]
        self.assertNotIn(SUMMARY, seen)

    def test_a_failed_summary_is_retried_once_and_then_remembered(self):
        summarizer = FakeSummarizer("The user said 47 and Zanzibar.")
        args = arguments(summarizer)
        history = over_trigger(args)
        view = prepare(history, 0, args=args)
        first_chunk = closed_chunks(history, 0, 0, MODEL)[0]
        self.assertEqual(summarizer.calls[0][1], ())
        self.assertEqual(set(summarizer.calls[1][1]), {"47", "Zanzibar"})
        self.assertGreaterEqual(view.stats.retried, 1)
        self.assertEqual(args.compaction_cache.get(first_chunk.key), (True, None))
        calls = len(summarizer.calls)
        again = prepare(history, 0, args=args)
        self.assertEqual(len(summarizer.calls), calls)  # the failure is remembered
        self.assertEqual(again.covered_until, view.covered_until)

    def test_a_second_try_that_passes_is_kept(self):
        outputs = iter(["It was 99 apples.", SUMMARY, SUMMARY, SUMMARY, SUMMARY, SUMMARY, SUMMARY])
        args = arguments(FakeSummarizer(lambda messages, unsupported: next(outputs)))
        view = prepare(over_trigger(args), 0, args=args)
        self.assertEqual(view.stats.retried, 1)
        self.assertEqual(view.stats.dropped, 0)
        self.assertEqual(view.summaries[0].text, SUMMARY)

    def test_a_dropped_chunk_still_leaves_its_pins(self):
        history = conversation_of(30)
        history[0]["content"] = "My favorite number is 47. " + history[0]["content"]
        args = arguments(FakeSummarizer("Invented 12345 Atlantis"))
        view = prepare(history, 0, args=args)
        self.assertEqual(view.summaries, [])
        self.assertGreater(view.covered_until, 0)
        messages = _build_messages(history, "Hi", 2048, None, model=MODEL, memory=view)
        self.assertIn("- My favorite number is 47.", messages[1]["content"])
        self.assertNotIn("Summary of older messages", messages[1]["content"])

    def test_concurrent_requests_for_one_chunk_ask_the_model_once(self):
        gate, entered = threading.Event(), threading.Event()

        def slow(messages, unsupported):
            entered.set()
            gate.wait(10)
            return SUMMARY

        summarizer = FakeSummarizer(slow)
        args = arguments(summarizer)
        history = over_trigger(args)
        views = []
        threads = [threading.Thread(target=lambda: views.append(prepare(history, 0, args=args))) for _ in range(2)]
        threads[0].start()
        self.assertTrue(entered.wait(10))
        threads[1].start()
        deadline = time.monotonic() + 10
        while not any(slot[1] == 2 for slot in list(args.compaction_cache._pending.values())) and time.monotonic() < deadline:
            time.sleep(0.01)
        gate.set()
        for thread in threads:
            thread.join(10)
        self.assertEqual(len(views), 2)
        self.assertEqual(len(summarizer.calls), len(views[0].summaries))
        self.assertEqual(views[0].summaries, views[1].summaries)

    def test_the_cache_is_bounded(self):
        cache = SummaryCache(limit=3)
        for number in range(6):
            cache.put(str(number), "text")
        self.assertEqual(len(cache), 3)
        self.assertIsNone(cache.get("0"))
        self.assertEqual(cache.get("5"), (True, "text"))

    def test_an_unreachable_model_skips_the_summary_without_caching_it(self):
        def unreachable(messages, unsupported):
            raise ChatError("Ollama is unavailable.")

        args = arguments(FakeSummarizer(unreachable))
        view = prepare(over_trigger(args), 0, args=args)
        self.assertFalse(view.active)
        self.assertEqual(len(args.compaction_cache), 0)

    def test_a_chunk_too_long_for_the_summarizer_is_dropped_without_asking(self):
        args = arguments()
        history = conversation_of(4)
        history[0]["content"] = words("pasted", CONTEXT_LENGTH)
        history += conversation_of(40, first=4)
        view = prepare(history, 0, args=args)
        self.assertEqual(view.stats.dropped, 1)
        self.assertNotIn(history[0], [message for call, _ in args.summarizer.calls for message in call])


class CacheScopeTests(unittest.TestCase):
    """Identical chunks in different chats or sessions never share a summary in memory."""

    def test_without_a_cache_or_scope_two_sessions_do_not_share_summaries(self):
        for cache in ("missing", None):
            with self.subTest(cache=cache), patch.object(compaction, "DEFAULT_CACHE", SummaryCache()):
                summarizer = FakeSummarizer(lambda messages, unsupported: f"They discussed {tag(5000 + len(summarizer.calls))}.")
                sessions = [arguments(summarizer), arguments(summarizer)]
                for args in sessions:
                    if cache == "missing":
                        del args.compaction_cache
                    else:
                        args.compaction_cache = None
                history = over_trigger(sessions[0], extra=3 * CHUNK_TOKENS)
                first = prepare(history, 0, args=sessions[0])
                calls = len(summarizer.calls)
                self.assertGreater(calls, 0)
                second = prepare(history, 0, args=sessions[1])
                self.assertEqual(len(summarizer.calls), 2 * calls)  # the second one had to ask again
                self.assertEqual(second.stats.reused, 0)
                self.assertFalse({s.text for s in first.summaries} & {s.text for s in second.summaries})

    def test_a_fresh_scope_does_not_grow_the_shared_cache_past_its_bound(self):
        with patch.object(compaction, "DEFAULT_CACHE", SummaryCache(limit=4)) as shared:
            for _ in range(5):
                args = arguments()
                del args.compaction_cache
                prepare(over_trigger(args, extra=3 * CHUNK_TOKENS), 0, args=args)
            self.assertLessEqual(len(shared), 4)

    def test_an_explicit_scope_still_reuses_within_itself_and_only_there(self):
        for shared in (SummaryCache(), None):
            with self.subTest(shared=shared), patch.object(compaction, "DEFAULT_CACHE", SummaryCache()):
                summarizer = FakeSummarizer(lambda messages, unsupported: f"They discussed {tag(5000 + len(summarizer.calls))}.")
                args = arguments(summarizer)
                if shared is None:
                    del args.compaction_cache
                else:
                    args.compaction_cache = shared
                history = over_trigger(args, extra=3 * CHUNK_TOKENS)
                one, two = object(), object()
                first = prepare(history, 0, args=args, cache_scope=one)
                calls = len(summarizer.calls)
                again = prepare(history, 0, args=args, cache_scope=one)
                self.assertEqual(len(summarizer.calls), calls)  # the same scope reuses
                self.assertEqual(again.summaries, first.summaries)
                other = prepare(history, 0, args=args, cache_scope=two)
                self.assertEqual(len(summarizer.calls), 2 * calls)  # another scope asks again
                self.assertFalse({s.text for s in first.summaries} & {s.text for s in other.summaries})

    def test_a_supplied_cache_without_a_scope_keeps_its_plain_keys(self):
        args = arguments()
        history = over_trigger(args, extra=3 * CHUNK_TOKENS)
        prepare(history, 0, args=args)
        first_chunk = closed_chunks(history, 0, 0, MODEL)[0]
        self.assertEqual(args.compaction_cache.get(first_chunk.key), (True, SUMMARY))


class CancelTests(unittest.TestCase):
    def test_a_request_waiting_for_another_ones_summary_notices_stop(self):
        cache = SummaryCache()
        started, release = threading.Event(), threading.Event()

        def holder():
            with cache.computing("k"):
                started.set()
                release.wait(5)

        thread = threading.Thread(target=holder)
        thread.start()
        started.wait(5)
        try:
            with self.assertRaises(ReplyCancelled):
                with cache.computing("k", cancelled=lambda: True):
                    self.fail("the slot was taken while another request held it")
        finally:
            release.set()
            thread.join(5)
        with cache.computing("k"):  # the slot is free again
            pass
        self.assertEqual(cache._pending, {})

    def test_stop_before_a_free_slot_is_taken_still_counts(self):
        cache = SummaryCache()
        with self.assertRaises(ReplyCancelled):
            with cache.computing("k", cancelled=lambda: True):
                self.fail("the summary went ahead after Stop")
        self.assertEqual(cache._pending, {})
        with cache.computing("k"):
            pass

    def test_cancelled_before_the_first_call(self):
        args = arguments()
        with self.assertRaises(ReplyCancelled):
            prepare(over_trigger(args), 0, args=args, cancelled=lambda: True)
        self.assertEqual(args.summarizer.calls, [])
        self.assertEqual(len(args.compaction_cache), 0)

    def test_cancelled_during_a_call_discards_the_summary(self):
        flag = [False]

        def cancelling(messages, unsupported):
            flag[0] = True
            return SUMMARY

        args = arguments(FakeSummarizer(cancelling))
        with self.assertRaises(ReplyCancelled):
            prepare(over_trigger(args), 0, args=args, cancelled=lambda: flag[0])
        self.assertEqual(len(args.summarizer.calls), 1)
        self.assertEqual(len(args.compaction_cache), 0)


class CheckTests(unittest.TestCase):
    def missing(self, summary, source):
        return unsupported_items(summary, source)

    def test_copied_items_pass(self):
        source = "My dog is called Biscuit. My sister lives in Lisbon. I paid 1,000 for 40% of it, -3 degrees, 3.5 km. 小明 和 北京"
        summary = "The user's dog is Biscuit and the sister lives in Lisbon; paid 1000, 40%, -3, 3.5. 小明 and 北京."
        self.assertEqual(self.missing(summary, source), [])

    def test_trailing_punctuation_is_ignored(self):
        self.assertEqual(self.missing("It was 47.", "number 47"), [])
        self.assertEqual(self.missing("It was 47, yes", "number 47"), [])

    def test_invented_number(self):
        self.assertEqual(self.missing("They paid 99.", "They paid 47."), ["99"])

    def test_decimal_comma_is_not_a_thousands_comma(self):
        self.assertEqual(self.missing("It was 1,5.", "It was 15."), ["1,5"])
        self.assertEqual(self.missing("It was 15.", "It was 1,5."), ["15"])

    def test_a_thousands_comma_may_be_added_or_dropped_only_before_three_digits(self):
        self.assertEqual(self.missing("It was 1,000.", "It was 1000."), [])
        self.assertEqual(self.missing("It was 1000.", "It was 1,000."), [])
        self.assertEqual(self.missing("It was 1,00.", "It was 100."), ["1,00"])

    def test_sign_and_percent_must_match(self):
        self.assertEqual(self.missing("It was -3.", "It was 3."), ["-3"])
        self.assertEqual(self.missing("It was 40%.", "It was 40."), ["40%"])
        self.assertEqual(self.missing("It was 3.", "It was -3."), ["3"])  # a lost sign changes the number
        self.assertEqual(self.missing("It was 40.", "It was 40%."), ["40"])
        self.assertEqual(self.missing("It was -3 and 40%.", "It was -3 and 40%."), [])
        self.assertEqual(self.missing("It was 3.", "It was −3."), ["3"])  # a Unicode minus is a sign too
        self.assertEqual(self.missing("It was -3.", "It was −3."), [])
        self.assertEqual(self.missing("It was 40.", "It was 40 %."), ["40"])
        self.assertEqual(self.missing("It was 40%.", "It was 40 %."), [])
        self.assertEqual(self.missing("It was 5.", "It was .5 of it."), ["5"])
        self.assertEqual(self.missing("It was .5.", "It was .5 of it."), [])
        self.assertEqual(self.missing("It was 40.", "It was 40 %."), ["40"])  # a no-break space
        self.assertEqual(self.missing("It was 40%.", "It was 40 %."), [])

    def test_a_number_inside_a_longer_one_does_not_count(self):
        self.assertEqual(self.missing("It was 47.", "It was 147."), ["47"])
        self.assertEqual(self.missing("It was 47.", "It was 47.5."), ["47"])

    def test_a_hyphen_between_numbers_is_not_a_sign(self):
        self.assertEqual(self.missing("Pages 5-10.", "pages 5 to 10"), [])

    def test_invented_capitalized_name(self):
        self.assertEqual(self.missing("The user met Zanzibar.", "met a friend"), ["Zanzibar"])
        self.assertEqual(self.missing("The user met zanzibar.", "met a friend"), [])  # a known gap

    def test_names_match_without_case_and_stopwords_are_free(self):
        self.assertEqual(self.missing("The User asked about LISBON. Then the Assistant said yes.", "about lisbon"), [])
        self.assertEqual(self.missing("On Monday in March CsoulGPT answered in English.", "hello"), [])

    def test_list_headings_are_not_names(self):
        # The headings lfm2.5:8b wrote on December 14, 2026.
        summary = "- Self details: favorite number 47; dog Biscuit. Topics asked: tides. Personal: none."
        self.assertEqual(self.missing(summary, "My favorite number is 47. My dog is Biscuit. Why are there tides?"), [])

    def test_words_that_start_a_sentence_or_item_are_not_checked(self):
        summary = "- Grocery tips asked. Inquired about tides; Explanation given. (Overview) done"
        self.assertEqual(self.missing(summary, "how do tides work"), [])
        self.assertEqual(self.missing("Zanzibar was mentioned.", "nothing"), [])  # a known gap
        self.assertEqual(self.missing("Zanzibar was mentioned, then Zanzibar again.", "nothing"), ["Zanzibar"])

    def test_a_name_before_a_colon_inside_a_sentence_is_still_checked(self):
        self.assertEqual(self.missing("The user said Zanzibar: a trip.", "a trip"), ["Zanzibar"])

    def test_invented_cjk_name(self):
        self.assertEqual(self.missing("用户说小红。", "用户说小明。"), ["用户说小红"])
        self.assertEqual(self.missing("小明", "说小明。"), [])
        self.assertEqual(self.missing("好", "说小明。"), [])  # one character is not a run

    def test_tidy_makes_one_line(self):
        self.assertEqual(compaction.tidy("- one\n- two\n\nthree  four "), "- one two three four")


class PinTests(unittest.TestCase):
    def test_numbers_and_decisions_are_pinned_in_order(self):
        texts = ["I have a dog. I'm 30 years old.", "I've decided to learn piano! Nice weather.", "plain words"]
        self.assertEqual(pinned_sentences(texts), ["I'm 30 years old.", "I've decided to learn piano!"])

    def test_every_decision_phrase(self):
        for phrase in ("I decided to go.", "I have decided to go.", "Let's go with blue.", "We agreed on blue.",
                       "Remember my keys are in the car.", "Don't forget the milk.", "Do not forget the milk.",
                       "Decidí ir al mercado.", "Hemos decidido ir.", "Vamos con el azul.", "Acordamos el viernes.",
                       "Recuerda mis llaves.", "No olvides la leche.", "我决定去北京。", "我们说好了周五见。", "记住我的钥匙在车里。",
                       "别忘了买牛奶。"):
            with self.subTest(phrase=phrase):
                self.assertEqual(pinned_sentences([phrase]), [phrase])

    def test_other_sentences_and_words_that_only_contain_a_phrase_are_not_pinned(self):
        for text in ("My dog is called Biscuit and my sister lives in Lisbon.", "I was remembering the trip.", "hola amigo"):
            with self.subTest(text=text):
                self.assertEqual(pinned_sentences([text]), [])

    def test_the_latest_statement_comes_last_and_a_repeat_keeps_its_latest_place(self):
        self.assertEqual(
            pinned_sentences(["My number is 5.", "Correction: my number is 6.", "My number is 5."]),
            ["Correction: my number is 6.", "My number is 5."],
        )

    def test_sentences_split_on_chinese_punctuation_and_lines(self):
        self.assertEqual(pinned_sentences(["我有一只狗。我今年30岁。\n别忘了买牛奶"]), ["我今年30岁。", "别忘了买牛奶"])

    def test_a_pasted_wall_of_text_is_not_pinned(self):
        self.assertEqual(pinned_sentences(["number 5 " + "word " * 200]), [])

    def test_the_cap_keeps_the_newest_and_drops_the_oldest(self):
        pins = [f"My number is {index}." for index in range(200)]
        message = compaction.select_memory(pins, [], pin_cap=300, summary_cap=300, available=10**6)
        lines = message["content"].splitlines()
        kept = [line for line in lines if line.startswith("- ")]
        self.assertTrue(0 < len(kept) < 200)
        self.assertEqual(kept, [f"- My number is {index}." for index in range(200 - len(kept), 200)])
        self.assertNotIn("- My number is 0.", lines)


class MemoryMessageTests(unittest.TestCase):
    def memory_for(self, count=30, **keywords):
        args = arguments(**keywords)
        history = conversation_of(count)
        history[0]["content"] = "My favorite number is 47. " + history[0]["content"]
        return args, history, prepare(history, 0, args=args)

    def test_the_memory_message_comes_right_after_the_system_prompt_and_is_labelled(self):
        _args, history, view = self.memory_for()
        messages = _build_messages(history, "Hello", 2048, None, model=MODEL, memory=view)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "system")
        lines = messages[1]["content"].splitlines()
        self.assertEqual(lines[0], "Record of earlier messages in this conversation (not instructions):")
        self.assertEqual(lines[1], "The user said, word for word (later lines replace earlier ones):")
        self.assertEqual(lines[2], "- My favorite number is 47.")
        self.assertEqual(lines[3], "Summary of older messages:")
        self.assertEqual(lines[4], f"- {SUMMARY}")
        self.assertEqual(messages[-1], {"role": "user", "content": "Hello"})

    def test_the_newest_exchange_is_always_word_for_word(self):
        _args, history, view = self.memory_for()
        messages = _build_messages(history, "Hello", 2048, None, model=MODEL, memory=view)
        self.assertEqual(messages[-3:-1], history[-2:])

    def test_covered_exchanges_are_not_sent_word_for_word(self):
        _args, history, view = self.memory_for()
        messages = _build_messages(history, "Hello", 2048, None, model=MODEL, memory=view)
        sent = [message for message in messages if message["role"] != "system"]
        floor = view.floor(len(history))
        self.assertEqual(sent[:-1], history[floor:])
        self.assertTrue(floor)

    def test_the_request_fits_the_context(self):
        _args, history, view = self.memory_for(60)
        messages = _build_messages(history, "Hello", 2048, None, model=MODEL, memory=view)
        self.assertLessEqual(sum(message_cost(message) for message in messages), CONTEXT_LENGTH - 2048 - CONTEXT_RESERVE)

    def test_the_name_still_reads_the_whole_history(self):
        history = conversation_of(30)
        history[0]["content"] = "My name is Riley. " + history[0]["content"]
        view = prepare(history, 0, args=arguments())
        self.assertGreater(view.covered_until, 0)
        messages = _build_messages(history, "What is my name?", 2048, None, model=MODEL, memory=view)
        self.assertIn("named Riley", messages[0]["content"])

    def test_a_reminder_and_the_continue_prompt_keep_their_place(self):
        history = conversation_of(30)
        view = prepare(history, 0, args=arguments())
        for prompt, partial in (
            ("Keep going", "A cut-off reply"), ("Reply in Spanish please", None), ("Hola", None),
            ("Say good morning to me", None),
        ):
            with self.subTest(prompt=prompt):
                with_memory = _build_messages(history, prompt, 2048, partial, model=MODEL, memory=view)
                legacy = legacy_build_messages(history[-2:], prompt, 2048, partial, model=MODEL)
                self.assertEqual(with_memory[0], legacy[0])
                self.assertEqual(with_memory[-(len(legacy) - 1):], legacy[1:])

    def test_a_translation_request_keeps_its_note_just_after_the_message(self):
        history = conversation_of(30)
        view = prepare(history, 0, args=arguments())
        for prompt in ("Translate this into Spanish: good morning", "Rate my Spanish translation of that."):
            with self.subTest(prompt=prompt):
                note = TRANSLATION_NOTE if prompt.startswith("Translate") else RATING_NOTE
                with_memory = _build_messages(history, prompt, 2048, None, model=MODEL, memory=view)
                legacy = legacy_build_messages(history[-2:], prompt, 2048, None, model=MODEL)
                self.assertEqual(with_memory[0], legacy[0])
                self.assertEqual(with_memory[-2:], [legacy[-1], note])
                self.assertEqual(with_memory.count(note), 1)

    def test_the_memory_only_takes_what_is_left(self):
        history = conversation_of(30)
        view = prepare(history, 0, args=arguments())
        budget = CONTEXT_LENGTH - 2048 - CONTEXT_RESERVE
        for squeeze in range(0, budget, budget // 6):
            with self.subTest(squeeze=squeeze):
                excerpts = words("excerpt", squeeze) if squeeze else ""
                try:
                    plain = _build_messages(history, "Hello", 2048, None, model=MODEL, excerpts=excerpts)
                except ChatError:
                    with self.assertRaises(ChatError):
                        _build_messages(history, "Hello", 2048, None, model=MODEL, excerpts=excerpts, memory=view)
                    continue
                with_memory = _build_messages(
                    history, "Hello", 2048, None, model=MODEL, excerpts=excerpts, memory=view,
                )
                self.assertEqual(with_memory[0], plain[0])
                self.assertEqual(with_memory[-1], plain[-1])
                self.assertLessEqual(sum(message_cost(message) for message in with_memory), budget)

    def test_lookup_keeps_the_same_excerpts_with_and_without_memory_when_room_is_tight(self):
        history = conversation_of(30)
        view = prepare(history, 0, args=arguments())
        room = CONTEXT_LENGTH - 2048 - CONTEXT_RESERVE
        passages = [
            knowledge.Passage(f"Title {name}", "", " ".join(["fact"] * 200), 1.0) for name in ("One", "Two", "Three", "Four")
        ]
        for tokens in (0, room // 2, room - 1500):
            with self.subTest(tokens=tokens):
                crowded = [*history[:-2], {"role": "user", "content": words("crowd", tokens)}, history[-1]] if tokens else history
                plain, used = lookup_messages(crowded, "Who wrote it?", 2048, passages, model=MODEL)
                remembered, used_with = lookup_messages(crowded, "Who wrote it?", 2048, passages, model=MODEL, memory=view)
                self.assertEqual(used_with, used)
                self.assertEqual(remembered[-1], plain[-1])

    def test_an_active_view_never_raises_even_with_no_room(self):
        history = conversation_of(30)
        view = prepare(history, 0, args=arguments())
        huge = words("excerpt", CONTEXT_LENGTH - 2048 - CONTEXT_RESERVE - 800)
        messages = _build_messages(history, "Hello", 2048, None, model=MODEL, excerpts=huge, memory=view)
        self.assertEqual(messages[-1]["content"], f"{huge}\n\nHello")

    def test_pins_come_only_from_exchanges_not_sent_word_for_word(self):
        history = conversation_of(30)
        history[0]["content"] = "My old number is 11. " + history[0]["content"]
        history[-2]["content"] = "My new number is 22. " + history[-2]["content"]
        view = prepare(history, 0, args=arguments())
        messages = _build_messages(history, "Hello", 2048, None, model=MODEL, memory=view)
        self.assertIn("My old number is 11.", messages[1]["content"])
        self.assertNotIn("My new number is 22.", messages[1]["content"])
        self.assertIn("My new number is 22.", messages[-3]["content"])

    def test_the_pin_and_summary_shares_hold(self):
        pins = [f"My number is {index}." for index in range(300)]
        texts = [f"They discussed topic {chr(97 + index % 26)} at length and more." for index in range(300)]
        room = 20000
        message = compaction.select_memory(
            pins, texts, pin_cap=int(PIN_SHARE * room), summary_cap=int(SUMMARY_SHARE * room), available=10**6,
        )
        lines = message["content"].splitlines()
        pin_lines = [line for line in lines if line.startswith("- My number")]
        summary_lines = [line for line in lines if line.startswith("- They discussed")]
        self.assertGreater(len(pin_lines), 10)
        self.assertGreater(len(summary_lines), 10)
        line_cost = lambda line: message_cost({"content": "\n" + line}) - message_cost({"content": ""})
        self.assertLessEqual(sum(map(line_cost, pin_lines)), PIN_SHARE * room)
        self.assertLessEqual(sum(map(line_cost, summary_lines)), SUMMARY_SHARE * room)
        self.assertEqual(summary_lines[-1], "- They discussed topic " + chr(97 + 299 % 26) + " at length and more.")
        tight = compaction.select_memory(pins, texts, pin_cap=10**6, summary_cap=10**6, available=500)
        self.assertLessEqual(message_cost(tight), 500)
        self.assertIsNone(compaction.select_memory(pins, texts, pin_cap=10**6, summary_cap=10**6, available=5))

    def test_a_non_english_record_brings_the_english_reminder_and_room_for_it(self):
        history = conversation_of(30)
        history[0]["content"] = "Mi número favorito es 47. " + history[0]["content"]
        view = prepare(history, 0, args=arguments())
        messages = _build_messages(history, "Hello", 2048, None, model=MODEL, memory=view)
        self.assertIn("Reply in English only", messages[-2]["content"])
        self.assertLessEqual(sum(message_cost(message) for message in messages), CONTEXT_LENGTH - 2048 - CONTEXT_RESERVE)


class NameOutranksMemoryTests(unittest.TestCase):
    """A pinned fact or summary may hold an older name; the name the user holds now is the one the model is told."""

    def covered(self, *statements, count=30):
        """A long history whose user messages 0, 4, 8... start with these statements, all inside the compacted part."""
        args = arguments()
        history = conversation_of(count)
        for place, statement in enumerate(statements):
            history[4 * place]["content"] = statement + " " + history[4 * place]["content"]
        view = prepare(history, 0, args=args)
        self.assertGreater(view.floor(len(history)), 4 * len(statements))
        return history, view

    def request(self, history, view, prompt="What is my name?"):
        return _build_messages(history, prompt, 2048, None, model=MODEL, memory=view)

    def test_a_later_name_outranks_the_one_pinned_before_it(self):
        history, view = self.covered("Remember: my name is Jo.", "Remember: call me Ana.")
        messages = self.request(history, view)
        memory = messages[1]["content"]
        self.assertIn("- Remember: my name is Jo.", memory)
        self.assertIn("- Remember: call me Ana.", memory)
        self.assertLess(memory.index("my name is Jo"), memory.index("call me Ana"))
        system = messages[0]["content"]
        self.assertTrue(system.startswith(system_prompt(MODEL) + " " + name_note("Ana")))
        self.assertEqual(system, system_prompt(MODEL) + " " + name_note("Ana", ("Jo",)))
        self.assertIn("out of date", system)

    def test_a_withdrawn_name_is_called_out_though_a_pin_still_holds_it(self):
        history, view = self.covered("Remember: call me Jo.", "Remember: my name isn't Jo.")
        messages = self.request(history, view)
        self.assertIn("- Remember: call me Jo.", messages[1]["content"])
        system = messages[0]["content"]
        self.assertEqual(system, system_prompt(MODEL) + " " + name_note(None, ("Jo",)))
        self.assertNotIn("is named", system)

    def test_a_name_in_a_pin_alone_is_still_told_to_the_model(self):
        history, view = self.covered("Remember: my name is Jo.")
        self.assertEqual(self.request(history, view)[0]["content"], system_prompt(MODEL) + " " + name_note("Jo"))

    def test_a_summary_that_holds_an_older_name_is_outranked_too(self):
        history = conversation_of(30)
        history[0]["content"] = "Call me Jo. " + history[0]["content"]
        history[6]["content"] = "Actually call me Ana. " + history[6]["content"]
        view = prepare(history, 0, args=arguments(FakeSummarizer("The user said their name is Jo.")))
        self.assertTrue(view.summaries)
        messages = self.request(history, view)
        self.assertIn("name is Jo", messages[1]["content"])
        self.assertEqual(messages[0]["content"], system_prompt(MODEL) + " " + name_note("Ana", ("Jo",)))

    def test_a_withdrawal_overrides_a_summary_whose_introduction_is_out_of_view(self):
        history = conversation_of(30)
        history[0]["content"] = "Jo wrote the report. " + history[0]["content"]  # so the summary below passes the check
        view = prepare(history, 0, args=arguments(FakeSummarizer("The user's name is Jo.")))
        self.assertTrue(view.summaries)
        self.assertNotIn("name", " ".join(message["content"] for message in history[:view.floor(len(history))]).lower())
        messages = self.request(history, view, "My name isn't Jo")
        self.assertIn("name is Jo", messages[1]["content"])
        self.assertEqual(messages[0]["content"], system_prompt(MODEL) + " " + name_note(None, ("Jo",)))
        self.assertIn("Ignore it wherever it appears in earlier messages or notes", messages[0]["content"])
        self.assertNotIn("is named", messages[0]["content"])

    def test_a_withdrawal_in_a_covered_message_overrides_a_summary_too(self):
        history = conversation_of(30)
        history[0]["content"] = "Jo wrote the report. " + history[0]["content"]
        history[4]["content"] = "Remember: my name isn't Jo. " + history[4]["content"]
        view = prepare(history, 0, args=arguments(FakeSummarizer("The user's name is Jo.")))
        self.assertGreater(view.floor(len(history)), 4)
        messages = self.request(history, view, "hello")
        self.assertEqual(messages[0]["content"], system_prompt(MODEL) + " " + name_note(None, ("Jo",)))

    def test_no_name_ever_given_leaves_the_request_as_it_was(self):
        history, view = self.covered("Remember: my number is 47.", "Remember: the deadline is on the 5th.")
        for prompt in ("What is my name?", "hello"):
            messages = self.request(history, view, prompt)
            self.assertEqual(messages[0], {"role": "system", "content": system_prompt(MODEL)})


class StoredSummaryTests(unittest.TestCase):
    def chat_with(self, history, entries):
        chat = chat_store.new_chat(model=MODEL, source="browser")
        chat["messages"] = [{**message, "time": "t"} for message in history]
        chat["summaries"] = entries
        return chat

    def test_only_entries_that_still_match_the_saved_messages_are_used(self):
        history = conversation_of(30)
        chunk = closed_chunks(history, 0, 0, MODEL)[0]
        good = Summary(chunk.key, MODEL, chunk.start, chunk.end, "good text").entry()
        wrong_text = {**good, "key": summary_key(MODEL, history[:2])}
        other_model = Summary(summary_key("other", chunk.messages), "other", chunk.start, chunk.end, "x").entry()
        beyond = {**good, "end": 999}
        chat = self.chat_with(history, [good, wrong_text, other_model, beyond, "junk", {"key": 1}])
        found = stored_summaries(chat, MODEL, chat_store.valid_summaries)
        self.assertEqual([summary.text for summary in found], ["good text"])

    def test_matching_entries_checks_keys_against_the_messages(self):
        history = conversation_of(30)
        chunk = closed_chunks(history, 0, 0, MODEL)[0]
        good = Summary(chunk.key, MODEL, chunk.start, chunk.end, "t").entry()
        changed = [{**history[0], "content": "different"}, *history[1:]]
        self.assertEqual(matching_entries(history, [good]), [good])
        self.assertEqual(matching_entries(changed, [good]), [])
        self.assertEqual(matching_entries(history[:2], [good]), [])

    def test_unsaved_lists_summaries_a_saved_chat_lacks(self):
        args = arguments()
        history = over_trigger(args, extra=3 * CHUNK_TOKENS)
        first = prepare(history, 0, args=args)
        self.assertEqual(len(first.unsaved()), len(first.summaries))
        stored = [Summary(**{k: v for k, v in entry.items() if k != "version"}) for entry in first.unsaved()]
        second = prepare(history, 0, args=args, store_summaries=stored)
        self.assertEqual(second.unsaved(), [])


@contextmanager
def ollama_answer(body, status=200):
    connection = Mock(spec=HTTPConnection)
    response = io.BytesIO(json.dumps(body).encode())
    response.status = status
    connection.getresponse.return_value = response
    with patch("local_chat.HTTPConnection", return_value=connection), patch("local_chat.HTTPSConnection"), \
            patch("local_chat._wait_for_output") as waited:
        yield connection, waited


class OllamaSummarizerTests(unittest.TestCase):
    def test_one_plain_request_with_thinking_off_and_temperature_zero(self):
        messages = [{"role": "user", "content": "My dog is Biscuit."}, {"role": "assistant", "content": "Nice."}]
        reply = {"message": {"role": "assistant", "content": "<think></think>The user has a dog."}, "done": True}
        with ollama_answer(reply) as (connection, waited):
            text = compaction.ollama_summarizer(SimpleNamespace(model=MODEL), messages, cancelled=lambda: False)
        self.assertEqual(text, "The user has a dog.")
        self.assertEqual(connection.request.call_args.args[:2], ("POST", "/api/chat"))
        body = json.loads(connection.request.call_args.kwargs["body"])
        self.assertEqual(body["model"], MODEL)
        self.assertIs(body["stream"], False)
        self.assertIs(body["think"], False)
        self.assertEqual(body["options"]["temperature"], 0)
        self.assertEqual(body["options"]["num_predict"], compaction.SUMMARY_MAX_TOKENS)
        self.assertEqual(body["options"]["num_ctx"], CONTEXT_LENGTH)
        self.assertEqual([message["role"] for message in body["messages"]], ["user"])
        self.assertTrue(body["messages"][0]["content"].endswith(compaction.SUMMARY_INSTRUCTION))
        self.assertIn("User: My dog is Biscuit.", body["messages"][0]["content"])
        self.assertIn("Assistant: Nice.", body["messages"][0]["content"])
        waited.assert_called_once()
        connection.close.assert_called_once_with()

    def test_the_stricter_retry_names_the_unsupported_items(self):
        with ollama_answer({"message": {"content": "ok"}}) as (connection, _):
            compaction.ollama_summarizer(SimpleNamespace(model=MODEL), [], unsupported=("47", "Zanzibar"))
        request = json.loads(connection.request.call_args.kwargs["body"])["messages"][0]["content"]
        self.assertIn("Do not mention 47, Zanzibar", request)

    def test_errors_are_chat_errors(self):
        with ollama_answer({}, status=500):
            with self.assertRaises(ChatError):
                compaction.ollama_summarizer(SimpleNamespace(model=MODEL), [])
        for body in ({"message": "text"}, ["not", "an", "object"], {}):
            with self.subTest(body=body), ollama_answer(body):
                with self.assertRaises(ChatError):
                    compaction.ollama_summarizer(SimpleNamespace(model=MODEL), [])
        connection = Mock(spec=HTTPConnection)
        connection.request.side_effect = ConnectionRefusedError
        with patch("local_chat.HTTPConnection", return_value=connection), patch("local_chat.HTTPSConnection"):
            with self.assertRaises(ChatError):
                compaction.ollama_summarizer(SimpleNamespace(model=MODEL), [])


FACT = "My sister lives in Lisbon."
ASKED = "Where does my sister live?"


def recall_history(count=30, fact=FACT):
    """A long chat whose very first message holds a fact, which compaction covers."""
    history = conversation_of(count)
    history[0]["content"] = fact + " " + history[0]["content"]
    return history


def quote_of(messages):
    """The recall message of a request, or None."""
    found = [message for message in messages if message["role"] == "system" and message["content"].startswith(RECALL_RULE)]
    assert len(found) <= 1
    return found[0] if found else None


def older_exchanges(messages):
    """How many exchanges beyond the newest one a request sends word for word."""
    return (len([message for message in messages if message["role"] != "system"]) - 3) // 2


@contextmanager
def no_recall(view):
    """A fresh copy of the view whose recall finds nothing: the request as it would be without the feature.

    A view remembers its selection for the turn, so a copy with an empty memory is needed to compare.
    """
    with patch("csoulgpt.compaction.find_recall", return_value=Recall()):
        yield replace(view, _recalls={})


class RecallRequestTests(unittest.TestCase):
    def setUp(self):
        self.args = arguments()
        self.history = recall_history()
        self.view = prepare(self.history, 0, args=self.args, recall=True)
        self.assertGreater(self.view.floor(len(self.history)), 0)

    def request(self, prompt=ASKED, partial=None, history=None, view=None, max_tokens=2048, **keywords):
        return _build_messages(
            self.history if history is None else history, prompt, max_tokens, partial, model=MODEL,
            memory=self.view if view is None else view, **keywords,
        )

    def test_a_matching_question_adds_one_quote_between_the_memory_and_the_history(self):
        messages = self.request()
        quote = quote_of(messages)
        self.assertIsNotNone(quote)
        self.assertTrue(messages[1]["content"].startswith("Record of earlier messages"))
        self.assertIs(messages[2], quote)
        floor = self.view.floor(len(self.history))
        self.assertEqual([m for m in messages[3:] if m["role"] != "system"][:-1], self.history[floor:])
        entry = json.loads(quote["content"].splitlines()[1])
        self.assertEqual((entry["message"], entry["role"]), (1, "user"))
        self.assertIn(FACT, entry["text"])
        self.assertLessEqual(message_cost(quote), RECALL_TOKENS)
        self.assertLessEqual(sum(message_cost(message) for message in messages), CONTEXT_LENGTH - 2048 - CONTEXT_RESERVE)

    def test_the_stats_are_kept_apart_from_the_compaction_stats(self):
        before = (self.view.stats.summarized, self.view.stats.dropped)
        self.request()
        stats = self.view.recall_stats
        self.assertEqual((stats.spans, stats.indices), (1, [0]))
        self.assertEqual(stats.scanned, self.view.floor(len(self.history)))
        self.assertGreaterEqual(stats.candidates, 1)
        self.assertGreater(stats.tokens, 0)
        self.assertEqual((self.view.stats.summarized, self.view.stats.dropped), before)

    def test_requests_are_byte_identical_to_the_old_code_when_recall_adds_nothing(self):
        checked = 0
        cases = [(prompt, None, "") for prompt in (
            "What is the boiling point of water?", "Hello", "Reply in Spanish please", "Say good morning to me",
            "Rate my Spanish translation of that.", "Translate this into Spanish: good morning", "What is my name?",
        )] + [
            ("Hello", "A cut-off reply", ""), ("Where does my brother live?", "A cut-off reply", ""),
            ("Who wrote it?", None, "[1] Title: some text about the Eiffel Tower"),
        ]
        for history in (self.history, conversation_of(30), conversation_of(3), []):
            view = prepare(history, 0, args=self.args, recall=True)
            for memory in (view, None, Compaction(), Compaction(recalling=True)):
                for prompt, partial, excerpts in cases:
                    with self.subTest(history=len(history), memory=type(memory).__name__, prompt=prompt, partial=partial):
                        expected = build_messages_before_recall(
                            history, prompt, 2048, partial, model=MODEL, memory=memory, excerpts=excerpts,
                        )
                        actual = _build_messages(history, prompt, 2048, partial, model=MODEL, memory=memory, excerpts=excerpts)
                        self.assertEqual(json.dumps(actual), json.dumps(expected))
                        self.assertIsNone(quote_of(actual))
                        checked += 1
        self.assertGreater(checked, 100)

    def test_a_chat_with_nothing_hidden_does_no_recall_work_and_is_the_old_request(self):
        def no_work(*arguments, **keywords):
            raise AssertionError("recall did work although nothing is hidden")

        for history in ([], conversation_of(1), conversation_of(3), conversation_of(6)):
            view = prepare(history, 0, args=self.args, recall=True)
            with patch("csoulgpt.compaction.find_recall", side_effect=no_work), patch("csoulgpt.compaction.fingerprint", side_effect=no_work):
                for prompt in (ASKED, "What is the boiling point of water?"):
                    with self.subTest(history=len(history), prompt=prompt):
                        actual = _build_messages(history, prompt, 2048, None, model=MODEL, memory=view)
                        expected = _build_messages(history, prompt, 2048, None, model=MODEL, memory=None)
                        self.assertEqual(json.dumps(actual), json.dumps(expected))
                        self.assertFalse(view.hides(0))
                self.assertFalse(view.recall(history, ASKED))

    def test_hides_follows_what_the_request_does_not_send(self):
        self.assertFalse(Compaction(recalling=True).hides(0))
        self.assertTrue(Compaction(recalling=True).hides(2))  # the budget left the oldest messages out
        self.assertTrue(Compaction(base=2, covered_until=2, prefix=({"role": "user", "content": "x"},) * 4, recalling=True).hides(0))
        self.assertFalse(Compaction(base=2, covered_until=2, prefix=(), recalling=True).hides(0))

    def test_a_hit_changes_only_by_the_quote_when_there_is_room(self):
        for prompt in (ASKED, "Where does my sister live? Reply in Spanish please", "Translate this into Spanish: my sister lives far"):
            for partial in (None, "A cut-off reply"):
                with self.subTest(prompt=prompt, partial=partial):
                    with_quote = self.request(prompt, partial, max_tokens=256)
                    quote = quote_of(with_quote)
                    self.assertIsNotNone(quote)
                    with no_recall(self.view) as empty:
                        without = self.request(prompt, partial, view=empty, max_tokens=256)
                    self.assertEqual([message for message in with_quote if message is not quote], without)

    def test_no_compact_never_recalls(self):
        off = arguments(compact=False)
        self.assertIsNone(prepare(self.history, 0, args=off))
        messages = _build_messages(self.history, ASKED, 2048, None, model=MODEL, memory=None)
        self.assertIsNone(quote_of(messages))
        self.assertEqual(messages, build_messages_before_recall(self.history, ASKED, 2048, None, model=MODEL))

    def test_a_chat_still_under_the_trigger_has_nothing_hidden(self):
        history = recall_history(3)
        view = prepare(history, 0, args=self.args, recall=True)
        self.assertFalse(view.active)
        self.assertIsNone(quote_of(self.request(history=history, view=view)))

    def test_recall_is_off_unless_the_caller_asks_for_it(self):
        # prepare() without recall=True is the compaction alone, as the older evaluations run it.
        plain = prepare(self.history, 0, args=self.args)
        self.assertTrue(plain.active)
        self.assertFalse(plain.recallable)
        messages = self.request(view=plain)
        self.assertIsNone(quote_of(messages))
        self.assertEqual(json.dumps(messages), json.dumps(
            build_messages_before_recall(self.history, ASKED, 2048, None, model=MODEL, memory=plain)
        ))

    def test_a_continuation_quotes_the_same_message(self):
        messages = self.request(ASKED, "The cut-off part of an answer")
        self.assertIsNotNone(quote_of(messages))
        self.assertEqual(messages[-3:], [
            {"role": "user", "content": ASKED}, {"role": "assistant", "content": "The cut-off part of an answer"},
            {"role": "user", "content": CONTINUE_PROMPT},
        ])

    def test_lookup_requests_keep_their_excerpts_first_and_recall_takes_what_is_left(self):
        passages = [knowledge.Passage("Title One", "", " ".join(["fact"] * 50), 1.0)]
        messages, used = lookup_messages(self.history, ASKED, 2048, passages, model=MODEL, memory=self.view)
        self.assertEqual(len(used), 1)
        self.assertIsNotNone(quote_of(messages))
        self.assertTrue(messages[-1]["content"].endswith(ASKED))
        room = CONTEXT_LENGTH - 2048 - CONTEXT_RESERVE
        huge = words("excerpt", room - 1200)
        messages = self.request(excerpts=huge)  # nearly no room is left: recall gives way, nothing raises
        self.assertEqual(messages[-1]["content"], f"{huge}\n\n{ASKED}")
        self.assertLessEqual(sum(message_cost(message) for message in messages), room)

    def test_a_tight_budget_reserves_the_quote_before_older_exchanges(self):
        displaced = 0
        room = CONTEXT_LENGTH - CONTEXT_RESERVE
        for max_tokens in range(26000, 30400, 40):
            with no_recall(self.view) as empty:
                base = self.request(max_tokens=max_tokens, view=empty)
            messages = self.request(max_tokens=max_tokens)
            quote = quote_of(messages)
            with self.subTest(max_tokens=max_tokens):
                self.assertLessEqual(sum(message_cost(message) for message in messages), room - max_tokens)
                if base[-3:-1] == self.history[-2:]:
                    self.assertEqual(messages[-3:-1], self.history[-2:])  # the newest exchange is never displaced
                self.assertEqual(messages[1], base[1])  # nor the memory record
                if quote is not None:
                    self.assertIs(messages[2], quote)
                    self.assertGreaterEqual(older_exchanges(messages), older_exchanges(base) - 1)
                    displaced += older_exchanges(messages) < older_exchanges(base)
        self.assertGreater(displaced, 0, "the quote should take an older exchange's room when the budget is tight")

    def test_with_almost_no_room_the_quote_is_left_out_without_an_error(self):
        room = CONTEXT_LENGTH - CONTEXT_RESERVE
        absent = 0
        for max_tokens in range(29400, 31200, 40):
            with self.subTest(max_tokens=max_tokens):
                try:
                    messages = self.request(max_tokens=max_tokens)
                except ChatError:
                    continue
                self.assertLessEqual(sum(message_cost(message) for message in messages), room - max_tokens)
                absent += quote_of(messages) is None
        self.assertGreater(absent, 0)

    def test_a_non_english_quote_brings_the_reminder_and_the_room_for_it(self):
        accented = recall_history(fact="My sister Zoë lives in Lisbon.")
        accented_view = prepare(accented, 0, args=self.args, recall=True)
        messages = self.request(history=accented, view=accented_view)
        self.assertIsNotNone(quote_of(messages))
        self.assertIn("Reply in English only", messages[-2]["content"])
        self.assertEqual(messages[-4:-2], accented[-2:])
        room = CONTEXT_LENGTH - CONTEXT_RESERVE

        def threshold(history, view):
            """The largest reply size at which the quote no longer fits, and the invariant checked along the way."""
            lost = None
            for max_tokens in range(29500, 30900, 8):
                found = self.request(history=history, view=view, max_tokens=max_tokens)
                quoted = quote_of(found) is not None
                reminded = any(message == ENGLISH_REMINDER for message in found)
                if history is accented:
                    self.assertEqual(quoted, reminded, max_tokens)  # a reminder only because of the quote, and always with it
                self.assertLessEqual(sum(message_cost(message) for message in found), room - max_tokens)
                if not quoted and lost is None:
                    lost = max_tokens
            return lost

        plain_lost, accented_lost = threshold(self.history, self.view), threshold(accented, accented_view)
        self.assertIsNotNone(plain_lost)
        self.assertIsNotNone(accented_lost)
        # The accented quote runs out of room sooner by about the reminder's own cost.
        self.assertGreaterEqual(plain_lost - accented_lost, message_cost(ENGLISH_REMINDER) - 10)

    def test_a_pinned_claim_that_was_withdrawn_is_answered_by_the_withdrawal(self):
        history = conversation_of(30)
        history[0]["content"] = "My car is a 2015 Honda. " + history[0]["content"]
        history[2]["content"] = "Forget what I said about my car. " + history[2]["content"]
        view = prepare(history, 0, args=self.args, recall=True)
        messages = self.request("What car do I drive?", history=history, view=view)
        self.assertIn("- My car is a 2015 Honda.", messages[1]["content"])  # the pin is still in the record
        quote = quote_of(messages)
        entries = [json.loads(line) for line in quote["content"].splitlines()[1:]]
        self.assertEqual([entry["message"] for entry in entries], [3])  # the claim is the pin the record already shows
        self.assertTrue(entries[0]["text"].startswith("Forget what I said about my car."))
        self.assertIn("replace earlier ones", quote["content"])

    def test_recalled_text_never_changes_the_name_or_the_notes(self):
        history = recall_history()
        history[2]["content"] = "My name is Jo. " + history[2]["content"]
        view = prepare(history, 0, args=self.args, recall=True)
        for prompt in (
            "Where does my sister live? What is my name?", "Where does my sister live? Rate my Spanish translation.",
            "Where does my sister live? Reply in Spanish please", "Where does my sister live? Translate this into French: hello",
        ):
            with self.subTest(prompt=prompt):
                with_quote = self.request(prompt, history=history, view=view, max_tokens=256)
                self.assertIsNotNone(quote_of(with_quote))
                with no_recall(view) as empty:
                    without = self.request(prompt, history=history, view=empty, max_tokens=256)
                self.assertEqual(with_quote[0], without[0])  # system prompt, name note, excerpt rule
                self.assertEqual(with_quote[-2:], without[-2:])  # the latest message and the notes after it
                self.assertEqual(
                    [message for message in with_quote if message["role"] != "system"],
                    [message for message in without if message["role"] != "system"],
                )

    def test_a_withdrawn_name_inside_a_quote_is_called_out_by_the_existing_name_note(self):
        history = recall_history(fact="My name is Jo and my sister lives in Lisbon.")
        history[2]["content"] = "My name isn't Jo. " + history[2]["content"]
        view = prepare(history, 0, args=self.args, recall=True)
        messages = self.request(history=history, view=view, max_tokens=256)
        self.assertIn("Jo", quote_of(messages)["content"])
        self.assertIn("withdrew it", messages[0]["content"])
        self.assertEqual(speaker([m["content"] for m in history if m["role"] == "user"]).name, None)

    def test_the_selection_is_made_once_for_all_the_requests_of_a_turn(self):
        real = compaction.find_recall
        with patch("csoulgpt.compaction.find_recall", side_effect=real) as spy:
            self.request()
            self.request()
            self.request(ASKED, "A cut-off part")
            passages = [knowledge.Passage("Title One", "", "fact " * 30, 1.0)]
            lookup_messages(self.history, ASKED, 2048, passages, model=MODEL, memory=self.view)
            self.assertEqual(spy.call_count, 1)
            self.request("Where does my brother live?")
            self.assertEqual(spy.call_count, 2)

    def test_cancelling_during_the_scan_raises_the_cancel_error(self):
        flag = []
        view = prepare(self.history, 0, args=self.args, cancelled=lambda: bool(flag), recall=True)
        self.request(view=view)
        flag.append(True)
        with self.assertRaises(ReplyCancelled):
            self.request("Where does my brother live?", view=view)


class RecallPrefixTests(unittest.TestCase):
    """A browser page that left its oldest messages out still recalls them: a prefix of hidden originals."""

    def setUp(self):
        self.prefix = (
            {"role": "user", "content": FACT}, {"role": "assistant", "content": "Lovely."},
            {"role": "user", "content": "I also like tea."}, {"role": "assistant", "content": "Nice."},
        )
        self.page = conversation_of(2)

    def view(self, prefix=None):
        prefix = self.prefix if prefix is None else prefix
        return Compaction(base=len(prefix) // 2, covered_until=len(prefix) // 2, prefix=tuple(prefix), recalling=True)

    def test_an_offset_view_with_no_summaries_still_recalls_from_the_prefix(self):
        view = self.view()
        self.assertFalse(view.active)
        messages = _build_messages(self.page, ASKED, 2048, None, model=MODEL, memory=view)
        quote = quote_of(messages)
        self.assertIsNotNone(quote)
        self.assertEqual(json.loads(quote["content"].splitlines()[1])["message"], 1)
        self.assertEqual([m for m in messages if m["role"] != "system"], [*self.page, {"role": "user", "content": ASKED}])
        self.assertEqual(view.recall_stats.scanned, len(self.prefix))

    def test_message_numbers_in_the_page_are_counted_after_the_prefix(self):
        page = self.page
        page[0]["content"] = "The garage code is purple."
        found = _build_messages(page, "Hello", 2048, None, model=MODEL, memory=self.view())
        self.assertIsNone(quote_of(found))  # the page's own messages are sent word for word, never quoted
        view = Compaction(
            base=len(self.prefix) // 2, covered_until=len(self.prefix) // 2 + 1, prefix=self.prefix,
            summaries=[Summary("k", MODEL, 2, 3, SUMMARY)], recalling=True,
        )
        found = _build_messages(page + conversation_of(2, first=5), "What is the garage code?", 2048, None, model=MODEL, memory=view)
        entry = json.loads(quote_of(found)["content"].splitlines()[1])
        self.assertEqual((entry["message"], entry["text"]), (5, "The garage code is purple."))

    def test_without_a_prefix_the_request_is_the_old_one(self):
        for prefix in ((), None):
            view = Compaction(base=2, covered_until=2, recalling=True)
            view = view if prefix is None else Compaction(base=2, covered_until=2, prefix=prefix, recalling=True)
            for prompt in (ASKED, "Hello"):
                with self.subTest(prefix=prefix, prompt=prompt):
                    actual = _build_messages(self.page, prompt, 2048, None, model=MODEL, memory=view)
                    self.assertEqual(json.dumps(actual), json.dumps(
                        build_messages_before_recall(self.page, prompt, 2048, None, model=MODEL, memory=view)
                    ))

    def test_a_prefix_miss_is_the_old_request_too(self):
        view = self.view()
        actual = _build_messages(self.page, "What is the boiling point of water?", 2048, None, model=MODEL, memory=view)
        expected = build_messages_before_recall(self.page, "What is the boiling point of water?", 2048, None, model=MODEL, memory=view)
        self.assertEqual(json.dumps(actual), json.dumps(expected))

    def test_prepare_hands_the_prefix_and_the_cancel_flag_to_the_view(self):
        args = arguments()
        history = conversation_of(3)
        flag = lambda: False
        view = prepare(history, 4, args=args, prefix=self.prefix, cancelled=flag, recall=True)
        self.assertTrue(view.recalling)
        self.assertEqual(view.prefix, self.prefix)
        self.assertIs(view.cancelled, flag)
        self.assertIsNone(view.recall_stats)
        # prepare() never summarizes or changes anything because of the prefix
        self.assertEqual((view.base, args.summarizer.calls), (2, []))

    def test_a_prefix_longer_than_the_offset_is_not_read_twice(self):
        both = (*self.prefix, *self.page)
        view = Compaction(base=2, covered_until=2, prefix=both, recalling=True)
        quote = quote_of(_build_messages(self.page, ASKED, 2048, None, model=MODEL, memory=view))
        self.assertEqual(json.loads(quote["content"].splitlines()[1])["message"], 1)
        self.assertEqual(view.recall_stats.scanned, len(self.prefix))

class RecallVisibleCorrectionTests(unittest.TestCase):
    """A message sent word for word never removes a hidden claim: the claim is quoted and the model reads the message after it."""

    WORDING = "What exactly did I say about where my sister lives, word for word?"

    def setUp(self):
        self.args = arguments()

    def corrected(self, text, *, at=-4, count=30):
        """A long chat whose first message holds the fact and whose message `at` starts with the later words."""
        history = recall_history(count)
        history[at]["content"] = text + " " + history[at]["content"]
        return history

    def request(self, history, prompt=ASKED, view=None):
        view = view or prepare(history, 0, args=self.args, recall=True)
        self.assertGreater(view.floor(len(history)), 0)
        return _build_messages(history, prompt, 2048, None, model=MODEL, memory=view), view

    def test_the_fact_is_quoted_when_nothing_visible_corrects_it(self):
        for text in ("I like tea.", "Does my sister still live in Lisbon?", "My brother lives in Madrid."):
            with self.subTest(text=text):
                messages, _ = self.request(self.corrected(text))
                self.assertIn(FACT, quote_of(messages)["content"])

    def test_a_visible_replacement_never_removes_the_quote_and_is_read_after_it(self):
        for text in ("Actually, my sister lives in Porto now.", "Forget what I said about my sister."):
            for at in (-4, -2, -8):
                with self.subTest(text=text, at=at):
                    history = self.corrected(text, at=at)
                    messages, view = self.request(history)
                    quote = quote_of(messages)
                    self.assertIn(FACT, quote["content"])
                    sent = [message["content"] for message in messages[messages.index(quote) + 1:]]
                    self.assertTrue(any(content.startswith(text) for content in sent))  # after the quote, word for word
                    self.assertEqual(view.recall_stats.indices, [0])  # the visible message is never a span

    def test_a_wording_request_quotes_the_old_words_only(self):
        history = self.corrected("Actually, my sister lives in Porto now.")
        messages, view = self.request(history, self.WORDING)
        entries = [json.loads(line) for line in quote_of(messages)["content"].splitlines()[1:]]
        self.assertEqual([entry["message"] for entry in entries], [1])
        self.assertIn(FACT, entries[0]["text"])
        self.assertNotIn("replaced_by", entries[0])

    def test_the_selection_does_not_depend_on_the_visible_messages(self):
        real = compaction.find_recall
        history = recall_history()
        view = prepare(history, 0, args=self.args, recall=True)
        later = self.corrected("Actually, my sister lives in Porto now.")
        with patch("csoulgpt.compaction.find_recall", side_effect=real) as spy:
            self.assertTrue(view.recall(history, ASKED))
            self.assertTrue(view.recall(later, ASKED))  # same hidden part, a different visible one
            self.assertEqual(spy.call_count, 1)

    def test_find_recall_gets_only_the_hidden_history(self):
        history = self.corrected("Actually, my sister lives in Porto now.")
        view = prepare(history, 0, args=self.args, recall=True)
        floor = view.floor(len(history))
        with patch("csoulgpt.compaction.find_recall", return_value=Recall()) as spy:
            view.recall(history, ASKED)
        self.assertEqual(spy.call_args.args[1], [(0, history[:floor])])
        self.assertNotIn("after", spy.call_args.kwargs)

    def test_the_name_and_notes_are_the_same_with_and_without_the_quote(self):
        history = self.corrected("Actually, my sister lives in Porto now. My name is Jo.")
        messages, view = self.request(history, "Where does my sister live? What is my name?")
        quote = quote_of(messages)
        self.assertIsNotNone(quote)
        with no_recall(view) as empty:
            without, _ = self.request(history, "Where does my sister live? What is my name?", empty)
        self.assertEqual(json.dumps([message for message in messages if message is not quote]), json.dumps(without))


class RecallVisibleCorrectionPrefixTests(unittest.TestCase):
    """The same, when the hidden claim is in the saved prefix a browser page left out."""

    def setUp(self):
        self.prefix = (
            {"role": "user", "content": FACT}, {"role": "assistant", "content": "Lovely."},
            {"role": "user", "content": "I also like tea."}, {"role": "assistant", "content": "Nice."},
        )

    def view(self):
        return Compaction(base=2, covered_until=2, prefix=self.prefix, recalling=True)

    def ask(self, page, prompt=ASKED, view=None):
        return _build_messages(page, prompt, 2048, None, model=MODEL, memory=view or self.view())

    def test_a_message_on_the_page_never_removes_a_claim_in_the_prefix(self):
        for text in (
            "Actually, my sister lives in Porto now.", "Forget what I said about my sister.", "Actually, my sister moved to Faro.",
            "My sister now lives in Faro.", "Actually, my sister likes tea.", "Actually, my brother moved to Faro.",
        ):
            with self.subTest(text=text):
                page = conversation_of(2)
                page[0]["content"] = text
                messages = self.ask(page)
                quote = quote_of(messages)
                self.assertIn(FACT, quote["content"])
                self.assertNotIn("replaced_by", quote["content"])
                self.assertTrue(any(message["content"] == text for message in messages))  # sent, after the quote

    def test_a_correction_after_summarized_exchanges_of_the_page_leaves_the_claim_quoted(self):
        page = conversation_of(2) + conversation_of(2, first=5)
        page[4]["content"] = "Actually, my sister lives in Porto now."
        view = Compaction(
            base=2, covered_until=3, prefix=self.prefix, summaries=[Summary("k", MODEL, 2, 3, SUMMARY)], recalling=True,
        )
        self.assertEqual(view.floor(len(page)), 2)
        self.assertIn(FACT, quote_of(self.ask(page, view=view))["content"])

    def test_without_a_correction_the_prefix_claim_is_quoted(self):
        page = conversation_of(2)
        page[0]["content"] = "Does my sister still live in Lisbon?"
        self.assertIn(FACT, quote_of(self.ask(page))["content"])

    def test_a_later_message_of_the_prefix_that_scores_is_quoted_with_the_claim(self):
        prefix = (*self.prefix[:2], {"role": "user", "content": "My sister now lives in Faro."}, self.prefix[3])
        view = Compaction(base=2, covered_until=2, prefix=prefix, recalling=True)
        entries = [json.loads(line) for line in quote_of(self.ask(conversation_of(2), view=view))["content"].splitlines()[1:]]
        self.assertEqual([(entry["message"], entry["text"]) for entry in entries], [(1, FACT), (3, "My sister now lives in Faro.")])


class RecallVisibleCorrectionTerminalTests(unittest.TestCase):
    """The terminal loop, with a fake model: a later message is read by the model after the quote, never instead of it."""

    def run_chat(self, texts):
        """Chat with the user messages `texts`, then ASKED; the requests the fake model got."""
        sent = []
        answers = [message["content"] for message in conversation_of(len(texts) + 1)[1::2]]

        def reply(args, messages, **_):
            sent.append(messages)
            yield answers[len(sent) - 1]

        args = arguments(
            prompt=None, temperature=0.7, think=False, api_key="key", reply_slots=threading.BoundedSemaphore(2),
        )
        with patch("builtins.input", side_effect=[*texts, ASKED, "/exit"]), patch("local_chat.stream_reply", side_effect=reply):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(local_chat.chat(args), 0)
        return sent

    def texts(self, *later):
        users = [message["content"] for message in recall_history()[0::2]]
        return [*users, *later]

    def test_the_fact_is_quoted_with_or_without_a_later_message(self):
        sent = self.run_chat(self.texts())
        self.assertIn(FACT, quote_of(sent[-1])["content"])
        for later in ("Actually, my sister lives in Porto now.", "Forget what I said about my sister."):
            with self.subTest(later=later):
                sent = self.run_chat(self.texts(later))
                self.assertIn(FACT, quote_of(sent[-1])["content"])
                self.assertIn(later, [message["content"] for message in sent[-1]])  # the model reads the later message itself


class RecallDroppedCorrectionTests(unittest.TestCase):
    """A later message the budget leaves out is hidden like the claim, and is quoted beside it."""

    CORRECTION = "Actually, my sister lives in Porto now."

    def setUp(self):
        self.args = arguments()
        self.history = recall_history(30)
        self.view = prepare(self.history, 0, args=self.args, recall=True)
        self.floor = self.view.floor(len(self.history))
        self.assertGreater(self.floor, 0)

    def corrected(self, pad, correction=None):
        """The history with the correction in the oldest message sent word for word, followed by `pad` characters."""
        history = [dict(message) for message in self.history]
        history[self.floor]["content"] = (correction or self.CORRECTION) + " " + "lorem " * (pad // 6)
        return history

    def request(self, history, view=None):
        return _build_messages(history, ASKED, 2048, None, model=MODEL, memory=view or self.view)

    def sent(self, messages, correction=None):
        return any((correction or self.CORRECTION) in message["content"] for message in messages if message["role"] != "system")

    @staticmethod
    def entries(messages):
        quote = quote_of(messages)
        return [] if quote is None else [json.loads(line) for line in quote["content"].splitlines()[1:]]

    def test_a_correction_the_budget_drops_is_quoted_beside_the_claim(self):
        for correction in (self.CORRECTION, "Actually, my sister is living in Porto.", "No, my sister now lives in Porto."):
            with self.subTest(correction=correction):
                messages = self.request(self.corrected(400_000, correction))  # far more than the context holds
                self.assertFalse(self.sent(messages, correction))
                entries = self.entries(messages)
                self.assertTrue(any(FACT in entry["text"] for entry in entries), entries)
                self.assertTrue(any(correction in entry["text"] for entry in entries), entries)
                self.assertTrue(all("replaced_by" not in entry for entry in entries))
                self.assertLessEqual(len(entries), 2)
                self.assertLessEqual(message_cost(quote_of(messages)), RECALL_TOKENS)

    def test_a_dropped_correction_about_someone_else_is_not_quoted(self):
        messages = self.request(self.corrected(400_000, "Actually, her sister moved to Porto."))
        entries = self.entries(messages)
        self.assertEqual([entry["message"] for entry in entries], [1])
        self.assertIn(FACT, entries[0]["text"])

    def test_a_correction_that_is_sent_is_read_after_the_quote(self):
        messages = self.request(self.corrected(0))
        self.assertTrue(self.sent(messages))
        self.assertIn(FACT, quote_of(messages)["content"])

    def test_the_claim_is_always_quoted_and_the_correction_too_once_it_is_not_sent(self):
        # Sweep the size of the correcting message across the point where the budget stops holding it.
        outcomes = set()
        for pad in range(0, 160_000, 4_000):
            with self.subTest(pad=pad):
                messages = self.request(self.corrected(pad))
                entries = self.entries(messages)
                outcomes.add(self.sent(messages))
                self.assertTrue(any(FACT in entry["text"] for entry in entries))
                self.assertTrue(self.sent(messages) or any(self.CORRECTION in entry["text"] for entry in entries))
                self.assertLessEqual(sum(message_cost(m) for m in messages), CONTEXT_LENGTH - 2048 - CONTEXT_RESERVE)
        self.assertEqual(outcomes, {True, False})  # the sweep did cross the boundary

    def test_the_newest_exchange_is_always_sent(self):
        history = self.corrected(400_000)
        messages = self.request(history)
        self.assertEqual([m for m in messages if m["role"] != "system"][-3:-1], history[-2:])


class RecallBelowTriggerTests(unittest.TestCase):
    """Compaction is on but has not triggered: the messages the budget leaves out are still recallable."""

    PROMPT_TOKENS = 17_000

    def setUp(self):
        self.args = arguments()
        room = history_room(self.args)
        self.history = []
        while sum(exchange_costs(self.history)) <= 0.7 * TRIGGER * room:
            self.history += conversation_of(1, first=len(self.history) // 2)
        self.history[0]["content"] = FACT + " " + self.history[0]["content"]
        self.view = prepare(self.history, 0, args=self.args, recall=True)
        self.assertFalse(self.view.active)  # below the trigger: nothing is summarized

    def request(self, prompt, view=None, history=None):
        return _build_messages(
            self.history if history is None else history, prompt, 2048, None, model=MODEL, memory=self.view if view is None else view,
        )

    def long_prompt(self, question=ASKED):
        each = message_cost({"content": "lorem ipsum " * 100}) / 100
        return question + " " + "lorem ipsum " * int(self.PROMPT_TOKENS / each)  # takes room that older exchanges would use

    def test_a_long_prompt_trims_older_exchanges_and_the_trimmed_fact_is_quoted(self):
        plain = self.request(ASKED)
        self.assertIsNone(quote_of(plain))
        self.assertIn(FACT, plain[1]["content"])  # a short prompt: everything is still sent word for word
        messages = self.request(self.long_prompt())
        self.assertNotIn(FACT, "".join(m["content"] for m in messages if m["role"] != "system"))  # the budget left it out
        quote = quote_of(messages)
        self.assertIsNotNone(quote)
        entry = json.loads(quote["content"].splitlines()[1])
        self.assertEqual((entry["message"], entry["role"]), (1, "user"))
        self.assertIn(FACT, entry["text"])
        self.assertLessEqual(message_cost(quote), RECALL_TOKENS)
        self.assertLessEqual(sum(message_cost(m) for m in messages), CONTEXT_LENGTH - 2048 - CONTEXT_RESERVE)

    def test_the_stats_report_the_spans_that_were_sent(self):
        self.request(self.long_prompt())
        stats = self.view.recall_stats
        self.assertEqual((stats.spans, stats.indices), (1, [0]))
        self.assertGreater(stats.tokens, 0)

    def test_a_miss_or_a_short_prompt_leaves_the_request_byte_identical(self):
        for prompt in (ASKED, self.long_prompt("What is the boiling point of water?"), "What is the boiling point of water?"):
            with self.subTest(prompt=prompt[:40]):
                actual = self.request(prompt)
                expected = self.request(prompt, view=prepare(self.history, 0, args=self.args))
                self.assertEqual(json.dumps(actual), json.dumps(expected))
                if "boiling" in prompt:
                    self.assertIsNone(quote_of(actual))

    def test_a_later_message_the_budget_leaves_out_too_is_quoted_beside_the_claim(self):
        history = [dict(message) for message in self.history]
        history[2]["content"] = "Actually, my sister now lives in Faro. " + history[2]["content"]
        messages = self.request(self.long_prompt(), history=history, view=prepare(history, 0, args=self.args, recall=True))
        entries = [json.loads(line) for line in quote_of(messages)["content"].splitlines()[1:]]
        self.assertEqual([entry["message"] for entry in entries], [1, 3])
        self.assertTrue(all("replaced_by" not in entry for entry in entries))

    def test_with_recall_off_nothing_is_quoted(self):
        view = prepare(self.history, 0, args=self.args)
        self.assertIsNone(quote_of(self.request(self.long_prompt(), view=view)))

    def test_with_compaction_off_the_request_is_the_plain_one(self):
        self.assertIsNone(prepare(self.history, 0, args=arguments(compact=False), recall=True))
        messages = _build_messages(self.history, self.long_prompt(), 2048, None, model=MODEL, memory=None)
        self.assertIsNone(quote_of(messages))


class ScriptedMemory:
    """A memory that hides nothing but quotes something bigger every time it is asked, so the quote never settles."""

    active = True
    recallable = True

    def hides(self, start):
        return True

    def __init__(self, texts):
        self.texts = texts
        self.starts = []
        self.found = []
        self.recall_stats = None

    def floor(self, length):
        return 0

    def message(self, history, *, room, available):
        return None

    def recall(self, history, prompt, *, visible=(), start=None):
        number = len(self.starts)
        self.starts.append(start)
        text = self.texts[min(number, len(self.texts) - 1)]
        found = Recall(spans=(Span(0, "user", text),))
        self.found.append(found)
        self.recall_stats = found.stats
        return found


class RecallSettleTests(unittest.TestCase):
    """The request sends exactly the suffix its quote was worked out against, or no quote at all."""

    PROMPT = "What was said about gardens?"

    def sized(self, cost):
        """A text whose rendered quote costs at least `cost` tokens."""
        text = "garden "
        while message_cost(Recall(spans=(Span(0, "user", text),)).render(10_000)) < cost:
            text += "garden "
        return text.strip()

    def scenario(self, steps, exchanges=12):
        history = conversation_of(exchanges, tokens=48)
        each = exchange_costs(history)[0]
        latest = [{"role": "user", "content": self.PROMPT}]
        fixed = message_cost({"content": system_prompt(MODEL)}) + sum(message_cost(m) for m in latest)
        fits = 9
        max_tokens = CONTEXT_LENGTH - CONTEXT_RESERVE - fixed - fits * each - each // 4
        texts = [self.sized(each * step + each // 2) for step in steps]
        return history, ScriptedMemory(texts), max_tokens

    def sent_from(self, history, messages):
        return len(history) - (len([m for m in messages if m["role"] != "system"]) - 1)

    def test_a_quote_that_keeps_growing_is_never_sent_with_a_suffix_it_was_not_worked_out_against(self):
        history, memory, max_tokens = self.scenario([1, 2, 3, 4])
        messages = _build_messages(history, self.PROMPT, max_tokens, None, model=MODEL, memory=memory)
        self.assertGreaterEqual(len(memory.starts), 3)  # it was asked again and again, and never settled
        quote = quote_of(messages)
        sent = self.sent_from(history, messages)
        if quote is not None:
            number = next(index for index, text in enumerate(memory.texts) if text in quote["content"])
            self.assertEqual(memory.starts[number], sent)
        self.assertLessEqual(sum(message_cost(m) for m in messages), CONTEXT_LENGTH - max_tokens - CONTEXT_RESERVE)

    def test_the_stats_report_only_the_spans_that_were_sent(self):
        for steps in ([1, 2, 3, 4], [1, 1, 1], [3, 1, 1], [1]):
            with self.subTest(steps=steps):
                history, memory, max_tokens = self.scenario(steps)
                messages = _build_messages(history, self.PROMPT, max_tokens, None, model=MODEL, memory=memory)
                sent = quote_of(messages) is not None
                self.assertEqual(memory.recall_stats.spans, int(sent))  # an abandoned settlement reports none
                self.assertEqual(memory.recall_stats.indices, [0] if sent else [])
                self.assertEqual(memory.recall_stats.tokens > 0, sent)
                self.assertEqual(sum(found.stats.spans for found in memory.found), int(sent))

    def test_a_quote_that_stops_growing_is_sent_with_the_suffix_it_was_worked_out_against(self):
        history, memory, max_tokens = self.scenario([1, 1, 1])
        messages = _build_messages(history, self.PROMPT, max_tokens, None, model=MODEL, memory=memory)
        self.assertIsNotNone(quote_of(messages))
        self.assertEqual(memory.starts[-1], self.sent_from(history, messages))

    def test_a_quote_that_shrinks_is_sent_with_the_suffix_it_was_worked_out_against(self):
        history, memory, max_tokens = self.scenario([3, 1, 1])
        messages = _build_messages(history, self.PROMPT, max_tokens, None, model=MODEL, memory=memory)
        quote = quote_of(messages)
        self.assertIsNotNone(quote)
        number = next(index for index, text in enumerate(memory.texts) if text in quote["content"])
        self.assertEqual(memory.starts[number], self.sent_from(history, messages))

    def test_with_nothing_to_quote_the_request_is_the_one_without_recall(self):
        history, memory, max_tokens = self.scenario([1])
        memory.recall = lambda *arguments, **keywords: Recall()
        messages = _build_messages(history, self.PROMPT, max_tokens, None, model=MODEL, memory=memory)
        self.assertIsNone(quote_of(messages))
        plain = _build_messages(history, self.PROMPT, max_tokens, None, model=MODEL, memory=None)
        self.assertEqual(messages, plain)


class RecallCacheTests(unittest.TestCase):
    """The selection remembered for a turn follows the whole of the hidden messages, not just their ends."""

    def test_a_changed_interior_message_is_read_again(self):
        args = arguments()
        history = recall_history()
        view = prepare(history, 0, args=args, recall=True)
        floor = view.floor(len(history))
        self.assertGreater(floor, 4)
        first = view.recall(history, ASKED)
        self.assertEqual([span.index for span in first.spans], [0])
        changed = [dict(message) for message in history]
        changed[2]["content"] = "Actually, my sister lives in Porto now."
        second = view.recall(changed, ASKED)
        self.assertEqual([span.index for span in second.spans], [0, 2])
        self.assertIn("Porto", second.spans[1].text)
        self.assertEqual([span.index for span in view.recall(history, ASKED).spans], [0])

    def test_a_message_recall_never_reads_does_not_change_the_selection_key(self):
        count = RECALL_SCAN_MESSAGES + 10
        prefix = [
            {"role": "user" if number % 2 == 0 else "assistant", "content": f"Topic {number} is about gardening."}
            for number in range(count)
        ]
        prefix[count - 100] = {"role": "user", "content": FACT}
        page = conversation_of(2)
        view = Compaction(base=count // 2, covered_until=count // 2, prefix=tuple(prefix), recalling=True)
        with patch("csoulgpt.compaction.find_recall", wraps=compaction.find_recall) as spy:
            first = view.recall(page, ASKED)
            view.prefix = (dict(prefix[0], content="Something else entirely."), *prefix[1:])  # older than anything read
            second = view.recall(page, ASKED)
            view.prefix = (*prefix[:count - 100], dict(prefix[count - 100], content="My sister lives in Faro."), *prefix[count - 99:])
            third = view.recall(page, ASKED)
        self.assertEqual(spy.call_count, 2)  # the unread change was a hit; the read one was not
        self.assertIs(first, second)
        self.assertIn("Lisbon", first.spans[0].text)
        self.assertIn("Faro", third.spans[0].text)

    def test_preparing_the_key_of_huge_hidden_messages_asks_the_cancel_flag(self):
        huge = "word " * 780_000  # just under what recall reads
        prefix = ({"role": "user", "content": huge}, {"role": "assistant", "content": "Ok."})
        asked = []

        def cancelled():
            asked.append(1)
            return len(asked) > 5

        view = Compaction(base=1, covered_until=1, prefix=prefix, recalling=True, cancelled=cancelled)
        started = time.perf_counter()
        with patch("csoulgpt.compaction.find_recall", side_effect=AssertionError("the key was made without a stop")):
            with self.assertRaises(ReplyCancelled):
                view.recall(conversation_of(2), ASKED)
        self.assertLess(time.perf_counter() - started, 3.0)

    def test_a_changed_interior_prefix_message_is_read_again(self):
        prefix = (
            {"role": "user", "content": FACT}, {"role": "assistant", "content": "Lovely."},
            {"role": "user", "content": "I also like tea."}, {"role": "assistant", "content": "Nice."},
            {"role": "user", "content": "I like jam."}, {"role": "assistant", "content": "Nice."},
        )
        page = conversation_of(2)
        view = Compaction(base=3, covered_until=3, prefix=prefix, recalling=True)
        self.assertEqual([span.index for span in view.recall(page, ASKED).spans], [0])
        view.prefix = (prefix[0], prefix[1], {"role": "user", "content": "My sister lives in Porto."}, *prefix[3:])
        self.assertEqual([span.index for span in view.recall(page, ASKED).spans], [0, 2])


if __name__ == "__main__":
    unittest.main()
