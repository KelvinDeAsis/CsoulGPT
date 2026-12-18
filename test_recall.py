"""Tests for exact recall of earlier messages: what is selected, how it is cut, and how it is shown."""

import json
import unittest

from csoulgpt.errors import ReplyCancelled
from csoulgpt.prompts import RECALL_SPAN_TOKENS, RECALL_TOKENS, message_cost
from csoulgpt.recall import (
    RECALL_SCAN_CHARS, RECALL_SCAN_MESSAGES, RecallStats, find_recall,
)


def chat(*texts):
    """Alternating user and assistant messages, the user first."""
    return [{"role": "user" if index % 2 == 0 else "assistant", "content": text} for index, text in enumerate(texts)]


def filler(count, first=0):
    """Pairs of messages about nothing in particular, each unlike any other."""
    texts = []
    for number in range(first, first + count):
        texts += [f"Topic {number} is about gardening tools and weather reports.", f"Noted, topic {number} stays on gardening."]
    return texts


def recall(prompt, messages, **options):
    """Run a recall over messages that all count as hidden, from message 0."""
    return find_recall(prompt, [(0, messages)], **options)


def shown(found):
    """The (message index, text) pairs a recall holds."""
    return [(span.index, span.text) for span in found.spans]


class SelectionTests(unittest.TestCase):
    def test_a_question_finds_the_message_that_answers_it_despite_inflection(self):
        messages = chat("My sister lives in Lisbon.", "That sounds lovely.", *filler(5))
        found = recall("Where does my sister live?", messages)
        self.assertEqual(shown(found), [(0, "My sister lives in Lisbon.")])

    def test_possessives_and_plurals_match(self):
        messages = chat("The dogs bark at night.", "Noted.", *filler(5))
        found = recall("Did my neighbor's dog bark?", messages)
        self.assertEqual([index for index, _ in shown(found)], [0])

    def test_a_number_alone_is_enough(self):
        messages = chat("The locker code is 4417.", "Okay.", *filler(5))
        self.assertEqual([index for index, _ in shown(recall("Was it 4417?", messages))], [0])

    def test_a_capitalized_name_alone_is_enough_but_a_sentence_start_is_not(self):
        messages = chat("We met Priya at the market.", "Nice.", *filler(5))
        self.assertEqual([index for index, _ in shown(recall("Who is Priya?", messages))], [0])
        # "Priya" opens the sentence, so it is an ordinary word and one ordinary common word is not enough.
        messages = chat("The garden is lovely today.", "Yes.", "The garden needs water.", "Right.", *filler(5))
        self.assertEqual(shown(recall("Garden?", messages)), [])

    def test_a_quoted_phrase_alone_is_enough(self):
        messages = chat("The password hint is purple umbrella bridge.", "Got it.", *filler(5))
        found = recall('What was "purple umbrella"?', messages)
        self.assertEqual([index for index, _ in shown(found)], [0])

    def test_a_rare_lowercase_term_in_the_users_words_is_enough(self):
        messages = chat("My passport expires next spring.", "I will keep that in mind.", *filler(8))
        self.assertEqual([index for index, _ in shown(recall("When does the passport expire?", messages))], [0])

    def test_one_common_word_is_not_enough(self):
        # "gardening" is in every filler message, so it says nothing about which one is meant.
        messages = chat(*filler(8))
        self.assertEqual(shown(recall("Do I like gardening?", messages)), [])

    def test_a_question_with_no_match_adds_nothing(self):
        messages = chat("My sister lives in Lisbon.", "That sounds lovely.", *filler(5))
        found = recall("What is the boiling point of water?", messages)
        self.assertEqual(shown(found), [])
        self.assertIsNone(found.render())

    def test_a_paraphrase_with_no_shared_word_is_a_known_miss(self):
        # Matching is by words, not meaning: "sibling" and "reside" share nothing with "sister" and "lives".
        messages = chat("My sister lives in Lisbon.", "That sounds lovely.", *filler(5))
        self.assertEqual(shown(recall("In which city does my sibling reside?", messages)), [])

    def test_stopwords_alone_match_nothing(self):
        messages = chat("What do you think about it?", "I think it is fine.", *filler(3))
        self.assertEqual(shown(recall("What do you think of that?", messages)), [])

    def test_no_hidden_messages_means_no_recall(self):
        self.assertEqual(shown(find_recall("Where does my sister live?", [])), [])
        self.assertEqual(shown(find_recall("Where does my sister live?", [(0, [])])), [])

    def test_the_latest_of_equal_matches_wins_and_results_stay_chronological(self):
        messages = chat(
            "The cabin has 4 bunk beds.", "Great.", *filler(3, 0),
            "The tent sleeps 6 people.", "Great.", *filler(3, 10),
            "The van has 2 seats and 3 windows.", "Great.",
        )
        found = recall("How many seats and windows or beds did we count?", messages)
        indices = [index for index, _ in shown(found)]
        self.assertEqual(indices, sorted(indices))
        self.assertLessEqual(len(indices), 2)
        self.assertIn(len(messages) - 2, indices)

    def test_each_span_comes_from_one_message_with_its_role_and_index(self):
        messages = chat("Hello there.", "The Eiffel Tower is 330 metres tall.", "Thanks.", "You are welcome.")
        found = recall("How tall is the Eiffel Tower?", messages)
        self.assertEqual([(span.index, span.role) for span in found.spans], [(1, "assistant")])
        self.assertEqual(found.spans[0].text, "The Eiffel Tower is 330 metres tall.")

    def test_indices_follow_the_segment_start(self):
        messages = chat("My sister lives in Lisbon.", "Lovely.", *filler(3))
        found = find_recall("Where does my sister live?", [(40, messages)])
        self.assertEqual([span.index for span in found.spans], [40])

    def test_two_segments_are_searched_as_one_chat(self):
        prefix = chat("My sister lives in Lisbon.", "Lovely.")
        page = chat(*filler(3))
        found = find_recall("Where does my sister live?", [(0, prefix), (len(prefix), page)])
        self.assertEqual([span.index for span in found.spans], [0])

    def test_visible_text_is_not_repeated(self):
        messages = chat("My sister lives in Lisbon.", "Lovely.", *filler(3))
        found = recall("Where does my sister live?", messages, visible=["The user said:\n- My sister lives in Lisbon."])
        self.assertEqual(shown(found), [])

    def test_visible_text_about_something_else_does_not_hide_a_match(self):
        messages = chat("My sister lives in Lisbon.", "Lovely.", *filler(3))
        found = recall("Where does my sister live?", messages, visible=["My brother lives in Rome."])
        self.assertEqual([index for index, _ in shown(found)], [0])


class SpanTests(unittest.TestCase):
    def test_a_span_is_the_matched_sentence_and_one_sentence_each_side(self):
        text = "First sentence. Second sentence. My sister lives in Lisbon. Fourth sentence. Fifth sentence."
        found = recall("Where does my sister live?", chat(text, "ok", *filler(3)))
        self.assertEqual(found.spans[0].text, "Second sentence. My sister lives in Lisbon. Fourth sentence.")

    def test_a_span_stays_inside_its_message(self):
        found = recall("Where does my sister live?", chat("My sister lives in Lisbon. She likes it.", "ok", *filler(3)))
        self.assertEqual(found.spans[0].text, "My sister lives in Lisbon. She likes it.")

    def test_a_span_never_exceeds_its_token_cap(self):
        long_sentence = "My sister lives in Lisbon " + "and loves the trams " * 300 + "very much."
        found = recall("Where does my sister live?", chat(long_sentence, "ok", *filler(3)))
        span = found.spans[0]
        self.assertLessEqual(message_cost({"content": span.text}), RECALL_SPAN_TOKENS)
        self.assertIn("Lisbon", span.text)

    def test_at_most_two_spans_and_the_rendered_message_stays_within_the_budget(self):
        texts = []
        for number in range(6):
            texts += [f"Trip {number}: the hotel in Lisbon costs {100 + number} euros per night " + "with breakfast " * 40 + ".", "ok"]
        found = recall("How much is the hotel in Lisbon?", chat(*texts, *filler(3)))
        self.assertEqual(len(found.spans), 2)
        message = found.render()
        self.assertLessEqual(message_cost(message), RECALL_TOKENS)
        self.assertEqual(found.stats.spans, 2)
        self.assertLessEqual(found.stats.tokens, RECALL_TOKENS)

    def test_a_smaller_limit_shrinks_or_drops_spans_and_never_overflows(self):
        texts = []
        for number in range(4):
            texts += [f"Trip {number}: the hotel in Lisbon costs {100 + number} euros per night " + "with breakfast " * 40 + ".", "ok"]
        found = recall("How much is the hotel in Lisbon?", chat(*texts, *filler(3)))
        for limit in (RECALL_TOKENS, 300, 200, 160):
            message = found.render(limit)
            self.assertTrue(message is None or message_cost(message) <= limit, limit)
        self.assertIsNone(found.render(40))


class BoundTests(unittest.TestCase):
    def test_only_the_newest_messages_are_scanned(self):
        target = chat("The locker code is 4417.", "ok")
        newer = [{"role": "user", "content": f"plain note {number}"} for number in range(RECALL_SCAN_MESSAGES)]
        found = recall("What is the locker code 4417?", [*target, *newer])
        self.assertEqual(shown(found), [])
        self.assertEqual(found.stats.scanned, RECALL_SCAN_MESSAGES)
        # With room for one more message, the target is found.
        found = recall("What is the locker code 4417?", [*target[:1], *newer[:-1]])
        self.assertEqual([index for index, _ in shown(found)], [0])

    def test_only_the_newest_characters_are_scanned(self):
        target = chat("The locker code is 4417.", "ok")
        big = [{"role": "user", "content": "x" * 1_000_000}]
        newer = big * (RECALL_SCAN_CHARS // 1_000_000)
        found = recall("What is the locker code 4417?", [*target, *newer])
        self.assertEqual(shown(found), [])
        self.assertLessEqual(found.stats.characters, RECALL_SCAN_CHARS)
        self.assertEqual(found.stats.scanned, len(newer))
        found = recall("What is the locker code 4417?", [*target, *newer[:-1]])
        self.assertEqual([index for index, _ in shown(found)], [0])

    def test_cancelling_stops_the_scan(self):
        calls = []

        def cancelled():
            calls.append(1)
            return len(calls) >= 2

        messages = [{"role": "user", "content": f"note {number}"} for number in range(1000)]
        with self.assertRaises(ReplyCancelled):
            recall("Where does my sister live?", messages, cancelled=cancelled)
        self.assertEqual(len(calls), 2)

    def test_not_cancelled_is_asked_and_finishes(self):
        asked = []
        recall("Where does my sister live?", chat(*filler(100)), cancelled=lambda: asked.append(1) or False)
        self.assertTrue(asked)

    def test_stats_record_what_the_scan_did(self):
        messages = chat("My sister lives in Lisbon.", "Lovely.", *filler(5))
        found = recall("Where does my sister live?", messages)
        self.assertIsInstance(found.stats, RecallStats)
        self.assertEqual(found.stats.scanned, len(messages))
        self.assertEqual(found.stats.characters, sum(len(message["content"]) for message in messages))
        self.assertGreaterEqual(found.stats.candidates, 1)
        self.assertGreaterEqual(found.stats.milliseconds, 0)
        found.render()
        self.assertEqual((found.stats.spans, found.stats.indices), (1, [0]))
        self.assertGreater(found.stats.tokens, 0)

    def test_a_miss_still_reports_the_scan(self):
        found = recall("Where does my sister live?", chat(*filler(5)))
        self.assertEqual((found.stats.spans, found.stats.scanned), (0, 10))


if __name__ == "__main__":
    unittest.main()
