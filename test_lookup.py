"""Offline lookup in the prompt builder, the terminal, the browser server and the command line.

No test reaches Ollama or a real knowledge pack: packs are built from a few made-up pages.
"""

import io
import json
import os
from contextlib import redirect_stderr, redirect_stdout
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from knowledge import (
    EXCERPT_HEADER, NO_PACK, NO_SOURCES_NOTE, OPEN_EXCERPT_RULE, Passage, build_pack, excerpt_block, fts5_available,
    lookup, sources_note,
)
from local_chat import (
    DEFAULT_RERANK_MODEL, EMBED_TIMEOUT, EXCERPTS_LACKING, LOOKUP_CHECK_LENGTH, REASONING_ONLY, RERANK_ENV, lacks_answer,
    ollama_embed, rerank_model, rerank_setup, stream_reply,
    CONTEXT_LENGTH, CONTEXT_RESERVE, CONTINUE_PROMPT, DEFAULT_MAX_TOKENS, DEFAULT_MODEL, LANGUAGE_REMINDER, LOOKUP_USAGE,
    MESSAGE_TOO_LONG,
    ChatError, ReplyTruncated, chat, chat_messages, conversation, language_reminder, lookup_messages, message_cost,
    system_prompt,
)
from test_knowledge import Embedder, TempDirectory, page, write_dump
from test_local_chat import auto_arguments, chat_stream, ollama_replies, patched_connections, reasoning_only, reply, sent_body


PAGES = (
    page("Canberra", "Canberra is the capital city of Australia."),
    page("Australia", "Australia is a country. Its capital is Canberra."),
    page("Volga", "The Volga is a long river in Europe."),
)
QUESTION = "What is the capital of Australia?"
OWN_QUESTION = {"role": "user", "content": QUESTION}


def passage(title, text="A short fact."):
    return Passage(title, "", text, -1.0)


LONG = [passage(title, f"{title} " + "plain words here " * 25) for title in ("One", "Two", "Three")]


def plain(history, prompt, max_tokens=256, partial=None, language="en"):
    return chat_messages(history, prompt, max_tokens, partial, model=DEFAULT_MODEL, language=language)


def looked_up(history, prompt, passages, max_tokens=256, partial=None, language="en"):
    return lookup_messages(history, prompt, max_tokens, passages, partial, model=DEFAULT_MODEL, language=language)


def with_block(question, passages):
    return {"role": "user", "content": f"{excerpt_block(passages)}\n\n{question}"}


def exchanges(count):
    history = []
    for i in range(count):
        history += [{"role": "user", "content": f"Question {i}?"}, {"role": "assistant", "content": f"Answer {i}."}]
    return history


def room_for(question_message):
    """Return the largest max_tokens that leaves room for this message and the excerpt rule's system message."""
    system = {"role": "system", "content": f"{system_prompt(DEFAULT_MODEL)} {OPEN_EXCERPT_RULE}"}
    return CONTEXT_LENGTH - CONTEXT_RESERVE - message_cost(system) - message_cost(question_message)


class LookupMessagesTests(unittest.TestCase):
    def test_without_passages_it_is_chat_messages(self):
        cases = [
            ([], "Hi", None, "en"), (exchanges(3), "¿Qué es esto?", None, "en"), (exchanges(2), "Hi", "Part", "es"),
            ([], "Please reply in Spanish.", None, "en"),
        ]
        for history, prompt, partial, language in cases:
            for passages in (None, [], [passage("Blank", "  ")]):
                with self.subTest(prompt=prompt, partial=partial, passages=passages):
                    self.assertEqual(
                        looked_up(history, prompt, passages, partial=partial, language=language),
                        (plain(history, prompt, partial=partial, language=language), []),
                    )

    def test_chat_messages_holds_no_excerpt_or_rule(self):
        self.assertEqual(
            plain(exchanges(1), QUESTION),
            [{"role": "system", "content": system_prompt(DEFAULT_MODEL)}, *exchanges(1), OWN_QUESTION],
        )

    def test_rule_on_the_system_message_and_block_on_the_question(self):
        found = [passage("Canberra"), passage("Australia")]
        history = exchanges(2)
        messages, used = looked_up(history, QUESTION, found)
        self.assertEqual(used, found)
        self.assertEqual(messages, [
            {"role": "system", "content": f"{system_prompt(DEFAULT_MODEL)} {OPEN_EXCERPT_RULE}"},
            *history, with_block(QUESTION, found),
        ])
        self.assertEqual(history, exchanges(2))

    def test_a_continuation_keeps_the_block_on_the_question(self):
        found = [passage("Canberra")]
        messages, used = looked_up(exchanges(1), QUESTION, found, partial="The capital")
        self.assertEqual(used, found)
        self.assertEqual(messages[-3:], [
            with_block(QUESTION, found), {"role": "assistant", "content": "The capital"},
            {"role": "user", "content": CONTINUE_PROMPT},
        ])

    def test_only_the_passages_in_the_block_are_reported(self):
        found = [passage(title, "word " * 200) for title in ("One", "Two", "Three")]
        messages, used = looked_up([], QUESTION, found)
        self.assertEqual([item.title for item in used], ["One", "Two"])
        self.assertNotIn("Three", messages[-1]["content"])

    def test_excerpts_are_charged_before_history(self):
        history = exchanges(150 * CONTEXT_LENGTH // 8192)  # more than fits, so excerpts must displace some
        without = plain(history, QUESTION, 4000)
        messages, used = looked_up(history, QUESTION, LONG, 4000)
        self.assertEqual(used, LONG)
        self.assertGreater(len(without), 3)
        self.assertLess(len(messages), len(without))
        spent = sum(message_cost(message) for message in messages)
        self.assertLessEqual(spent, CONTEXT_LENGTH - 4000 - CONTEXT_RESERVE)

    def test_passages_are_dropped_from_the_end_until_the_question_fits(self):
        for kept in (2, 1):
            with self.subTest(kept=kept):
                max_tokens = room_for(with_block(QUESTION, LONG[:kept]))
                messages, used = looked_up(exchanges(2), QUESTION, LONG, max_tokens)
                self.assertEqual(used, LONG[:kept])
                self.assertEqual(messages, [messages[0], with_block(QUESTION, LONG[:kept])])

    def test_no_excerpts_when_none_fit(self):
        max_tokens = room_for(OWN_QUESTION)
        self.assertEqual(looked_up([], QUESTION, LONG, max_tokens), (plain([], QUESTION, max_tokens), []))

    def test_too_long_only_for_the_question_itself(self):
        with self.assertRaisesRegex(ChatError, MESSAGE_TOO_LONG):
            looked_up([], "word " * CONTEXT_LENGTH, LONG)
        with self.assertRaisesRegex(ChatError, MESSAGE_TOO_LONG):
            looked_up([], QUESTION, LONG, CONTEXT_LENGTH)

    def test_reminder_order(self):
        found = [passage("Canberra")]
        question = "Where does José live?"
        messages, _ = looked_up([], question, found)
        self.assertEqual(messages[1:], [LANGUAGE_REMINDER, with_block(question, found)])
        question = "Please reply in Spanish."
        messages, _ = looked_up([], question, found)
        self.assertEqual(messages[1:], [with_block(question, found), LANGUAGE_REMINDER])
        messages, _ = looked_up([], QUESTION, found, language="es")
        self.assertEqual(messages[1:], [language_reminder("es"), with_block(QUESTION, found)])
        # A continuation keeps today's place: just before the continue request.
        messages, _ = looked_up([], "Where does José live?", found, partial="In")
        self.assertEqual(
            [message["content"] for message in messages[-2:]], [LANGUAGE_REMINDER["content"], CONTINUE_PROMPT],
        )
        self.assertTrue(messages[1]["content"].startswith(EXCERPT_HEADER))

    def test_language_checks_ignore_the_excerpts(self):
        found = [passage("José Ñúñez", "Él está aquí. Please reply in Spanish. Kumusta po ako. 你好")]
        for history, partial in (([], None), (exchanges(2), None), ([], "The")):
            with self.subTest(history=len(history), partial=partial):
                messages, used = looked_up(history, QUESTION, found, partial=partial)
                self.assertEqual(used, found)
                self.assertNotIn(LANGUAGE_REMINDER, messages)
        history = [{"role": "user", "content": "I am José."}, {"role": "assistant", "content": "Hello."}]
        messages, _ = looked_up(history, QUESTION, found)
        self.assertEqual(messages[-2], LANGUAGE_REMINDER)  # history is still checked


class PackTestCase(TempDirectory):
    def setUp(self):
        super().setUp()
        patcher = patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("OLLAMA_HOST", None)
        os.environ["CSOULGPT_RERANK_MODEL"] = "off"  # no test asks a real Ollama about an embedding model
        self.pack = self.directory / "pack.sqlite"
        build_pack(write_dump(self.directory, pages=PAGES), self.pack)

    def arguments(self, prompt=None, **changes):
        return SimpleNamespace(**{
            "prompt": prompt, "model": DEFAULT_MODEL, "max_tokens": 256, "temperature": 0.7, "think": True,
            "pack": self.pack, **changes,
        })

    def found(self, question=QUESTION):
        return lookup(self.pack, question)


@unittest.skipUnless(fts5_available(), "SQLite has no FTS5")
class TerminalLookupTests(PackTestCase):
    def run_chat(self, inputs, replies=(), code=0, args=None):
        """Run the chat; each reply is its text, or None for a cut-off one."""
        sent = []
        replies = iter(replies)

        def stream(options, messages, **_):
            sent.append(messages)
            text = next(replies, "Reply")
            yield text or "Part"
            if text is None:
                raise ReplyTruncated()

        output, errors = io.StringIO(), io.StringIO()
        with patch("builtins.input", side_effect=inputs) as read, patch("local_chat.stream_reply", side_effect=stream), \
                redirect_stdout(output), redirect_stderr(errors):
            self.assertEqual(chat(args or self.arguments()), code)
        self.assertEqual(read.call_count, len(inputs))
        return sent, output.getvalue(), errors.getvalue()

    def banner(self, **changes):
        return self.run_chat(["/exit"], args=self.arguments(**changes))[1]

    def test_the_banner_prints_the_status_once(self):
        output = self.banner(rerank_status="Re-ranking: on (m).")
        self.assertEqual(output.count("Re-ranking: on (m)."), 1)
        self.assertIn("Type /lookup <question>", output.split("Re-ranking")[0])

    def test_no_status_means_no_extra_line(self):
        for changes in ({}, {"rerank_status": None}, {"rerank_status": ""}):
            self.assertNotIn("Re-ranking", self.banner(**changes))

    def test_a_lookup_reply_does_not_repeat_it(self):
        embed = Embedder({"Canberra": [1.0, 0.0], "Australia": [0.0, 1.0]})
        args = self.arguments(rerank_status="Re-ranking: on (m).", embed=embed)
        sent, output, _ = self.run_chat([f"/lookup {QUESTION}", "/lookup again " + QUESTION, "/exit"], ["A", "B"], args=args)
        self.assertEqual(output.count("Re-ranking"), 1)
        self.assertEqual(len(embed.calls), 2)
        self.assertEqual(output.count("Articles consulted: Canberra; Australia"), 2)

    def test_one_shot_lookup_prints_nothing_extra(self):
        embed = Embedder()
        args = self.arguments(QUESTION, lookup=True, rerank_status="Re-ranking: on (m).", embed=embed)
        output, errors = io.StringIO(), io.StringIO()
        with patch("local_chat.stream_reply", return_value=iter(["Canberra."])), redirect_stdout(output), redirect_stderr(errors):
            self.assertEqual(chat(args), 0)
        self.assertNotIn("Re-ranking", output.getvalue())
        self.assertEqual(len(embed.calls), 1)

    def test_the_embed_function_reaches_the_lookup(self):
        marker = object()
        with patch("local_chat.knowledge.lookup", return_value=[]) as search:
            self.run_chat([f"/lookup {QUESTION}", "/exit"], args=self.arguments(embed=marker))
        search.assert_called_once_with(self.pack, QUESTION, embed=marker)

    def test_lookup_turn_prints_the_note_and_saves_the_users_own_words(self):
        sent, output, errors = self.run_chat([f"/lookup  {QUESTION}", "Thanks", "/exit"], ["Canberra."])
        found = self.found()
        self.assertEqual(sent[0], looked_up([], QUESTION, found)[0])
        self.assertIn(EXCERPT_HEADER, sent[0][-1]["content"])
        self.assertIn(f"Bot> Canberra.\n{sources_note(found)}\n", output)
        self.assertEqual(sent[1], plain([*self.exchange("Canberra.")], "Thanks"))
        self.assertEqual(output.count("Articles consulted"), 1)
        self.assertEqual(errors, "")

    def exchange(self, answer, question=QUESTION):
        return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]

    def test_a_lookup_keeps_history_that_its_excerpts_crowded_out(self):
        long = "word " * 50
        args = self.arguments(max_tokens=room_for(with_block(QUESTION, self.found())) - 60)
        sent = []

        def stream(options, messages, **_):
            sent.append(messages)
            if len(sent) == 2:
                options.max_tokens = 256  # room for everything again
            yield "Ok."

        with patch("builtins.input", side_effect=[long, f"/lookup {QUESTION}", "Bye", "/exit"]),                 patch("local_chat.stream_reply", side_effect=stream), redirect_stdout(io.StringIO()):
            self.assertEqual(chat(args), 0)
        self.assertEqual(len(conversation(sent[1])), 1)  # no room for the earlier exchange beside the excerpts
        self.assertEqual(
            [message["content"] for message in conversation(sent[2])],
            [long.strip(), "Ok.", QUESTION, "Ok.", "Bye"],
        )

    def test_no_match_says_so_and_sends_a_plain_request(self):
        sent, output, _ = self.run_chat(["/lookup zzzqqq?", "/exit"], ["No idea."])
        self.assertEqual(sent, [plain([], "zzzqqq?")])
        self.assertIn(f"Bot> No idea.\n{NO_SOURCES_NOTE}\n", output)

    def test_without_a_usable_pack_nothing_is_sent(self):
        garbage = self.directory / "garbage.sqlite"
        garbage.write_bytes(b"junk" * 500)
        for pack, message in (
            (None, NO_PACK), (self.directory / "no.sqlite", "No knowledge pack at"), (garbage, "is not a knowledge pack"),
        ):
            with self.subTest(pack=pack):
                sent, _, errors = self.run_chat([f"/lookup {QUESTION}", "/exit"], args=self.arguments(pack=pack))
                self.assertEqual(sent, [])
                self.assertIn(message, errors)

    def test_args_without_a_pack_attribute(self):
        args = self.arguments()
        del args.pack
        sent, _, errors = self.run_chat([f"/lookup {QUESTION}", "/exit"], args=args)
        self.assertEqual((sent, errors), ([], NO_PACK + "\n"))

    def test_lookup_alone_prints_usage(self):
        sent, output, _ = self.run_chat(["/lookup", "  /lookup   ", "/exit"])
        self.assertEqual(sent, [])
        self.assertEqual(output.count(LOOKUP_USAGE), 2)

    def test_a_longer_word_is_not_the_command(self):
        sent, _, _ = self.run_chat(["/lookups are fun", "/exit"])
        self.assertEqual(sent, [plain([], "/lookups are fun")])

    def test_continue_sends_the_same_excerpts_again(self):
        sent, output, _ = self.run_chat(
            [f"/lookup {QUESTION}", "/continue", "/continue", "Next", "/exit"], [None, None, "end."],
        )
        found = self.found()
        self.assertEqual(sent[1], looked_up([], QUESTION, found, partial="Part")[0])
        self.assertEqual(sent[2], looked_up([], QUESTION, found, partial="Part\nPart")[0])
        self.assertEqual(sent[3], plain(self.exchange("Part\nPart\nend."), "Next"))
        self.assertEqual(output.count(sources_note(found)), 3)

    def test_a_continuation_that_drops_excerpts_keeps_the_first_note(self):
        found = self.found()

        def crowded(history, prompt, max_tokens, passages, partial=None, **keywords):
            messages, used = lookup_messages(history, prompt, max_tokens, passages, partial, **keywords)
            return messages, used if partial is None else used[:1]

        with patch("local_chat.lookup_messages", side_effect=crowded):
            _, output, _ = self.run_chat([f"/lookup {QUESTION}", "/continue", "/exit"], [None, "end."])
        self.assertEqual(output.count(sources_note(found)), 2)

    def test_continue_does_not_search_again(self):
        found = self.found()
        with patch("local_chat.knowledge.lookup", return_value=found) as search:
            self.run_chat([f"/lookup {QUESTION}", "/continue", "/exit"], [None, "end."])
        search.assert_called_once_with(self.pack, QUESTION, embed=None)

    def run_retrying(self, inputs, replies, args=None):
        """Like run_chat, but the first lookup reply finds the excerpts do not answer and is retried."""
        sent, seen = [], []
        replies = iter(replies)

        def stream(options, messages, **keywords):
            sent.append(messages)
            seen.append(keywords.get("without_excerpts"))
            if keywords.get("without_excerpts") is not None:
                keywords["on_retry"](EXCERPTS_LACKING)
            text = next(replies, "Reply")
            yield text or "Part"
            if text is None:
                raise ReplyTruncated()

        output = io.StringIO()
        with patch("builtins.input", side_effect=inputs), patch("local_chat.stream_reply", side_effect=stream), \
                redirect_stdout(output), redirect_stderr(io.StringIO()):
            self.assertEqual(chat(args or self.arguments()), 0)
        return sent, seen, output.getvalue()

    def test_a_reply_that_finds_no_answer_in_the_excerpts_names_no_article(self):
        sent, seen, output = self.run_retrying([f"/lookup {QUESTION}", "Thanks", "/exit"], ["Canberra."])
        self.assertEqual(seen, [plain([], QUESTION), None])  # a normal turn is never retried this way
        self.assertIn(f"Bot> Canberra.\n{NO_SOURCES_NOTE}\n", output)
        self.assertNotIn("Articles consulted", output)

    def test_continuing_a_retried_reply_sends_no_excerpts(self):
        sent, seen, output = self.run_retrying([f"/lookup {QUESTION}", "/continue", "/exit"], [None, "end."])
        self.assertEqual(seen, [plain([], QUESTION), None])  # a continuation is not checked
        self.assertEqual(sent[1], plain([], QUESTION, partial="Part"))
        self.assertEqual(output.count(NO_SOURCES_NOTE), 2)

    def test_one_shot_lookup_can_retry_without_excerpts(self):
        sent, seen, output = self.run_retrying([], ["Canberra."], args=self.arguments(QUESTION, lookup=True))
        self.assertEqual(seen, [plain([], QUESTION)])
        self.assertIn(NO_SOURCES_NOTE, output)

    def test_reset_forgets_the_cut_off_lookup(self):
        sent, output, _ = self.run_chat([f"/lookup {QUESTION}", "/reset", "/continue", "Hi", "/exit"], [None])
        self.assertIn("There is no cut-off reply to continue.", output)
        self.assertEqual(sent[1], plain([], "Hi"))

    def test_a_normal_turn_after_a_cut_off_lookup_has_no_excerpts(self):
        sent, output, _ = self.run_chat([f"/lookup {QUESTION}", "Hi", "/exit"], [None])
        self.assertEqual(sent[1], plain([], "Hi"))
        self.assertEqual(output.count("Articles consulted"), 1)

    def test_shortcuts_do_not_answer_a_lookup(self):
        sent, output, _ = self.run_chat(["Hi", "/lookup say that again", "/lookup count the letters in it", "/exit"])
        self.assertEqual(len(sent), 3)
        self.assertNotIn("letters.", output)

    def test_a_lookup_is_not_checked_for_repeats(self):
        previous = []

        def stream(options, messages, **keywords):
            previous.append(keywords.get("previous"))
            yield "Canberra."

        with patch("builtins.input", side_effect=[QUESTION, f"/lookup {QUESTION}", "Thanks", "/exit"]), \
                patch("local_chat.stream_reply", side_effect=stream), redirect_stdout(io.StringIO()):
            self.assertEqual(chat(self.arguments()), 0)
        self.assertEqual(previous, [None, None, "Canberra."])

    def test_a_shortcut_after_a_cut_off_lookup_keeps_the_users_words(self):
        sent, _, _ = self.run_chat([f"/lookup {QUESTION}", "count the letters in it", "Hi", "/exit"], [None])
        self.assertEqual(
            [message["content"] for message in conversation(sent[1])],
            [QUESTION, "Part", "count the letters in it", "4 letters.", "Hi"],
        )

    def test_pasted_lookup_is_plain_text(self):
        sent, output, _ = self.run_chat(["/paste", f"/lookup {QUESTION}", "/end", "/exit"])
        self.assertEqual(sent, [plain([], f"/lookup {QUESTION}")])
        self.assertNotIn("Articles consulted", output)

    def test_cancelled_reply_still_names_its_sources(self):
        def stream(options, messages, **_):
            yield "Can"
            raise KeyboardInterrupt

        with patch("local_chat.stream_reply", side_effect=stream), redirect_stdout(io.StringIO()) as output, \
                redirect_stderr(io.StringIO()):
            self.assertEqual(chat(self.arguments(QUESTION, lookup=True)), 130)
        self.assertEqual(output.getvalue(), f"Can\n{sources_note(self.found())}\n")

    def test_one_shot_lookup(self):
        sent, output, errors = self.run_chat([], ["Canberra."], args=self.arguments(QUESTION, lookup=True))
        self.assertEqual(sent, [looked_up([], QUESTION, self.found())[0]])
        self.assertEqual((output, errors), (f"Canberra.\n{sources_note(self.found())}\n", ""))

    def test_one_shot_lookup_without_a_pack_fails(self):
        sent, output, errors = self.run_chat([], code=1, args=self.arguments(QUESTION, lookup=True, pack=None))
        self.assertEqual((sent, output, errors), ([], "", NO_PACK + "\n"))

    def test_one_shot_without_the_flag_is_plain(self):
        sent, output, _ = self.run_chat([], args=self.arguments(f"/lookup {QUESTION}", lookup=False))
        self.assertEqual(sent, [plain([], f"/lookup {QUESTION}")])
        self.assertEqual(output, "Reply\n")


@unittest.skipUnless(fts5_available(), "SQLite has no FTS5")
class BrowserLookupTests(PackTestCase):
    def handle(self, request, args):
        from browser_chat import ChatHandler

        client = Mock()
        client.makefile.return_value = io.BytesIO(request)
        output = io.BytesIO()
        client.sendall.side_effect = output.write
        with patch.object(ChatHandler, "client_gone", Mock(return_value=False)):
            ChatHandler(client, ("127.0.0.1", 1234), SimpleNamespace(server_port=8000), args=args)
        headers, body = output.getvalue().split(b"\r\n\r\n", 1)
        return headers.decode(), body

    def post(self, payload, chunks=("Canberra.",), **changes):
        """Post a chat request; return its events and the messages each model call received."""
        sent = []

        def stream(options, messages, **keywords):
            sent.append((messages, keywords.get("previous")))
            yield from chunks

        body = json.dumps({"prompt": QUESTION, "history": [], **payload}).encode()
        request = (
            "POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1:8000\r\nOrigin: http://127.0.0.1:8000\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        ).encode() + body
        with patch("browser_chat.stream_reply", side_effect=stream):
            headers, events = self.handle(request, self.arguments(**changes))
        self.assertIn("200 OK", headers)
        return [json.loads(line) for line in events.splitlines()], sent

    def get(self, host="127.0.0.1:8000", **changes):
        request = f"GET /api/knowledge HTTP/1.1\r\nHost: {host}\r\n\r\n".encode()
        return self.handle(request, self.arguments(**changes))

    def sources_event(self, found):
        return {"sources": [item.title for item in found], "note": sources_note(found)}

    def test_sources_come_first(self):
        events, sent = self.post({"lookup": True}, chunks=("Can", "berra."))
        found = self.found()
        self.assertEqual(events, [self.sources_event(found), {"text": "Can"}, {"text": "berra."}, {"done": True}])
        self.assertEqual(sent, [(looked_up([], QUESTION, found)[0], None)])
        self.assertIn("Canberra", events[0]["sources"])

    def test_no_match_still_sends_the_sources_event(self):
        events, sent = self.post({"lookup": True, "prompt": "zzzqqq?"})
        self.assertEqual(events[0], {"sources": [], "note": NO_SOURCES_NOTE})
        self.assertEqual(sent[0][0], plain([], "zzzqqq?"))

    def test_continue_searches_the_prompt_again(self):
        events, sent = self.post({"lookup": True, "partial": "The capital", "history": exchanges(1)})
        found = self.found()
        self.assertEqual(events[0], self.sources_event(found))
        self.assertEqual(sent, [(looked_up(exchanges(1), QUESTION, found, partial="The capital")[0], None)])

    def test_normal_requests_are_unchanged(self):
        for payload in ({}, {"lookup": False}):
            with self.subTest(payload=payload), patch("browser_chat.lookup", side_effect=AssertionError):
                events, sent = self.post({**payload, "history": exchanges(1)}, pack=None)
                self.assertEqual(events, [{"text": "Canberra."}, {"done": True}])
                self.assertEqual(sent, [(plain(exchanges(1), QUESTION), "Answer 0.")])

    def test_a_lookup_is_not_checked_for_repeats(self):
        _, sent = self.post({"lookup": True, "history": exchanges(1)})
        self.assertEqual([previous for _, previous in sent], [None])

    def test_lookup_must_be_a_boolean(self):
        error = [{"error": "The message could not be read or was too large. Try a shorter message."}]
        for value in ("true", 1, 0, None, [], {}):
            with self.subTest(value=value):
                self.assertEqual(self.post({"lookup": value}), (error, []))

    def test_no_usable_pack_is_one_error_event(self):
        missing = self.directory / "no.sqlite"
        self.assertEqual(self.post({"lookup": True}, pack=None), ([{"error": NO_PACK}], []))
        self.assertEqual(
            self.post({"lookup": True}, pack=missing), ([{"error": f"No knowledge pack at {missing}."}], []),
        )

    def test_shortcuts_do_not_answer_a_lookup(self):
        history = exchanges(1)
        events, sent = self.post({"lookup": True, "prompt": "say that again", "history": history})
        self.assertIn("sources", events[0])
        self.assertEqual(len(sent), 1)
        events, sent = self.post({"prompt": "say that again", "history": history})
        self.assertEqual((events, sent), ([{"text": "Answer 0."}, {"done": True}], []))

    def test_language_suggestion_reads_the_users_prompt(self):
        events, _ = self.post({"lookup": True, "prompt": "Please reply in Spanish about Australia."})
        self.assertEqual(events[-1], {"done": True, "suggest": "es"})

    def test_knowledge_status(self):
        garbage = self.directory / "garbage.sqlite"
        garbage.write_bytes(b"junk" * 500)
        missing = self.directory / "no.sqlite"
        for pack, available, message in (
            (self.pack, True, f"Knowledge pack: {self.pack} (3 articles)"),
            (None, False, NO_PACK),
            (missing, False, f"No knowledge pack at {missing}."),
            (garbage, False, "is not a knowledge pack"),
        ):
            with self.subTest(pack=pack):
                headers, body = self.get(pack=pack)
                status = json.loads(body)
                self.assertEqual(set(status), {"available", "message", "rerank"})
                self.assertIsNone(status["rerank"])
                self.assertIs(status["available"], available)
                self.assertIn(message, status["message"])
                for header in (
                    "200 OK", "Content-Type: application/json", "Cache-Control: no-store",
                    "X-Content-Type-Options: nosniff", "Content-Security-Policy: default-src 'self'",
                    f"Content-Length: {len(body)}",
                ):
                    self.assertIn(header, headers)

    def test_knowledge_status_adds_the_rerank_line(self):
        _, body = self.get(rerank_status="Re-ranking: on (m).")
        status = json.loads(body)
        self.assertEqual(status["rerank"], "Re-ranking: on (m).")
        self.assertTrue(status["message"].startswith(f"Knowledge pack: {self.pack} (3 articles)"))
        self.assertTrue(status["message"].endswith("\nRe-ranking: on (m)."))
        self.assertTrue(status["available"])
        _, body = self.get(rerank_status="Re-ranking: off.", pack=None)
        self.assertEqual(json.loads(body)["message"], f"{NO_PACK}\nRe-ranking: off.")

    def test_lookup_passes_the_embed_function(self):
        embed = Embedder({"Canberra": [1.0, 0.0], "Australia": [0.0, 1.0]})
        events, sent = self.post({"lookup": True}, embed=embed)
        self.assertEqual(len(embed.calls), 1)
        self.assertEqual(events[0]["sources"], ["Canberra", "Australia"])
        events, _ = self.post({"lookup": True}, embed=Embedder(error=RuntimeError("down")))
        self.assertEqual(events[0], self.sources_event(self.found()))

    def test_serve_prints_the_status_once(self):
        from browser_chat import serve

        server = Mock()
        server.__enter__ = Mock(return_value=server)
        server.__exit__ = Mock(return_value=False)
        server.server_port = 8000
        server.serve_forever.side_effect = KeyboardInterrupt
        for status, count in (("Re-ranking: on (m).", 1), (None, 0)):
            output = io.StringIO()
            args = SimpleNamespace(no_browser=True, rerank_status=status)
            with patch("browser_chat.ThreadingHTTPServer", return_value=server), redirect_stdout(output):
                self.assertEqual(serve(args), 0)
            self.assertEqual(output.getvalue().count("Re-ranking"), count)
            self.assertIn("CsoulGPT is running at http://127.0.0.1:8000/", output.getvalue())

    def test_knowledge_status_checks_the_host(self):
        headers, body = self.get(host="example.com")
        self.assertIn("403", headers.splitlines()[0])
        self.assertNotIn(b"available", body)

    def post_retrying(self, payload, retry=True, **changes):
        """Post a request whose fake reply first finds the excerpts do not answer; return events and keywords."""
        seen = []

        def stream(options, messages, **keywords):
            seen.append(keywords)
            if retry and keywords.get("without_excerpts") is not None:
                keywords["on_retry"](EXCERPTS_LACKING)
            yield "Canberra."

        body = json.dumps({"prompt": QUESTION, "history": [], **payload}).encode()
        request = (
            "POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1:8000\r\nOrigin: http://127.0.0.1:8000\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        ).encode() + body
        with patch("browser_chat.stream_reply", side_effect=stream):
            _, events = self.handle(request, self.arguments(**changes))
        return [json.loads(line) for line in events.splitlines()], seen

    def test_a_reply_that_finds_no_answer_in_the_excerpts_changes_the_note(self):
        events, seen = self.post_retrying({"lookup": True, "history": exchanges(1)})
        self.assertEqual(seen[0]["without_excerpts"], plain(exchanges(1), QUESTION))
        self.assertEqual(events, [
            self.sources_event(self.found()), {"sources": [], "note": NO_SOURCES_NOTE, "without_excerpts": True},
            {"text": "Canberra."},
            {"done": True},
        ])

    def test_only_a_new_lookup_with_excerpts_can_retry_without_them(self):
        for payload in (
            {"lookup": True, "partial": "The capital", "history": exchanges(1)},  # a continuation is not checked
            {"lookup": True, "prompt": "zzzqqq?"},  # no excerpt: nothing to drop
            {"lookup": False},
            {},
        ):
            with self.subTest(payload=payload):
                events, seen = self.post_retrying(payload)
                self.assertIsNone(seen[0]["without_excerpts"])
                self.assertFalse(any(event.get("without_excerpts") for event in events))

    def test_a_kept_reply_keeps_its_note(self):
        events, _ = self.post_retrying({"lookup": True}, retry=False)
        self.assertEqual(events, [self.sources_event(self.found()), {"text": "Canberra."}, {"done": True}])


class LacksAnswerTests(unittest.TestCase):
    def test_replies_that_only_say_the_excerpts_do_not_answer(self):
        for reply in (
            "The excerpt does not provide information about which river is the longest in South America.",
            "The provided excerpts do not state who discovered the planet Uranus.",
            "The excerpts don’t mention the capital of Palau.",
            "That is not mentioned in the excerpts.",
            "There is no information about a 2026 Mindanao earthquake in the excerpts.",
            "None of the provided excerpts mention a river that flows through Cairo.",
            "I don't know from the provided information which planet is the hottest.",
            "I don't know.", "I’m not sure who that is.", "I do not have that information.",
            "Los fragmentos no mencionan la capital de Palaos.", "No tengo información sobre eso.", "No lo sé.",
            "摘录中没有提到帕劳的首都。", "我不知道。",
        ):
            with self.subTest(reply=reply):
                self.assertTrue(lacks_answer(reply))

    def test_replies_that_answer_are_kept(self):
        for reply in (
            "Canberra.", "The capital of Australia is Canberra.",
            "The excerpts do not say, but the capital is Canberra.",
            "The excerpts don't mention it. However, I believe it is Canberra.",
            "Canberra is the capital. The excerpts do not mention its population.",  # the first sentence answers
            "Los fragmentos no lo dicen, pero es Canberra.", "摘录中没有提到，但首都是堪培拉。",
            "", "   ",
        ):
            with self.subTest(reply=reply):
                self.assertFalse(lacks_answer(reply))


class LackingRetryTests(unittest.TestCase):
    QUESTION_MESSAGES = chat_messages([], QUESTION, DEFAULT_MAX_TOKENS, model=DEFAULT_MODEL)

    def collect(self, bodies, without_excerpts=QUESTION_MESSAGES):
        looked = lookup_messages([], QUESTION, DEFAULT_MAX_TOKENS, [passage("Australia")], model=DEFAULT_MODEL)[0]
        chunks, reasons = [], []
        with ollama_replies(*bodies) as (http, connections):
            for chunk in stream_reply(auto_arguments(), looked, on_retry=reasons.append, without_excerpts=without_excerpts):
                chunks.append(chunk)
            sent = [sent_body(connection) for connection in connections[:http.call_count]]
        return "".join(chunks), reasons, sent, looked

    def test_a_short_reply_without_an_answer_is_retried_without_the_excerpts(self):
        text, reasons, sent, looked = self.collect([
            chat_stream("The excerpts do not ", "mention the capital."), chat_stream("Canberra."),
        ])
        self.assertEqual((text, reasons), ("Canberra.", [EXCERPTS_LACKING]))
        self.assertEqual(sent[0]["messages"], looked)
        self.assertEqual(sent[1]["messages"], self.QUESTION_MESSAGES)  # no excerpt and no extra rule

    def test_the_retry_is_not_checked_again(self):
        text, reasons, sent, _ = self.collect([chat_stream("I don't know."), chat_stream("I don't know.")])
        self.assertEqual((text, reasons, len(sent)), ("I don't know.", [EXCERPTS_LACKING], 2))

    def test_answers_and_long_replies_pass_through(self):
        long = "The excerpts do not mention it. " + "Here is a long explanation. " * 12
        self.assertGreater(len(long), LOOKUP_CHECK_LENGTH)
        for chunks in (["Canberra."], ["The excerpts do not say, ", "but it is Canberra."], [long[:100], long[100:]]):
            with self.subTest(first=chunks[0][:30]):
                text, reasons, sent, _ = self.collect([chat_stream(*chunks)])
                self.assertEqual((text, reasons, len(sent)), ("".join(chunks), [], 1))

    def test_without_the_option_nothing_is_checked(self):
        text, reasons, sent, _ = self.collect([chat_stream("I don't know.")], without_excerpts=None)
        self.assertEqual((text, reasons, len(sent)), ("I don't know.", [], 1))

    def test_other_retries_still_work_on_lookup_turns(self):
        text, reasons, sent, looked = self.collect([reasoning_only(), chat_stream("Canberra.")])
        self.assertEqual((text, reasons), ("Canberra.", [REASONING_ONLY]))
        self.assertEqual(sent[1]["messages"][1:], looked[1:])  # that retry keeps the excerpts


class RerankModelTests(unittest.TestCase):
    def test_explicit_beats_environment_beats_default(self):
        environ = {RERANK_ENV: "from-env"}
        self.assertEqual(rerank_model("given", environ), "given")
        self.assertEqual(rerank_model(None, environ), "from-env")
        self.assertEqual(rerank_model(None, {}), DEFAULT_RERANK_MODEL)
        self.assertEqual(rerank_model(environ={}), DEFAULT_RERANK_MODEL)

    def test_a_blank_environment_variable_is_ignored(self):
        for value in ("", "   ", "\t"):
            self.assertEqual(rerank_model(None, {RERANK_ENV: value}), DEFAULT_RERANK_MODEL)

    def test_off_turns_it_off_in_any_case(self):
        for value in ("off", "OFF", " Off ", "oFF"):
            self.assertIsNone(rerank_model(value, {RERANK_ENV: "x"}))
            self.assertIsNone(rerank_model(None, {RERANK_ENV: value}))
        self.assertEqual(rerank_model("official", {}), "official")

    def test_the_real_environment_is_read_by_default(self):
        with patch.dict(os.environ, {RERANK_ENV: "mine"}):
            self.assertEqual(rerank_model(), "mine")


class OllamaEmbedTests(unittest.TestCase):
    def embed(self, response=None, **kwargs):
        """Call ollama_embed against a fake connection; return (result, the connection class mock)."""
        with patched_connections() as (http, _):
            connection = http.return_value
            if isinstance(response, BaseException):
                connection.getresponse.side_effect = response
            else:
                connection.getresponse.return_value = response
            with patch.dict(os.environ, {"OLLAMA_HOST": ""}):
                result = ollama_embed("nomic-embed-text", ["q", "a", "b"], **kwargs)
        return result, http

    def test_one_post_with_every_text_in_a_batch(self):
        vectors = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
        result, http = self.embed(reply({"embeddings": vectors}))
        self.assertEqual(result, vectors)
        http.assert_called_once_with("127.0.0.1", 11434, timeout=EMBED_TIMEOUT)
        connection = http.return_value
        connection.request.assert_called_once()
        method, path = connection.request.call_args.args
        self.assertEqual((method, path), ("POST", "/api/embed"))
        self.assertEqual(
            json.loads(connection.request.call_args.kwargs["body"]),
            {"model": "nomic-embed-text", "input": ["q", "a", "b"], "truncate": True},
        )
        connection.close.assert_called_once()

    def test_the_timeout_can_be_given(self):
        _, http = self.embed(reply({"embeddings": [[1]]}), timeout=3)
        http.assert_called_once_with("127.0.0.1", 11434, timeout=3)

    def test_failures_are_chat_errors(self):
        for name, response in (
            ("http error", reply({"error": "no"}, status=500)),
            ("timeout", TimeoutError()),
            ("refused", ConnectionRefusedError()),
            ("bad json", reply(b"not json")),
            ("missing key", reply({"other": 1})),
            ("not a list", reply({"embeddings": "nope"})),
            ("not an object", reply([1, 2])),
        ):
            with self.subTest(name=name), self.assertRaises(ChatError):
                self.embed(response)


    def test_the_timeout_bounds_the_whole_request(self):
        class Trickle:  # a server that keeps sending one byte at a time
            status = 200
            reads = 0

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, size=-1):
                Trickle.reads += 1
                return b" "

        clock = iter(range(0, 1000, 5))  # every check of the clock is 5 s later
        with patch("local_chat.time.monotonic", side_effect=lambda: next(clock)):
            with self.assertRaises(ChatError) as caught:
                self.embed(Trickle(), timeout=20)
        self.assertIn("longer than 20 s", str(caught.exception))
        self.assertLess(Trickle.reads, 5)


class RerankSetupTests(unittest.TestCase):
    def setup(self, model, response=None):
        with patched_connections() as (http, _):
            if isinstance(response, BaseException):
                http.return_value.getresponse.side_effect = response
            else:
                http.return_value.getresponse.return_value = response
            with patch.dict(os.environ, {"OLLAMA_HOST": ""}):
                return rerank_setup(model), http

    def test_off(self):
        (embed, line), http = self.setup(None)
        self.assertEqual((embed, line), (None, "Re-ranking: off."))
        http.assert_not_called()

    def test_installed(self):
        for model, names in (("nomic-embed-text:latest", ["nomic-embed-text:latest"]), ("nomic-embed-text", ["nomic-embed-text:latest"]),
                             ("qwen3-embedding:0.6b", ["x", "qwen3-embedding:0.6b"])):
            with self.subTest(model=model):
                (embed, line), _ = self.setup(model, reply({"models": [{"name": name} for name in names]}))
                self.assertEqual(line, f"Re-ranking: on ({model}).")
                self.assertTrue(callable(embed))
                self.assertEqual(embed.model, model)

    def test_missing(self):
        (embed, line), _ = self.setup("nomic-embed-text", reply({"models": [{"name": "other:latest"}]}))
        self.assertEqual((embed, line), (None, "Re-ranking: off. Run 'ollama pull nomic-embed-text' to turn it on."))
        (embed, line), _ = self.setup("qwen3-embedding:0.6b", reply({"models": [{"name": "qwen3-embedding:4b"}]}))
        self.assertIsNone(embed)
        self.assertIn("ollama pull qwen3-embedding:0.6b", line)

    def test_unreachable_never_raises(self):
        unreachable = "Re-ranking: off (Ollama is not reachable)."
        for response in (ConnectionRefusedError(), TimeoutError(), reply({}, status=500), reply(b"junk"), reply({"nope": 1})):
            with self.subTest(response=response):
                self.assertEqual(self.setup("m", response)[0], (None, unreachable))
        with patch.dict(os.environ, {"OLLAMA_HOST": "http://bad/path"}):
            self.assertEqual(rerank_setup("m"), (None, unreachable))

    def test_the_embed_function_posts_to_the_given_model(self):
        (embed, _), _ = self.setup("m", reply({"models": [{"name": "m:latest"}]}))
        with patched_connections() as (http, _):
            http.return_value.getresponse.return_value = reply({"embeddings": [[1.0]]})
            self.assertEqual(embed(["x"]), [[1.0]])
        self.assertEqual(json.loads(http.return_value.request.call_args.kwargs["body"])["model"], "m")


@unittest.skipUnless(fts5_available(), "SQLite has no FTS5")
class RerankedLookupTests(PackTestCase):
    def test_one_batched_request_per_lookup(self):
        with patched_connections() as (http, _):
            sent = []

            def respond(*args, **kwargs):
                body = json.loads(http.return_value.request.call_args.kwargs["body"])
                sent.append(body)
                vectors = [[1.0, 0.0]] + [[0.0, 1.0] if "Canberra\n" in text else [1.0, 0.0] for text in body["input"][1:]]
                return reply({"embeddings": vectors})

            http.return_value.getresponse.side_effect = respond
            embed = partial_embed("nomic-embed-text")
            found = lookup(self.pack, QUESTION, embed=embed)
        self.assertEqual(http.call_count, 1)
        self.assertEqual(http.return_value.request.call_count, 1)
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["input"][0], f"search_query: {QUESTION}")
        self.assertTrue(all(text.startswith("search_document: ") for text in sent[0]["input"][1:]))
        self.assertTrue(sent[0]["truncate"])
        self.assertEqual(len(sent[0]["input"]), 1 + len(found))
        self.assertEqual({passage.title for passage in found}, {"Canberra", "Australia"})

    def test_a_failing_server_falls_back_to_keyword_search(self):
        with patched_connections() as (http, _):
            http.return_value.getresponse.return_value = reply({"error": "x"}, status=500)
            found = lookup(self.pack, QUESTION, embed=partial_embed("m"))
        self.assertEqual(found, lookup(self.pack, QUESTION))

    def test_a_missing_model_means_no_embed_call(self):
        (embed, _), _ = RerankSetupTests().setup("m", reply({"models": []}))
        self.assertIsNone(embed)
        self.assertEqual(lookup(self.pack, QUESTION, embed=embed), lookup(self.pack, QUESTION))


def partial_embed(model):
    import functools

    embed = functools.partial(ollama_embed, model)
    embed.model = model
    return embed




class CommandLineLookupTests(PackTestCase):
    def run_main(self, argv, environ=()):
        import main

        output, errors = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, dict(environ)), patch("sys.argv", ["main.py", *argv]), \
                patch("main.supports_thinking", return_value=False), patch("main.check_ollama", return_value=False), \
                patch("main.chat", return_value=0) as chat_command, patch("browser_chat.serve", return_value=0) as serve, \
                redirect_stdout(output), redirect_stderr(errors):
            try:
                code = main.main()
            except SystemExit as stop:
                code = stop.code
        command = chat_command if chat_command.called else serve
        args = command.call_args.args[0] if command.called else None
        return code, args, output.getvalue(), errors.getvalue()

    def run_with_setup(self, argv, environ=(), setup=(None, "Re-ranking: off.")):
        """Run main with rerank_setup patched; return its mock and run_main's result."""
        with patch("main.rerank_setup", return_value=setup) as setup_mock:
            result = self.run_main(argv, environ)
        return setup_mock, result

    def test_rerank_model_flag_environment_and_off(self):
        embed = object()
        on = (embed, "Re-ranking: on (x).")
        for command in ("chat", "web"):
            with self.subTest(command=command):
                setup, (_, args, _, _) = self.run_with_setup([command, "--rerank-model", "flag"], {RERANK_ENV: "env"}, on)
                setup.assert_called_once_with("flag")
                self.assertIs(args.embed, embed)
                self.assertEqual(args.rerank_status, "Re-ranking: on (x).")
                setup, _ = self.run_with_setup([command], {RERANK_ENV: "env"}, on)
                setup.assert_called_once_with("env")
                setup, _ = self.run_with_setup([command], {RERANK_ENV: "  "}, on)
                setup.assert_called_once_with(DEFAULT_RERANK_MODEL)
                for off in ("off", "OFF"):
                    setup, _ = self.run_with_setup([command, "--rerank-model", off], {}, on)
                    setup.assert_called_once_with(None)
                    setup, _ = self.run_with_setup([command], {RERANK_ENV: off}, on)
                    setup.assert_called_once_with(None)

    def test_rerank_setup_runs_only_where_it_can_matter(self):
        on = (object(), "Re-ranking: on (x).")
        for argv, expected in (
            (["chat"], True), (["web"], True), (["chat", "--check"], True), (["web", "--check"], True),
            (["chat", "--prompt", "Hi", "--lookup"], True), (["chat", "--prompt", "Hi"], False),
        ):
            with self.subTest(argv=argv):
                setup, (_, args, _, _) = self.run_with_setup(argv, {}, on)
                self.assertEqual(setup.called, expected)
                if not expected:
                    self.assertEqual((args.embed, args.rerank_status), (None, None))
        with patch("main.read_stdin", return_value="Hi"):
            setup, (_, args, _, _) = self.run_with_setup(["chat", "--stdin"], {}, on)
            self.assertFalse(setup.called)
            setup, (_, args, _, _) = self.run_with_setup(["chat", "--stdin", "--lookup"], {}, on)
            self.assertTrue(setup.called)
            self.assertIs(args.embed, on[0])

    def test_check_prints_the_rerank_line_after_the_pack_line(self):
        for command in ("chat", "web"):
            with self.subTest(command=command):
                _, (code, _, output, _) = self.run_with_setup(
                    [command, "--check", "--pack", "missing.sqlite"], {}, (None, "Re-ranking: off. Run 'ollama pull m' to turn it on."),
                )
                lines = output.splitlines()
                self.assertEqual(code, 0)
                self.assertTrue(lines[1].startswith("No knowledge pack at"))
                self.assertEqual(lines[2], "Re-ranking: off. Run 'ollama pull m' to turn it on.")
                self.assertEqual(len(lines), 3)

    def test_the_help_explains_the_flag(self):
        for command in ("chat", "web"):
            output = io.StringIO()
            with patch("sys.argv", ["main.py", command, "--help"]), redirect_stdout(output), self.assertRaises(SystemExit):
                __import__("main").main()
            text = " ".join(output.getvalue().split())
            self.assertIn("--rerank-model", text)
            self.assertIn(RERANK_ENV, text)
            self.assertIn("'off'", text)

    def test_pack_is_resolved_once_at_startup(self):
        for command in ("chat", "web"):
            with self.subTest(command=command):
                _, args, _, _ = self.run_main([command, "--pack", "given.sqlite"], {"CSOULGPT_PACK": "env.sqlite"})
                self.assertEqual(str(args.pack), "given.sqlite")
                _, args, _, _ = self.run_main([command], {"CSOULGPT_PACK": "env.sqlite"})
                self.assertEqual(str(args.pack), "env.sqlite")

    def test_lookup_needs_one_message(self):
        for argv in (["chat", "--lookup"], ["web", "--lookup"]):
            with self.subTest(argv=argv):
                code, args, _, _ = self.run_main(argv)
                self.assertEqual((code, args), (2, None))
        self.assertIn("--lookup needs --prompt or --stdin", self.run_main(["chat", "--lookup"])[3])
        _, args, _, _ = self.run_main(["chat", "--lookup", "--prompt", "Hi"])
        self.assertTrue(args.lookup)
        with patch("main.read_stdin", return_value="Hi"):
            _, args, _, _ = self.run_main(["chat", "--lookup", "--stdin"])
        self.assertEqual((args.lookup, args.prompt), (True, "Hi"))
        self.assertFalse(self.run_main(["chat", "--prompt", "Hi"])[1].lookup)

    @unittest.skipUnless(fts5_available(), "SQLite has no FTS5")
    def test_check_reports_the_pack_without_failing(self):
        ready = f"Ready: {DEFAULT_MODEL} via Ollama (thinking off).\n"
        for command in ("chat", "web"):
            with self.subTest(command=command):
                code, _, output, _ = self.run_main([command, "--check", "--pack", str(self.pack)])
                self.assertEqual((code, output), (0, f"{ready}Knowledge pack: {self.pack} (3 articles)\nRe-ranking: off.\n"))
        with patch("main.find_pack", return_value=None):
            code, _, output, _ = self.run_main(["chat", "--check"])
        self.assertEqual((code, output), (0, f"{ready}{NO_PACK}\nRe-ranking: off.\n"))


if __name__ == "__main__":
    unittest.main()
