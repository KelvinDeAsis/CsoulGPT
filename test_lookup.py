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
    CONTEXT_LENGTH, CONTEXT_RESERVE, CONTINUE_PROMPT, DEFAULT_MODEL, LANGUAGE_REMINDER, LOOKUP_USAGE, MESSAGE_TOO_LONG,
    ChatError, ReplyTruncated, chat, chat_messages, conversation, language_reminder, lookup_messages, message_cost,
    system_prompt,
)
from test_knowledge import TempDirectory, page, write_dump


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
        history = exchanges(150)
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
            looked_up([], "word " * 9000, LONG)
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
        search.assert_called_once_with(self.pack, QUESTION)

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
                self.assertEqual(set(status), {"available", "message"})
                self.assertIs(status["available"], available)
                self.assertIn(message, status["message"])
                for header in (
                    "200 OK", "Content-Type: application/json", "Cache-Control: no-store",
                    "X-Content-Type-Options: nosniff", "Content-Security-Policy: default-src 'self'",
                    f"Content-Length: {len(body)}",
                ):
                    self.assertIn(header, headers)

    def test_knowledge_status_checks_the_host(self):
        headers, body = self.get(host="example.com")
        self.assertIn("403", headers.splitlines()[0])
        self.assertNotIn(b"available", body)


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
                self.assertEqual((code, output), (0, f"{ready}Knowledge pack: {self.pack} (3 articles)\n"))
        with patch("main.find_pack", return_value=None):
            code, _, output, _ = self.run_main(["chat", "--check"])
        self.assertEqual((code, output), (0, f"{ready}{NO_PACK}\n"))


if __name__ == "__main__":
    unittest.main()
