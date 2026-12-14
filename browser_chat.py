"""Serve the CsoulGPT browser interface on loopback."""

from contextlib import closing
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import select
import socket
import sys
from typing import NamedTuple
import webbrowser

import chat_store
from csoulgpt import compaction
from knowledge import PackError, lookup, pack_status, sources_note
from local_chat import (
    APPROVED_LANGUAGES, EMPTY_REPLY, EXCERPTS_LACKING, NO_TEXT_LIMIT, ChatError, ReplyCancelled, ReplyTruncated,
    chat_messages, lookup_messages, shortcut_reply, stream_reply, suggested_language, translation_task,
)


MAX_REQUEST_BYTES = 1024 * 1024
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/chat.css": ("chat.css", "text/css; charset=utf-8"),
    "/chat.js": ("chat.js", "text/javascript; charset=utf-8"),
    "/markdown.js": ("markdown.js", "text/javascript; charset=utf-8"),
}
LONE_SURROGATE = re.compile(r"[\ud800-\udfff]")
CHATS_PATH = "/api/chats"


def without_lone_surrogates(text):
    """Replace halves of surrogate pairs, which JSON allows but UTF-8 cannot encode, with U+FFFD."""
    return LONE_SURROGATE.sub("\ufffd", text)


class Turn(NamedTuple):
    """What a request asked for, as far as saving it goes.

    partial is the cut-off reply being continued, if any. turn_id names the page's turn, so a
    continued or restarted turn replaces its saved reply instead of adding another. summaries are the
    compaction entries (plain dicts) this request used that the saved chat may not hold yet.
    """

    chat: str | None
    turn_id: str | None
    prompt: str
    language: str
    lookup: bool
    partial: str | None
    summaries: tuple = ()


class ChatHandler(BaseHTTPRequestHandler):
    def __init__(self, *request, args):
        self.args = args
        super().__init__(*request)

    def log_message(self, *args):
        pass

    def local_host(self):
        return f"127.0.0.1:{self.server.server_port}"

    def client_gone(self):
        """Report whether the browser has closed its connection, without consuming any data."""
        if not select.select([self.connection], [], [], 0)[0]:
            return False
        try:
            return not self.connection.recv(1, socket.MSG_PEEK)
        except (BlockingIOError, InterruptedError):
            return False  # inconclusive
        except OSError:  # includes ConnectionError
            return True

    def begin_response(self, content_type, length=None):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def do_GET(self):
        if self.headers.get("Host") != self.local_host():
            self.send_error(403)
            return
        if self.path == "/api/knowledge":
            available, message = pack_status(getattr(self.args, "pack", None))
            rerank = getattr(self.args, "rerank_status", None)
            if rerank:
                message = f"{message}\n{rerank}"
            body = json.dumps({"available": available, "message": message, "rerank": rerank}).encode("utf-8")
            self.begin_response("application/json; charset=utf-8", len(body))
            self.wfile.write(body)
            return
        if self.path == CHATS_PATH or self.path.startswith(f"{CHATS_PATH}/"):
            self.get_chats()
            return
        if self.path not in ASSETS:
            self.send_error(404)
            return
        filename, content_type = ASSETS[self.path]
        body = (Path(__file__).resolve().parent / "web" / filename).read_bytes()
        self.begin_response(content_type, len(body))
        self.wfile.write(body)

    def saving_to(self):
        """The folder saved chats go to, or None when saving is off."""
        return getattr(self.args, "chats", None)

    def send_json(self, data):
        body = json.dumps(data).encode("utf-8")
        self.begin_response("application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def chat_id_in_path(self):
        """The saved chat id a /api/chats/<id> path names, or None when it names none or saving is off."""
        chat_id = self.path[len(CHATS_PATH) + 1:]
        return chat_id if self.saving_to() is not None and chat_store.is_valid_id(chat_id) else None

    def get_chats(self):
        directory = self.saving_to()
        if self.path == CHATS_PATH:
            self.send_json({"saving": directory is not None, "chats": chat_store.list_chats(directory) if directory else []})
            return
        chat_id = self.chat_id_in_path()
        try:
            if chat_id is None:
                raise chat_store.ChatStoreError
            saved = chat_store.load_chat(directory, chat_id)
        except chat_store.ChatStoreError:
            self.send_error(404)
            return
        self.send_json(saved)

    def do_DELETE(self):
        host = self.local_host()
        if self.headers.get("Host") != host or self.headers.get("Origin") != f"http://{host}":
            self.send_error(403)
            return
        chat_id = self.chat_id_in_path() if self.path.startswith(f"{CHATS_PATH}/") else None
        if chat_id is None:
            self.send_error(404)
            return
        try:
            deleted = chat_store.delete_chat(self.saving_to(), chat_id)
        except chat_store.ChatStoreError:
            self.send_error(404)  # not a saved chat, so it is not removed
            return
        except OSError:
            self.send_error(500)
            return
        self.send_json({"deleted": deleted})

    def save_turn(self, turn, reply, truncated):
        """Save a finished turn in its chat and return the done event's chat field ({} when nothing was saved).

        reply is the whole reply; for a continuation, the text sent before it plus the new text.
        A failure is reported once on stderr and does not stop the reply. That turn is then not
        in the file: keeping it in memory to write later could put an older reply back over a
        newer one, or a deleted chat back on disk.
        """
        directory = self.saving_to()
        if directory is None or self.client_gone():
            return {}  # saving is off, or the page stopped this request and never got the reply
        try:
            # Held from load to save, so another program saving or deleting this chat waits.
            with chat_store.locked(directory):
                if self.client_gone():  # the page stopped it while this waited for the folder
                    return {}
                saved = None
                if turn.chat:
                    try:
                        saved = chat_store.load_chat(directory, turn.chat)
                        if saved["source"] != "browser":  # the page's new id is a terminal chat's: never mix them
                            saved = None
                    except chat_store.ChatMissing:
                        pass  # the page's own new id: the chat starts with this turn
                    except chat_store.ChatDeleted:
                        return {}  # deleted while the page still had it open: its turns are not saved again
                    except chat_store.ChatUnreadable:
                        raise  # it may be deleted: fail this save rather than start another chat
                    except chat_store.ChatStoreError:
                        pass  # damaged: leave that file alone and start another
                new = saved is None
                if new:
                    settings = {name: getattr(self.args, name, None) for name in ("temperature", "max_tokens", "think")}
                    saved = chat_store.new_chat(
                        model=getattr(self.args, "model", None), language=turn.language, source="browser",
                        settings=settings, chat_id=turn.chat,
                    )
                chat_store.add_turn(
                    saved, turn.prompt, reply, language=turn.language, lookup=turn.lookup, truncated=truncated,
                    turn_id=turn.turn_id,
                )
                # Only summaries that still describe the saved messages at their positions: the chat may have
                # been continued or restarted since. The messages themselves are never changed.
                chat_store.add_summaries(saved, compaction.matching_entries(saved["messages"], turn.summaries))
                chat_store.save_chat(directory, saved, new=new)
                return {"chat": saved["id"]}
        except chat_store.ChatDeleted:
            return {}
        except (OSError, ValueError) as error:
            if not getattr(self.args, "save_warned", False):
                self.args.save_warned = True
                print(f"Could not save this chat: {error}", file=sys.stderr)
            return {"chat": turn.chat} if turn.chat else {}

    def stored_summaries(self, chat_id, history, offset):
        """The summaries the saved browser chat holds that match both its messages and this page's history.

        Another tab may have moved the saved chat on, so a summary is used only when the messages it shares with
        the page's history (from offset on) are the same in both; none when the chat is unavailable.
        """
        directory = self.saving_to()
        if directory is None or not chat_id:
            return []
        try:
            saved = chat_store.load_chat(directory, chat_id)
        except (chat_store.ChatStoreError, OSError):
            return []
        if saved["source"] != "browser":
            return []
        messages = saved["messages"]

        def same(start, end):  # absolute message indices
            return [(m["role"], m["content"]) for m in messages[start:end]] == [
                (m["role"], m["content"]) for m in history[start - offset:end - offset]
            ]

        return [
            summary for summary in compaction.stored_summaries(saved, self.args.model, chat_store.valid_summaries)
            if summary.end * 2 <= offset or (
                summary.end * 2 <= offset + len(history) and same(max(summary.start * 2, offset), summary.end * 2)
            )
        ]

    def read_request(self, on_status=None):
        """Return (answer, messages, previous, suggestion, sources, translation, without_excerpts, turn).

        turn is the Turn the request asks for, for saving it. on_status("compacting") is called before the
        first wait for a summary of older messages; the request may carry history_offset, the number of
        messages (an even number) the page left out of the front of its history.

        answer is set when the request is answered without the model. Otherwise messages are
        what to send; for a new prompt, previous is the last reply in the history and
        suggestion is the language to offer, each possibly None. For a lookup request, sources
        are the passages in the messages (possibly none); otherwise sources is None. translation
        is the Translation a new chat prompt asks for, or None. without_excerpts are the messages
        of a new lookup prompt without its excerpts, for a reply that finds they do not answer; else None.
        """
        if self.headers.get_content_type() != "application/json":
            raise ValueError
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= MAX_REQUEST_BYTES:
            raise ValueError
        request = json.loads(self.rfile.read(size))
        prompt = request["prompt"]
        history = request["history"]
        incomplete = request.get("partial")
        chat_id = request.get("chat")
        if chat_id is not None and not chat_store.is_valid_id(chat_id):
            raise ValueError
        turn_id = request.get("turn")
        if turn_id is not None and not chat_store.is_valid_turn_id(turn_id):
            raise ValueError
        language = request.get("language")
        offset = request.get("history_offset", 0)
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0 or offset % 2:
            raise ValueError
        looking = request.get("lookup", False)
        if not isinstance(looking, bool):
            raise ValueError
        # A lookup continued without its excerpts is sent without lookup, but it is saved as one.
        was_lookup = request.get("was_lookup", False)
        if not isinstance(was_lookup, bool):
            raise ValueError
        if language is None:
            language = "en"
        if not isinstance(language, str) or language not in APPROVED_LANGUAGES:
            raise ValueError
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError
        if incomplete is not None and (not isinstance(incomplete, str) or not incomplete.strip()):
            raise ValueError
        if not isinstance(history, list) or len(history) % 2:
            raise ValueError
        for i, message in enumerate(history):
            role = "assistant" if i % 2 else "user"
            if (
                not isinstance(message, dict)
                or set(message) != {"role", "content"}
                or message["role"] != role
                or not isinstance(message["content"], str)
            ):
                raise ValueError
        prompt = without_lone_surrogates(prompt.strip())
        history = [{**message, "content": without_lone_surrogates(message["content"])} for message in history]
        if incomplete is not None:
            incomplete = without_lone_surrogates(incomplete)
        # A lookup may rightly repeat an earlier answer to the same question, so it is not checked for repeats.
        previous = history[-1]["content"] if incomplete is None and history and not looking else None
        turn = Turn(chat_id, turn_id, prompt, language, looking or was_lookup, incomplete)
        if previous is not None and not looking:
            answer = shortcut_reply(prompt, previous, language)
            if answer is not None:
                return answer, None, None, None, None, None, None, turn
        # Older messages are summarized before the request is built, and the browser is told while it waits.
        memory = None
        if history and getattr(self.args, "compact", False):
            memory = compaction.prepare(
                history, offset, args=self.args, store_summaries=self.stored_summaries(chat_id, history, offset),
                cancelled=self.client_gone, on_status=on_status,
            )
            if memory is not None:
                turn = turn._replace(summaries=tuple(memory.unsaved()))
        sources = None
        without_excerpts = None  # the same request without excerpts, for a reply that finds they do not answer
        if looking:
            try:
                passages = lookup(getattr(self.args, "pack", None), prompt, embed=getattr(self.args, "embed", None))
            except PackError as error:
                raise ChatError(str(error)) from error
            messages, sources = lookup_messages(
                history, prompt, self.args.max_tokens, passages, incomplete, model=self.args.model, language=language,
                memory=memory,
            )
            if sources and incomplete is None:
                without_excerpts = chat_messages(
                    history, prompt, self.args.max_tokens, model=self.args.model, language=language, memory=memory,
                )
        else:
            messages = chat_messages(
                history, prompt, self.args.max_tokens, incomplete, model=self.args.model, language=language,
                memory=memory,
            )
        suggestion = suggested_language(prompt, language) if incomplete is None else None
        translation = translation_task(history, prompt) if incomplete is None and not looking else None
        return None, messages, previous, suggestion, sources, translation, without_excerpts, turn

    def do_POST(self):
        host = self.local_host()
        if self.headers.get("Host") != host or self.headers.get("Origin") != f"http://{host}":
            self.send_error(403)
            return
        if self.path != "/api/chat":
            self.send_error(404)
            return

        def event(**data):
            self.wfile.write(json.dumps(data).encode("utf-8") + b"\n")

        try:
            self.begin_response("application/x-ndjson; charset=utf-8")
            try:
                answer, messages, previous, suggestion, sources, translation, without_excerpts, turn = self.read_request(
                    on_status=lambda status: event(status=status),
                )
                if answer is not None:
                    event(text=answer)
                    event(done=True, **self.save_turn(turn, answer, False))
                    return
                if sources is not None:
                    event(sources=[passage.title for passage in sources], note=sources_note(sources))
                offer = {"suggest": suggestion} if suggestion else {}
                has_text = False
                chunks = []

                def whole_reply():  # the browser joins a continuation to the text it had with a newline
                    text = "".join(chunks).strip()
                    return f"{turn.partial}\n{text}" if turn.partial is not None else text

                def on_retry(outcome):
                    if outcome == EXCERPTS_LACKING:  # nothing was shown yet, so the reply's note changes
                        event(sources=[], note=sources_note([]), without_excerpts=True)

                reply = stream_reply(
                    self.args, messages, cancelled=self.client_gone, previous=previous, on_retry=on_retry,
                    translation=translation, without_excerpts=without_excerpts,
                )
                with closing(reply):
                    for chunk in reply:
                        has_text = has_text or bool(chunk.strip())
                        chunks.append(chunk)
                        event(text=chunk)
                if not has_text:
                    raise ChatError(EMPTY_REPLY)
                event(done=True, **self.save_turn(turn, whole_reply(), False), **offer)
            except ReplyCancelled:
                pass  # the browser stopped the reply, so there is nothing to tell it
            except ReplyTruncated:
                if has_text:
                    event(done=True, truncated=True, **self.save_turn(turn, whole_reply(), True), **offer)
                else:
                    event(error=NO_TEXT_LIMIT)
            except ChatError as error:
                event(error=str(error))
            except (KeyError, TypeError, ValueError):
                event(error="The message could not be read or was too large. Try a shorter message.")
        except ConnectionError:
            pass


def serve(args):
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(ChatHandler, args=args))
    except OSError as error:
        print(f"Could not open the local browser server: {error}", file=sys.stderr)
        return 1
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"CsoulGPT is running at {url}\nKeep this window open. Press Ctrl+C to stop.", flush=True)
        if getattr(args, "rerank_status", None):
            print(args.rerank_status, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print()
    return 0
