"""Serve the CsoulGPT browser interface on loopback."""

from contextlib import ExitStack, closing, contextmanager
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
from pathlib import Path
import re
import secrets
import select
import socket
import sys
import threading
from typing import NamedTuple
import webbrowser

import chat_store
from csoulgpt import compaction
from csoulgpt.recall import Quote
from knowledge import PackError, lookup, pack_status, sources_note
from local_chat import (
    EMPTY_REPLY, EXCERPTS_LACKING, NO_TEXT_LIMIT, ChatError, ReplyCancelled, ReplyTruncated,
    chat_messages, lookup_messages, shortcut_reply, stream_reply,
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
BROWSER = "browser"  # the source of the chats this page makes and may list, open and delete
REVISION = re.compile(r"[0-9a-f]{64}")
KEY_HEADER = "X-CsoulGPT-Key"
KEY_FORMAT = re.compile(r"[A-Za-z0-9_-]{43}")  # exactly what secrets.token_urlsafe(32) makes
REPLY_SLOTS = 2  # replies that may stream at once, across every tab
BUSY = "CsoulGPT is already answering in two other tabs. Wait for one to finish, then try again."
CSP = "default-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
SAVED_COPY_CHANGED = "This chat no longer matches the saved copy. Your replies are on this page. Start a new chat to keep chatting."


class ChatConflict(ChatError):
    """The page cannot prove that its chat matches the saved one."""


def without_lone_surrogates(text):
    """Replace halves of surrogate pairs, which JSON allows but UTF-8 cannot encode, with U+FFFD."""
    return LONE_SURROGATE.sub("\ufffd", text)


class Turn(NamedTuple):
    """What a request asked for, as far as saving it goes.

    partial is the cut-off reply being continued, if any. revision is the saved state the page
    based its request on, or None for a new chat. summaries are pending compaction entries. stamp is set when the
    quote the request carries holds a message from the saved copy (one the page left out): the stamp of the file that
    was read, taken from its own handle (LoadedChat), to see before every request to the model that the file was not
    deleted or replaced meanwhile. quotes says which request that holds for: (the first, the one without excerpts that
    may follow it), so only a request that quotes the saved copy is sent under the folder lock.
    """

    chat: str | None
    turn_id: str | None
    prompt: str
    lookup: bool
    partial: str | None
    revision: str | None
    summaries: tuple = ()
    stamp: tuple | None = None
    quotes: tuple = (False, False)


def quotes_the_prefix(messages, offset):
    """Whether a request carries a recall quote of one of the first `offset` messages of the chat: text from the saved copy.

    The quote says which messages it holds (recall.Quote.indices), so the text of the request is never read back.
    """
    return any(
        isinstance(message, Quote) and any(index < offset for index in message.indices) for message in messages or ()
    )


def prepare_server(server, args):
    """Give a server this launch's session key and its reply slots; return the address to open.

    The key is a new secret for every launch, set on args (the server's settings) and never empty. The address
    carries it after the "#", which a browser never sends, so only the page that was opened with it can use the API.
    """
    args.api_key = secrets.token_urlsafe(32)
    args.reply_slots = threading.BoundedSemaphore(REPLY_SLOTS)
    return f"http://127.0.0.1:{server.server_port}/#key={args.api_key}"


class ChatHandler(BaseHTTPRequestHandler):
    timeout = 30  # seconds a connection may send nothing; the wait for the model is not on this socket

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

    def has_key(self):
        """Whether the request carries this launch's key: exactly one header, ASCII, equal in constant time."""
        expected = getattr(self.args, "api_key", None)
        if not isinstance(expected, str) or not expected:
            return False  # never matches, so a server without a key refuses everything
        values = self.headers.get_all(KEY_HEADER) or []
        if len(values) != 1 or not KEY_FORMAT.fullmatch(values[0]):
            return False  # not the shape a launch key has, so it is refused before the compare
        try:
            return hmac.compare_digest(values[0].encode("ascii"), expected.encode("ascii"))
        except (UnicodeEncodeError, AttributeError, TypeError):
            return False

    def begin_response(self, content_type, length=None):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", CSP)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def do_GET(self):
        if self.headers.get("Host") != self.local_host():
            self.send_error(403)
            return
        if self.path.startswith("/api/") and not self.has_key():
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
            # Only the chats made in the browser: terminal chats stay on the command line. problem is None or
            # "unreadable" (the folder exists but cannot be listed); skipped counts files that are not usable chats.
            listing = chat_store.list_status(directory) if directory is not None else chat_store.Listing([], None, 0)
            chats = [item for item in listing.chats if item["source"] == BROWSER]
            self.send_json({"saving": directory is not None, "chats": chats, "problem": listing.problem, "skipped": listing.skipped})
            return
        chat_id = self.chat_id_in_path()
        try:
            if chat_id is None:
                raise chat_store.ChatStoreError
            saved = chat_store.load_chat(directory, chat_id)
            if saved["source"] != BROWSER:
                raise chat_store.ChatStoreError  # a terminal chat is not opened here
        except chat_store.ChatUnreadable:
            self.send_error(503)  # the file exists but cannot be read now: the page offers Retry
            return
        except chat_store.ChatStoreError:
            # An unknown id, a terminal chat, a damaged file and one too large to open all look the same: the file is
            # never parsed when it is over the limit, so nothing shows whether it is a browser chat or what its size is.
            self.send_error(404)
            return
        self.send_json({**saved, "revision": chat_store.revision(saved)})

    def do_DELETE(self):
        host = self.local_host()
        if self.headers.get("Host") != host or self.headers.get("Origin") != f"http://{host}" or not self.has_key():
            self.send_error(403)
            return
        chat_id = self.chat_id_in_path() if self.path.startswith(f"{CHATS_PATH}/") else None
        if chat_id is None:
            self.send_error(404)
            return
        try:
            deleted = chat_store.delete_chat(self.saving_to(), chat_id, source=BROWSER)
        except chat_store.ChatStoreError:
            self.send_error(404)  # not a saved chat, so it is not removed
            return
        except OSError:
            self.send_error(500)
            return
        self.send_json({"deleted": deleted})

    def checked_chat(self, turn, cancelled=None):
        """Read the same state that the page read, or verify a fresh ID is unused. A file too large to open is never
        parsed, so nothing shows that it is a browser chat of this page: it is answered as a chat that is gone."""
        directory = self.saving_to()
        if directory is None or turn.chat is None:
            return None
        try:
            saved = chat_store.load_chat(directory, turn.chat, cancelled)
        except chat_store.LockCancelled as error:
            raise ReplyCancelled from error
        except chat_store.ChatMissing:
            if turn.revision is None:
                return None
        except chat_store.ChatUnreadable as error:
            raise ChatError("Could not read the saved chat. Check that the chat folder is available, then try again.") from error
        except chat_store.ChatStoreError:  # a damaged or too large file too
            pass
        else:
            if saved["source"] == "browser" and turn.revision == chat_store.revision(saved):
                return saved
        raise ChatConflict(SAVED_COPY_CHANGED)

    def check_still_saved(self, turn):
        """Refuse to ask the model with text quoted from a saved copy that was deleted or replaced since it was read
        (summaries can take a long while): the page is told, as for any other change of the saved chat. A copy whose
        stamp cannot be read now counts as changed."""
        if turn.stamp is not None and chat_store.stamp(self.saving_to(), turn.chat) != turn.stamp:
            raise ChatConflict(SAVED_COPY_CHANGED)

    @contextmanager
    def sending(self, turn, quoting=True):
        """Held around the last look at the saved copy and the sending of one request to the model, for a request that
        quotes from that copy: the folder is locked, so no program can commit a save or a delete between the look and the
        bytes that carry the quoted text, and a copy that changed refuses the request. The lock is never held while the
        reply is awaited or read. Waiting for it ends when the page stops the reply, so the request ends without being
        sent and gives its reply slot back. A request that quotes nothing from the saved copy (quoting false) needs none
        of this."""
        if not quoting:
            yield
            return
        with ExitStack() as stack:
            try:
                stack.enter_context(chat_store.locked(self.saving_to(), cancelled=self.client_gone))
            except chat_store.LockCancelled as error:
                raise ReplyCancelled from error
            except OSError as error:
                raise ChatConflict(SAVED_COPY_CHANGED) from error  # a folder that cannot be locked cannot be trusted
            self.check_still_saved(turn)
            yield

    def save_turn(self, turn, reply, truncated):
        """Save a finished turn against the checked revision and return the new revision."""
        directory = self.saving_to()
        if directory is None or turn.chat is None or self.client_gone():
            return {}  # saving is off, or the page stopped this request and never got the reply
        try:
            # Held from load to save, so another program saving or deleting this chat waits.
            with chat_store.locked(directory):
                if self.client_gone():  # the page stopped it while this waited for the folder
                    return {}
                saved = self.checked_chat(turn)
                new = saved is None
                if new:
                    settings = {name: getattr(self.args, name, None) for name in ("temperature", "max_tokens", "think")}
                    saved = chat_store.new_chat(
                        model=getattr(self.args, "model", None), source="browser", settings=settings, chat_id=turn.chat,
                    )
                chat_store.add_turn(
                    saved, turn.prompt, reply, lookup=turn.lookup, truncated=truncated,
                    turn_id=turn.turn_id, partial=turn.partial,
                )
                # Save only summaries that still describe the messages at their recorded positions.
                chat_store.add_summaries(saved, compaction.matching_entries(saved["messages"], turn.summaries))
                chat_store.save_chat(directory, saved, written=not new)
                return {"chat": saved["id"], "revision": chat_store.revision(saved)}
        except (chat_store.ChatDeleted, chat_store.TurnConflict) as error:
            raise ChatConflict("This turn could not be saved because the chat changed. Start a new chat to keep chatting.") from error
        except chat_store.ChatSaveTooLarge as error:
            print(f"Could not save this chat: {error}", file=sys.stderr)
            raise ChatError("This chat is too large to save any more, so this reply was not saved. Start a new chat to keep chatting.") from error
        except (OSError, ValueError) as error:
            if not getattr(self.args, "save_warned", False):
                self.args.save_warned = True
                print(f"Could not save this chat: {error}", file=sys.stderr)
            raise ChatError("Could not save this reply. Try again when the chat folder is writable.") from error

    def read_request(self, on_status=None):
        """Return (answer, messages, previous, sources, without_excerpts, turn).

        turn is the Turn the request asks for, for saving it. on_status("compacting") is called before the
        first wait for a summary of older messages; the request may carry history_offset, the number of
        messages (an even number) the page left out of the front of its history.

        answer is set when the request is answered without the model. Otherwise messages are
        what to send; for a new prompt, previous is the last reply in the history, possibly None.
        For a lookup request, sources are the passages in the messages (possibly none); otherwise
        sources is None. without_excerpts are the messages of a new lookup prompt without its
        excerpts, for a reply that finds they do not answer; else None. A "language" field in the
        request is ignored: replies are always in English.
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
        revision = request.get("revision")
        if revision is not None and (not isinstance(revision, str) or not REVISION.fullmatch(revision)):
            raise ValueError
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
        turn = Turn(chat_id, turn_id, prompt, looking or was_lookup, incomplete, revision)
        saved = None
        prefix = ()  # the saved messages the page left out, for exact recall only
        if self.saving_to() is not None and chat_id is not None:
            if "revision" not in request or turn_id is None:
                raise ChatConflict("Refresh CsoulGPT before sending from this page.")
            saved = self.checked_chat(turn, self.client_gone)
            expected = []
            if saved is not None:
                try:
                    end = chat_store.turn_start(saved, prompt, turn_id, lookup=turn.lookup, partial=incomplete)
                except chat_store.TurnConflict as error:
                    raise ChatConflict("This turn no longer matches the saved reply. Start a new chat to keep chatting.") from error
                expected = [{"role": m["role"], "content": m["content"]} for m in saved["messages"][:end]]
            if offset + len(history) != len(expected) or history != expected[offset:]:
                raise ChatConflict("This page's messages do not match the saved chat. Start a new chat to keep chatting.")
            # What the page left out is only ever the front of the very copy that was just checked against the page:
            # the same revision, the same ID, and a history that is exactly the rest. It stops where a turn being
            # continued begins, so that turn is never quoted. No other chat or file is read for it.
            prefix = expected[:offset]
            if prefix:
                # The stamp of the file that was read, taken from that file's own handle. Without one nothing can show
                # later that the copy quoted from is still the saved one, so the request is refused.
                stamp = getattr(saved, "stamp", None)
                if stamp is None:
                    raise ChatConflict(SAVED_COPY_CHANGED)
        if incomplete is None and not looking:
            # The user's words in this page's chat, and no other: a different chat starts with an empty history.
            # With older messages left out of the history, the name may be among them, so "unknown" is not claimed.
            said = [message["content"] for message in history if message["role"] == "user"]
            answer = shortcut_reply(prompt, previous, said, complete=offset == 0)
            if answer is not None:
                return answer, None, None, None, None, turn
        # Older messages are summarized before the request is built, and the browser is told while it waits. A page
        # that sent no history at all can still have a saved prefix to recall from (its newest exchange was too large).
        memory = None
        if (history or prefix) and getattr(self.args, "compact", False):
            memory = compaction.prepare(
                history, offset, args=self.args, store_summaries=(
                    compaction.stored_summaries(saved, self.args.model, chat_store.valid_summaries) if saved else ()
                ),
                cache_scope=("browser", self.saving_to(), chat_id or object()),
                cancelled=self.client_gone, on_status=on_status,
                prefix=prefix, prefix_start=0, recall=True,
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
                history, prompt, self.args.max_tokens, passages, incomplete, model=self.args.model, memory=memory,
            )
            if sources and incomplete is None:
                without_excerpts = chat_messages(
                    history, prompt, self.args.max_tokens, model=self.args.model, memory=memory,
                )
        else:
            messages = chat_messages(
                history, prompt, self.args.max_tokens, incomplete, model=self.args.model, memory=memory,
            )
        # Only a quote that holds a message the page left out is text from the saved copy, so only then is the copy
        # looked at again, under the folder lock, before each request; a prefix that is not quoted needs neither.
        quotes = tuple(bool(prefix) and quotes_the_prefix(request, offset) for request in (messages, without_excerpts))
        if any(quotes):
            turn = turn._replace(stamp=stamp, quotes=quotes)
        return None, messages, previous, sources, without_excerpts, turn

    def do_POST(self):
        host = self.local_host()
        if self.headers.get("Host") != host or self.headers.get("Origin") != f"http://{host}" or not self.has_key():
            self.send_error(403)
            return
        if self.path != "/api/chat":
            self.send_error(404)
            return

        def event(**data):
            self.wfile.write(json.dumps(data).encode("utf-8") + b"\n")

        # One of the reply slots, taken before the request is read: reading may summarize older messages and look
        # passages up. Every way out of this method gives the slot back.
        slots = getattr(self.args, "reply_slots", None)
        held = slots is not None and slots.acquire(blocking=False)
        try:
            self.stream_answer(event, refused=slots is not None and not held)
        finally:
            if held:
                slots.release()

    def stream_answer(self, event, refused):
        try:
            self.begin_response("application/x-ndjson; charset=utf-8")
            if refused:
                event(error=BUSY)
                return
            try:
                answer, messages, previous, sources, without_excerpts, turn = self.read_request(
                    on_status=lambda status: event(status=status),
                )
                if answer is not None:
                    event(text=answer)
                    event(done=True, **self.save_turn(turn, answer, False))
                    return
                if turn.quotes[0]:
                    self.check_still_saved(turn)
                if sources is not None:
                    event(sources=[passage.title for passage in sources], note=sources_note(sources))
                has_text = False
                chunks = []
                variant = [0]  # which request is sent next: the first, or the one without excerpts

                def whole_reply():  # the browser joins a continuation to the text it had with a newline
                    text = "".join(chunks).strip()
                    return f"{turn.partial}\n{text}" if turn.partial is not None else text

                def on_retry(outcome):
                    if outcome == EXCERPTS_LACKING:  # nothing was shown yet, so the reply's note changes
                        variant[0] = 1
                        event(sources=[], note=sources_note([]), without_excerpts=True)

                # A request that quotes from the saved copy is sent with the folder locked and the copy looked at again,
                # every time one is sent (a retry too); any other request, the one that does not quote it among them,
                # needs neither.
                guard = {"sending": lambda: self.sending(turn, turn.quotes[variant[0]])} if turn.stamp is not None else {}
                reply = stream_reply(
                    self.args, messages, cancelled=self.client_gone, previous=previous, on_retry=on_retry,
                    without_excerpts=without_excerpts, **guard,
                )
                truncated = False
                try:
                    with closing(reply):
                        for chunk in reply:
                            has_text = has_text or bool(chunk.strip())
                            chunks.append(chunk)
                            event(text=chunk)
                except ReplyTruncated:
                    truncated = True
                if not has_text:
                    raise ChatError(NO_TEXT_LIMIT if truncated else EMPTY_REPLY)
                saved = self.save_turn(turn, whole_reply(), truncated)
                event(done=True, **({"truncated": True} if truncated else {}), **saved)
            except ReplyCancelled:
                pass  # the browser stopped the reply, so there is nothing to tell it
            except ChatConflict as error:
                event(error=str(error), conflict=True)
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
        url = prepare_server(server, args)  # the address carries this launch's session key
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
