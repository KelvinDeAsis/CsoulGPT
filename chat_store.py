"""Saved chats: one small JSON file per conversation, kept on this computer.

Standard library only. Nothing here talks to the network or to the model. A chat is a plain dict
(see new_chat); save_chat writes it as <id>.json, atomically, so a crash never leaves a half file.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import secrets
import sys
import threading

from terminal_input import PASTE_COMMAND, PASTE_END


CHATS_ENV = "CSOULGPT_CHATS"
DEFAULT_CHATS_DIR = Path(__file__).resolve().parent / "chats"
FORMAT = "csoulgpt-chat"
VERSION = 1
TITLE_LIMIT = 60
ID_PATTERN = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}")
LOOKUP_COMMAND = "/lookup"
# Reentrant, so a caller can hold it around a load-change-save of one chat, which save_chat also takes.
WRITE_LOCK = threading.RLock()


class ChatStoreError(Exception):
    """A saved chat cannot be used: bad id, missing or unreadable file, or an unknown format."""


def chats_dir(explicit=None, environ=os.environ):
    """The folder for saved chats: the explicit path, else CSOULGPT_CHATS, else the chats folder next to the app."""
    if explicit:
        return Path(explicit).expanduser()
    configured = environ.get(CHATS_ENV)
    if configured and configured.strip():
        return Path(configured).expanduser()
    return DEFAULT_CHATS_DIR


def now():
    """The current UTC time as ISO 8601 with a Z, to the second."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_valid_id(chat_id):
    return isinstance(chat_id, str) and ID_PATTERN.fullmatch(chat_id) is not None


def new_id():
    return f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"


def _path(directory, chat_id):
    """The file of a chat. The id is checked first, so no other text ever reaches the path."""
    if not is_valid_id(chat_id):
        raise ChatStoreError("That is not a saved chat id.")
    return Path(directory) / f"{chat_id}.json"


def new_chat(*, model, language, source, settings=None, replay_of=None):
    """Start a chat in memory. Nothing is written until save_chat."""
    stamp = now()
    return {
        "format": FORMAT,
        "version": VERSION,
        "id": new_id(),
        "title": "",
        "created": stamp,
        "updated": stamp,
        "source": source,
        "model": model,
        "language": language,
        "settings": dict(settings or {}),
        "replay_of": replay_of,
        "messages": [],
    }


def make_title(prompt):
    """The first line of the first message, at most TITLE_LIMIT characters, with an ellipsis where cut."""
    lines = prompt.strip().splitlines()
    line = lines[0].strip() if lines else ""
    return line if len(line) <= TITLE_LIMIT else line[:TITLE_LIMIT - 1].rstrip() + "…"


def add_turn(chat, prompt, reply, *, language, lookup=False, truncated=False, continued=False):
    """Add one user message and the reply to it.

    With continued, a cut-off reply to the same prompt is replaced by the longer reply instead.
    """
    stamp = now()
    messages = chat["messages"]
    if (
        continued
        and len(messages) >= 2
        and messages[-1].get("role") == "assistant"
        and messages[-1].get("truncated")
        and messages[-2].get("role") == "user"
        and messages[-2].get("content") == prompt
    ):
        messages[-1].update(content=reply, time=stamp, truncated=truncated)
    else:
        messages.append({"role": "user", "content": prompt, "time": stamp, "language": language, "lookup": lookup})
        messages.append({"role": "assistant", "content": reply, "time": stamp, "truncated": truncated})
    if not chat.get("title"):
        chat["title"] = make_title(prompt)
    chat["updated"] = stamp
    return chat


def save_chat(directory, chat):
    """Write the chat as <id>.json: to a temporary file in the same folder, then into place.

    Raises ChatStoreError for a bad id and OSError (or ValueError for text that cannot be encoded)
    when the file cannot be written; the old file, if any, is left as it was.
    """
    target = _path(directory, chat.get("id"))
    directory = target.parent
    with WRITE_LOCK:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        temporary = directory / f"{target.stem}.{secrets.token_hex(4)}.tmp"
        try:
            with open(temporary, "w", encoding="utf-8", newline="\n") as file:
                json.dump(chat, file, ensure_ascii=False, indent=1)
            os.replace(temporary, target)
        except BaseException:
            try:
                temporary.unlink()
            except OSError:
                pass
            raise


def load_chat(directory, chat_id):
    path = _path(directory, chat_id)
    try:
        with open(path, encoding="utf-8") as file:
            chat = json.load(file)
    except FileNotFoundError:
        raise ChatStoreError(f"There is no saved chat {chat_id}.") from None
    except (OSError, ValueError) as error:  # ValueError covers bad JSON and bad UTF-8
        raise ChatStoreError(f"Saved chat {chat_id} could not be read: {error}") from error
    if not isinstance(chat, dict) or chat.get("format") != FORMAT:
        raise ChatStoreError(f"{chat_id} is not a CsoulGPT saved chat.")
    if chat.get("version") != VERSION:
        raise ChatStoreError(f"Saved chat {chat_id} has version {chat.get('version')!r}; this app reads version {VERSION}.")
    if chat.get("id") != chat_id or not isinstance(chat.get("messages"), list):
        raise ChatStoreError(f"Saved chat {chat_id} is damaged.")
    return chat


def summary(chat):
    return {
        "id": chat["id"],
        "title": chat.get("title", ""),
        "created": chat.get("created"),
        "updated": chat.get("updated"),
        "source": chat.get("source"),
        "model": chat.get("model"),
        "language": chat.get("language"),
        "messages": len(chat["messages"]),
    }


def list_chats(directory):
    """Summaries of the saved chats, newest first. Files that cannot be read are skipped."""
    try:
        paths = [path for path in Path(directory).glob("*.json") if is_valid_id(path.stem)]
    except OSError:
        return []
    found = []
    for path in paths:
        try:
            found.append(summary(load_chat(directory, path.stem)))
        except ChatStoreError:
            continue
    found.sort(key=lambda item: (item["updated"] or "", item["id"]), reverse=True)
    return found


def delete_chat(directory, chat_id):
    """Delete one chat. False when there was none."""
    path = _path(directory, chat_id)
    with WRITE_LOCK:
        try:
            path.unlink()
        except FileNotFoundError:
            return False
    return True


def replay_inputs(chat, language=None):
    """Terminal input lines that send the chat's user messages again, in order.

    language is the reply language the terminal starts in; it defaults to the chat's own.
    A /language line comes before a message that was sent in another language. A lookup is
    sent as /lookup. A message of several lines, or one that starts with "/", goes in a /paste block.
    """
    current = language or chat.get("language") or "en"
    lines = []
    for message in chat["messages"]:
        if message.get("role") != "user":
            continue
        wanted = message.get("language") or current
        if wanted != current:
            lines.append(f"/language {wanted}")
            current = wanted
        text = message["content"]
        if message.get("lookup"):
            lines.append(f"{LOOKUP_COMMAND} {' '.join(text.split())}")
        elif "\n" in text or text.startswith("/"):
            lines += [PASTE_COMMAND, *text.split("\n"), PASTE_END]
        else:
            lines.append(text)
    return lines


class Recorder:
    """Saves a terminal chat as it goes, from the conversation history after each turn."""

    def __init__(self, directory, *, model, language, settings, replay_of=None):
        self.directory = Path(directory)
        self.model, self.language, self.settings, self.replay_of = model, language, settings, replay_of
        self.chat = None
        self.saved = 0  # how many history messages are in the chat
        self.seen = []  # the history list given last, to notice that it was cleared
        self.warned = False

    def start_over(self):
        self.chat, self.saved = None, 0

    def sync(self, history, *, language, lookup=False):
        """Save the pairs in history that are not saved yet.

        A history that is shorter than what was saved, or no longer starts with it, is a new
        conversation (the user typed /reset), so it goes to a new chat. Never raises.
        """
        try:
            if self.chat is not None and (
                len(history) < self.saved
                or len(self.seen) < self.saved
                or [m["content"] for m in history[:self.saved]] != [m["content"] for m in self.chat["messages"]]
            ):
                self.start_over()
            self.seen = history
            for i in range(self.saved, len(history) - 1, 2):
                if self.chat is None:
                    self.chat = new_chat(
                        model=self.model, language=self.language, source="terminal",
                        settings=self.settings, replay_of=self.replay_of,
                    )
                add_turn(self.chat, history[i]["content"], history[i + 1]["content"], language=language, lookup=lookup)
                self.saved = i + 2
            if self.chat is not None and self.chat["messages"]:
                save_chat(self.directory, self.chat)
        except (OSError, ValueError, TypeError, KeyError) as error:
            if not self.warned:
                self.warned = True
                print(f"Could not save this chat: {error}", file=sys.stderr)


def recorder_for(args):
    """A Recorder for the terminal chat when args.chats is a folder, else None (saving is off)."""
    directory = getattr(args, "chats", None)
    if directory is None:
        return None
    settings = {
        "temperature": getattr(args, "temperature", None),
        "max_tokens": getattr(args, "max_tokens", None),
        "think": getattr(args, "think", None),
    }
    return Recorder(
        directory, model=getattr(args, "model", None), language=getattr(args, "language", "en"),
        settings=settings, replay_of=getattr(args, "replay_of", None),
    )
