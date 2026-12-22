"""Saved chats: one small JSON file per conversation, kept on this computer.

Standard library only. Nothing here talks to the network or to the model. A chat is a plain dict
(see new_chat); save_chat writes it as <id>.json, atomically, so a crash never leaves a half file.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sys
import threading
import time
from typing import NamedTuple

from terminal_input import PASTE_COMMAND, PASTE_END


CHATS_ENV = "CSOULGPT_CHATS"
DEFAULT_CHATS_DIR = Path(__file__).resolve().parent / "chats"
FORMAT = "csoulgpt-chat"
VERSION = 1
TITLE_LIMIT = 60
ID_PATTERN = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}")
LOOKUP_COMMAND = "/lookup"
# The largest saved chat file this app opens. A chat is read whole, and exact recall reads the messages the page left
# out, so a limit keeps one request from loading an unbounded file. Far above any chat the app writes in normal use.
MAX_CHAT_BYTES = 64 * 1024 * 1024
# Reentrant, so a caller can hold it around a load-change-save of one chat. Reads take it too:
# on Windows a file another thread has open cannot be replaced.
LOCK = threading.RLock()


class ChatStoreError(Exception):
    """A saved chat cannot be used: bad id, missing or unreadable file, or an unknown format."""


class ChatMissing(ChatStoreError):
    """There is no file for this chat id."""


class LockCancelled(Exception):
    """The caller's stop flag became true while it waited for the folder lock: the lock was not taken."""


class ChatUnreadable(ChatStoreError, OSError):
    """The chat's file exists but cannot be read now, for example while another program holds it."""


class ChatTooLarge(ChatStoreError):
    """The chat's file is bigger than MAX_CHAT_BYTES, so it is not read. The file is left as it is."""


class ChatSaveTooLarge(ChatStoreError, ValueError):
    """Saving would make the chat's file bigger than MAX_CHAT_BYTES, so nothing is written and the old file stays.

    A ValueError too, so every place that already reports a save that failed reports this one.
    """


class ChatDeleted(ChatStoreError):
    """The chat was deleted, so its id is never written again."""


class TurnConflict(ChatStoreError):
    """A turn ID already belongs to a different or completed exchange."""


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


def new_chat(*, model, source, settings=None, replay_of=None, chat_id=None):
    """Start a chat in memory. Nothing is written until save_chat.

    chat_id is an id the browser page chose for the chat; otherwise a new one is made.
    """
    stamp = now()
    return {
        "format": FORMAT,
        "version": VERSION,
        "id": chat_id if is_valid_id(chat_id) else new_id(),
        "title": "",
        "created": stamp,
        "updated": stamp,
        "source": source,
        "model": model,
        # Always English. Older versions of the app require this field, so a chat saved now still opens in them.
        "language": "en",
        "settings": dict(settings or {}),
        "replay_of": replay_of,
        "messages": [],
    }


def make_title(prompt):
    """The first line of the first message, at most TITLE_LIMIT characters, with an ellipsis where cut."""
    lines = prompt.strip().splitlines()
    line = lines[0].strip() if lines else ""
    return line if len(line) <= TITLE_LIMIT else line[:TITLE_LIMIT - 1].rstrip() + "…"


TURN_ID = re.compile(r"[A-Za-z0-9-]{1,64}")


def is_valid_turn_id(turn_id):
    return isinstance(turn_id, str) and TURN_ID.fullmatch(turn_id) is not None


def turn_start(chat, prompt, turn_id, *, lookup=False, partial=None):
    """Index where the turn begins. Only the matching latest unfinished turn can be continued."""
    messages = chat["messages"]
    if turn_id is None:
        return len(messages)
    matches = [i for i in range(0, len(messages), 2) if messages[i].get("turn") == turn_id]
    if not matches:
        return len(messages)
    i = len(messages) - 2
    user, assistant = messages[i:]
    if (
        matches != [i] or user["content"] != prompt or bool(user.get("lookup")) != lookup
        or not assistant.get("truncated") or partial is None
        or not (partial == assistant["content"] or partial.startswith(assistant["content"] + "\n"))
    ):
        raise TurnConflict("This turn cannot replace a saved reply.")
    return i


def revision(chat):
    """An opaque revision of the saved data, including metadata and summaries."""
    body = json.dumps(chat, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(body.encode("ascii")).hexdigest()


def add_turn(chat, prompt, reply, *, lookup=False, truncated=False, turn_id=None, partial=None):
    """Append an exchange or extend the matching latest saved truncated reply."""
    index = turn_start(chat, prompt, turn_id, lookup=lookup, partial=partial)
    stamp = now()
    messages = chat["messages"]
    if index < len(messages):
        if not reply.startswith(partial + "\n"):
            raise TurnConflict("A continuation must preserve its partial reply.")
        messages[index + 1].update(content=reply, time=stamp, truncated=truncated)
    else:
        user = {"role": "user", "content": prompt, "time": stamp, "lookup": lookup}
        if turn_id is not None:
            user["turn"] = turn_id
        messages.append(user)
        messages.append({"role": "assistant", "content": reply, "time": stamp, "truncated": truncated})
    if not chat.get("title"):
        chat["title"] = make_title(prompt)
    chat["updated"] = stamp
    return chat


REPLACE_TRIES = 20  # Windows refuses to replace a file another program has open; it is usually brief
LOCK_FILE = ".lock"
LOCK_POLL = 0.05  # seconds between two looks at the stop flag while the folder lock is held by someone else

if os.name == "nt":
    import msvcrt

    def _lock_file(handle, cancelled=None):
        handle.seek(0)
        # LK_LOCK itself waits about 10 seconds and then reports EDEADLOCK, so it is asked again. LK_NBLCK, used when
        # there is a stop flag to look at, reports EACCES at once while someone else holds the lock.
        busy = (errno.EDEADLOCK,) if cancelled is None else (errno.EDEADLOCK, errno.EACCES)
        while True:
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK if cancelled is None else msvcrt.LK_NBLCK, 1)
                return
            except OSError as error:
                if error.errno not in busy:
                    raise
                if cancelled is not None:
                    _wait_or_stop(cancelled)

    def _unlock_file(handle):
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock_file(handle, cancelled=None):
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | (0 if cancelled is None else fcntl.LOCK_NB))
                return
            except BlockingIOError:
                _wait_or_stop(cancelled)

    def _unlock_file(handle):
        fcntl.flock(handle, fcntl.LOCK_UN)


def _wait_or_stop(cancelled):
    """Wait one poll of the lock, or raise LockCancelled when the stop flag is already true."""
    if cancelled():
        raise LockCancelled
    time.sleep(LOCK_POLL)


def _take(lock, cancelled):
    """Take a threading lock, asking the stop flag between short waits when there is one."""
    if cancelled is None:
        lock.acquire()
        return
    while not lock.acquire(timeout=LOCK_POLL):
        if cancelled():
            raise LockCancelled


if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    # Owner, SYSTEM and Administrators only, and no access inherited from the parent folder.
    PRIVATE_FOLDER_SDDL = "D:P(A;OICI;FA;;;OW)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)"
    ERROR_ALREADY_EXISTS = 183
    SDDL_REVISION_1 = 1

    class SecurityAttributes(ctypes.Structure):
        _fields_ = [
            ("nLength", wintypes.DWORD), ("lpSecurityDescriptor", wintypes.LPVOID), ("bInheritHandle", wintypes.BOOL),
        ]

    def _create_private_directory(path):
        """Create one folder that only its owner, SYSTEM and Administrators can use, in a single step.

        Returns True when it created the folder and False when there already was one, which is left exactly as it was.
        Raises OSError for any other failure.
        """
        advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        convert = advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW
        convert.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(wintypes.LPVOID), wintypes.PDWORD]
        convert.restype = wintypes.BOOL
        create = kernel32.CreateDirectoryW
        create.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(SecurityAttributes)]
        create.restype = wintypes.BOOL
        free = kernel32.LocalFree
        free.argtypes = [wintypes.LPVOID]
        free.restype = wintypes.LPVOID
        descriptor = wintypes.LPVOID()
        if not convert(PRIVATE_FOLDER_SDDL, SDDL_REVISION_1, ctypes.byref(descriptor), None):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            attributes = SecurityAttributes(ctypes.sizeof(SecurityAttributes), descriptor, False)
            if create(os.fspath(path), ctypes.byref(attributes)):
                return True
            code = ctypes.get_last_error()
            if code == ERROR_ALREADY_EXISTS:
                return False
            raise ctypes.WinError(code)
        finally:
            free(descriptor)
else:
    def _create_private_directory(path):
        raise OSError("Private folders are only made on Windows.")


_private_folder_warned = False


def _make_folder(directory):
    """Create the chats folder and any missing parents; a folder that exists is left alone.

    On Windows a new chats folder is made private to this user, SYSTEM and Administrators in the same call that
    creates it, so it is never open to anyone else, even briefly. If Windows refuses, the folder is made as
    before and the app says so once. Other systems create it with mode 0o700.
    """
    global _private_folder_warned
    if directory.is_dir():
        return
    if os.name == "nt":
        directory.parent.mkdir(parents=True, exist_ok=True)
        try:
            if _create_private_directory(directory) or directory.is_dir():
                return
        except OSError as error:
            if not _private_folder_warned:
                _private_folder_warned = True
                print(f"Could not make the chats folder private to this user: {error}", file=sys.stderr)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)


_lock_depth = 0  # how many locked() blocks this program is inside; only the thread holding LOCK changes it


@contextmanager
def locked(directory, cancelled=None):
    """Hold the chats folder against every other save and delete, in this program and in others.

    The terminal, the browser server and the chats command can all run at once, so a lock
    inside one program is not enough: the lock is on a file in the folder, which the operating
    system releases if the program dies. A caller that loads, changes and saves a chat holds
    it around all three; the save inside takes it again without waiting. Creates the folder.

    With `cancelled`, a function that says whether the caller was stopped, the wait for a lock someone else holds is made
    in short steps that ask it, and raises LockCancelled instead of waiting on: the lock is then not held.
    """
    global _lock_depth
    _take(LOCK, cancelled)
    try:
        if _lock_depth:
            _lock_depth += 1
            try:
                yield
            finally:
                _lock_depth -= 1
            return
        directory = Path(directory)
        _make_folder(directory)
        with open(directory / LOCK_FILE, "a+b") as handle:
            _lock_file(handle, cancelled)
            _lock_depth = 1
            try:
                yield
            finally:
                _lock_depth = 0
                _unlock_file(handle)
    finally:
        LOCK.release()


def _tombstone(chat_id):
    """What a deleted chat's file holds instead: no text from the chat, only that it was deleted."""
    return {"format": FORMAT, "version": VERSION, "id": chat_id, "deleted": True}


def _is_tombstone(path):
    """Whether path holds a deleted chat's note. A file that exists but cannot be read raises
    OSError, so a save fails and is tried again rather than guessing it was not deleted."""
    try:
        text = _retry_locked(lambda: path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return False
    return isinstance(data, dict) and data.get("format") == FORMAT and data.get("deleted") is True


def _retry_locked(action):
    """Run action, again for a while if Windows says another program has the file open."""
    for attempt in range(REPLACE_TRIES):
        try:
            return action()
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(0.05)


def _write_temporary(directory, stem, chat):
    """Write the chat to a new temporary file that only this user can read (on Linux and macOS)."""
    while True:
        temporary = directory / f"{stem}.{secrets.token_hex(4)}.tmp"
        try:
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
        except FileExistsError:
            continue
        try:
            with open(descriptor, "w", encoding="utf-8", newline="\n") as file:
                json.dump(chat, file, ensure_ascii=False, indent=1)
                file.flush()
                if os.fstat(file.fileno()).st_size > MAX_CHAT_BYTES:
                    # A file this size would never be opened again, so it must not replace the one that can be.
                    raise ChatSaveTooLarge(
                        f"Saved chat {stem} is too large to save: it would be over {MAX_CHAT_BYTES // (1024 * 1024)} MiB."
                    )
                os.fsync(file.fileno())  # on disk before it replaces the old file, so a power cut keeps one whole version
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return temporary


def save_chat(directory, chat, *, new=False, written=False):
    """Write the chat as <id>.json: to a temporary file in the same folder, then into place.

    With new, the chat has never been saved: if another file already has its id, it gets a new
    id rather than replacing that file. With written, this program wrote the file before, so a
    file that is gone was deleted (also by hand) and is not written again. Raises ChatDeleted
    when the id was deleted;
    ChatStoreError for a bad id; and OSError (or ValueError for text that cannot be encoded)
    when the file cannot be written. On an error the old file, if any, is left as it was. The
    whole save holds the folder lock, so no delete or other save can come in between.
    """
    target = _path(directory, chat.get("id"))
    directory = target.parent
    with locked(directory):
        while new and target.exists():
            chat["id"] = new_id()
            target = _path(directory, chat["id"])
        if _is_tombstone(target) or written and not target.exists():
            raise ChatDeleted(f"Saved chat {target.stem} was deleted.")
        _replace(directory, target, chat)


TEMPORARY = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}\.[0-9a-f]{8}\.tmp")


def _remove_temporaries(directory, required=None):
    """Remove what saves that were killed before they finished left behind, for any chat.

    Only called while holding the folder lock, when no save can be running in any program.
    A leftover another program has open is skipped and goes with a later save, except one of
    the chat named by required: that raises, so a delete never reports success while its text
    is still on disk.
    """
    for leftover in Path(directory).glob("*.tmp"):
        if TEMPORARY.fullmatch(leftover.name):
            if leftover.name.startswith(f"{required}."):
                _retry_locked(lambda: leftover.unlink(missing_ok=True))
                continue
            try:
                leftover.unlink(missing_ok=True)
            except OSError:
                pass


def _replace(directory, target, data):
    _remove_temporaries(directory)
    temporary = _write_temporary(directory, target.stem, data)
    try:
        _retry_locked(lambda: os.replace(temporary, target))
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    _sync_folder(directory)


def _sync_folder(directory):
    """Help the replace survive a power cut. Linux and macOS need the folder synced too; Windows
    cannot open a folder this way, and NTFS commits the rename in its journal.

    Best effort: the replace has already happened, so a failure here must not report the save
    or delete as failed, which would make a caller write the chat again under another id.
    """
    if os.name == "nt":
        return
    try:
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError:
        pass


# "language" on a message is the reply language older chats were saved with: still read, checked if present, and
# never written. The chat's own "language" is now always "en".
_MESSAGE_FIELDS = {"time": str, "language": str, "turn": str, "lookup": bool, "truncated": bool}


def _valid_message(message, index):
    return (
        isinstance(message, dict)
        and message.get("role") == ("assistant" if index % 2 else "user")
        and isinstance(message.get("content"), str)
        and all(isinstance(message[key], kind) for key, kind in _MESSAGE_FIELDS.items() if key in message)
    )


def _check(chat, chat_id):
    """Raise ChatStoreError unless chat has the shape this app writes."""
    if not isinstance(chat, dict) or chat.get("format") != FORMAT:
        raise ChatStoreError(f"{chat_id} is not a CsoulGPT saved chat.")
    if chat.get("version") != VERSION:
        raise ChatStoreError(f"Saved chat {chat_id} has version {chat.get('version')!r}; this app reads version {VERSION}.")
    damaged = (
        chat.get("id") != chat_id
        or not all(isinstance(chat.get(key), str) for key in ("title", "created", "updated", "source", "model"))
        or not isinstance(chat.get("language", ""), str)
        or not isinstance(chat.get("replay_of"), (str, type(None)))
        or not isinstance(chat.get("settings"), dict)
        or not isinstance(chat.get("messages"), list)
        or len(chat["messages"]) % 2
        or not all(_valid_message(message, i) for i, message in enumerate(chat["messages"]))
    )
    if damaged:
        raise ChatStoreError(f"Saved chat {chat_id} is damaged.")


def _stamp_of(status):
    return status.st_size, status.st_mtime_ns, status.st_ino, status.st_dev


def stamp(directory, chat_id):
    """(size, modification time, file identity) of a saved chat's file, or None when it is gone.

    A cheap way to see that the file is still the one that was read: every save and delete replaces the file.
    """
    try:
        return _stamp_of(_path(directory, chat_id).stat())
    except OSError:
        return None


class LoadedChat(dict):
    """A saved chat as load_chat() read it: an ordinary chat that also holds the stamp of the very file it came from.

    The stamp is taken from the open file, not from a second look at its path, so a path that cannot be examined later
    cannot leave a chat without one. It is not part of the chat and is never saved.
    """

    stamp = None


def load_chat(directory, chat_id, cancelled=None):
    """Read a saved chat. With `cancelled`, a function that says whether the caller was stopped, the wait for the
    in-program lock (held by a save that is itself waiting for another program) raises LockCancelled instead."""
    path = _path(directory, chat_id)
    _take(LOCK, cancelled)  # a reader holding the file open would stop a save from replacing it on Windows
    try:
        for attempt in range(REPLACE_TRIES):
            try:
                with open(path, encoding="utf-8") as file:
                    # The size of the file just opened, so the check, the stamp and the read are about the same file.
                    status = os.fstat(file.fileno())
                    if status.st_size > MAX_CHAT_BYTES:
                        raise ChatTooLarge(
                            f"Saved chat {chat_id} is too large to open: it is over {MAX_CHAT_BYTES // (1024 * 1024)} MiB."
                        )
                    chat = json.load(file)
                break
            except FileNotFoundError:
                raise ChatMissing(f"There is no saved chat {chat_id}.") from None
            except PermissionError as error:  # on Windows, briefly, while another program has it open
                if attempt == REPLACE_TRIES - 1:
                    raise ChatUnreadable(f"Saved chat {chat_id} could not be read: {error}") from error
                time.sleep(0.05)
            except OSError as error:
                raise ChatUnreadable(f"Saved chat {chat_id} could not be read: {error}") from error
            except (ValueError, RecursionError) as error:  # bad JSON or bad UTF-8: the file is damaged
                raise ChatStoreError(f"Saved chat {chat_id} could not be read: {error}") from error
    finally:
        LOCK.release()
    if isinstance(chat, dict) and chat.get("format") == FORMAT and chat.get("deleted") is True:
        raise ChatDeleted(f"Saved chat {chat_id} was deleted.")
    _check(chat, chat_id)
    loaded = LoadedChat(chat)
    loaded.stamp = _stamp_of(status)
    return loaded


SUMMARY_KEY = re.compile(r"[0-9a-f]{64}")


def _valid_summary(entry):
    """Whether one entry of a chat's summaries has the shape compaction writes."""
    if not isinstance(entry, dict):
        return False
    start, end = entry.get("start"), entry.get("end")
    return (
        isinstance(entry.get("key"), str) and SUMMARY_KEY.fullmatch(entry["key"]) is not None
        and isinstance(entry.get("model"), str)
        and isinstance(entry.get("text"), str) and bool(entry["text"].strip())
        and all(isinstance(value, int) and not isinstance(value, bool) for value in (start, end))
        and 0 <= start < end
    )


def valid_summaries(chat):
    """The well-formed entries of the chat's `summaries` field: older text compaction wrote for the model.

    A field that is missing, is not a list, or holds a malformed entry is ignored entry by entry; it never
    makes the chat unreadable, because the messages do not depend on it. Entries are plain dicts with the
    key, model, start and end (absolute exchange indices) and text.
    """
    entries = chat.get("summaries") if isinstance(chat, dict) else None
    return [entry for entry in entries if _valid_summary(entry)] if isinstance(entries, list) else []


def add_summaries(chat, entries):
    """Add summary entries a chat does not hold yet (by key) and return how many were added.

    Never touches the chat's messages, and adds no field when there is nothing to add. A `summaries`
    field that is not a list is replaced when something is added.
    """
    known = {entry["key"] for entry in valid_summaries(chat)}
    fresh = []
    for entry in entries:
        if _valid_summary(entry) and entry["key"] not in known:
            fresh.append(dict(entry))
            known.add(entry["key"])
    if fresh:
        if not isinstance(chat.get("summaries"), list):
            chat["summaries"] = []
        chat["summaries"].extend(fresh)
    return len(fresh)


def summary(chat):
    return {
        "id": chat["id"],
        "title": chat["title"],
        "created": chat["created"],
        "updated": chat["updated"],
        "source": chat["source"],
        "model": chat["model"],
        "messages": len(chat["messages"]),
    }


UNREADABLE = "unreadable"


class Listing(NamedTuple):
    """What list_status found: the chats, newest first; a problem (None or UNREADABLE); and how many files were skipped."""

    chats: list
    problem: str | None
    skipped: int


def list_status(directory):
    """List the saved chats and say why the list may be short. Never writes, creates or deletes anything.

    A folder that does not exist yet is an empty list with no problem. A folder that exists but cannot be
    listed (permission, a file in its place, a drive that went away) has problem UNREADABLE and no chats, so
    "empty" and "cannot look" are never confused. A file that is not a usable saved chat (damaged, an unknown
    format, no valid source) is skipped, left as it is, and counted. A deleted chat's note is not counted.
    """
    try:
        paths = [path for path in Path(directory).iterdir() if path.suffix == ".json" and is_valid_id(path.stem)]
    except FileNotFoundError:
        return Listing([], None, 0)
    except OSError:
        return Listing([], UNREADABLE, 0)
    found, skipped = [], 0
    for path in paths:
        try:
            found.append(summary(load_chat(directory, path.stem)))
        except ChatDeleted:
            continue
        except ChatMissing:
            continue  # removed while the list was being made
        except ChatStoreError:  # damaged, unknown format, or a file that cannot be read now
            skipped += 1
    found.sort(key=lambda item: (item["updated"], item["id"]), reverse=True)
    return Listing(found, None, skipped)


def list_chats(directory):
    """Summaries of the saved chats, newest first. Files that cannot be read are skipped."""
    return list_status(directory).chats


def delete_chat(directory, chat_id, *, source=None):
    """Delete one saved chat. False when there was none.

    With source, only a chat made there is deleted: the browser passes "browser", so it cannot remove a terminal
    chat. The check is made under the folder lock, on the chat as it is when it is replaced.

    The file is replaced, in one step, by a short note that the chat was deleted. It holds no
    text from the chat, and no save writes that id again, so a chat still open in the terminal
    or the browser stays deleted. A failed or interrupted delete leaves the chat as it was.
    Raises ChatStoreError when the file is not a saved chat (or not one made at source), so no other file is changed.
    """
    path = _path(directory, chat_id)
    if not path.parent.is_dir():
        return False
    with locked(path.parent):
        try:
            saved = load_chat(directory, chat_id)
        except (ChatDeleted, ChatMissing):
            saved = None
        # Checked before anything is removed, so a refused delete changes no file, its leftovers included.
        if source is not None and saved is not None and saved["source"] != source:
            raise ChatStoreError(f"Saved chat {chat_id} was not made in the {source}.")
        _remove_temporaries(path.parent, required=chat_id)  # a killed save may have left the chat's text there
        if saved is None:
            return False
        _replace(path.parent, path, _tombstone(chat_id))
    return True


def replay_inputs(chat):
    """Terminal input lines that send the chat's user messages again, in order, in English.

    Any language the chat was saved with is ignored. A lookup is sent as /lookup followed by its
    text. A message of several lines, or one that starts with "/", goes in a /paste block as a
    single item, so none of its lines can end the block or be taken for a command. An item may
    hold line breaks: the terminal never types one, but the chat reads it as the whole message.
    """
    lines = []
    for message in chat["messages"]:
        if message.get("role") != "user":
            continue
        text = message["content"]
        if message.get("lookup"):
            lines.append(f"{LOOKUP_COMMAND} {text}")
        elif ("\n" in text or text != text.strip() or text.lstrip().startswith("/")) and text != PASTE_END:
            # Typed lines lose their outer spaces and can be commands; a paste keeps the text as it is.
            # The chat sends a typed /end as text, and as a paste item it would end the block.
            lines += [PASTE_COMMAND, text, PASTE_END]
        else:
            lines.append(text)
    return lines


class Recorder:
    """Saves a terminal chat turn by turn."""

    def __init__(self, directory, *, model, settings, replay_of=None):
        self.directory = Path(directory)
        self.model, self.settings, self.replay_of = model, settings, replay_of
        self.chat = None
        self.written = False  # whether the chat's file has been written
        self.deleted = False  # the chat was deleted while open, so it is not saved again
        self.warned = False

    def start_over(self):
        """Begin a new chat with the next turn (the user typed /reset)."""
        self.chat, self.written, self.deleted = None, False, False

    def record(self, prompt, reply, *, lookup=False, truncated=False, summaries=()):
        """Add a finished turn and save the chat. Never raises.

        summaries are compaction entries for the chat's older messages, saved beside them (see add_summaries).

        A failed save keeps the turn in memory, so the next save writes it too. A chat that was
        deleted while it was open is not saved again until /reset starts a new one.
        """
        if self.deleted:
            return
        try:
            new = self.chat is None
            if new:
                self.chat = new_chat(
                    model=self.model, source="terminal", settings=self.settings, replay_of=self.replay_of,
                )
            add_turn(self.chat, prompt, reply, lookup=lookup, truncated=truncated)
            add_summaries(self.chat, summaries)
            save_chat(self.directory, self.chat, new=new or not self.written, written=self.written)
            self.written = True
        except ChatDeleted:
            self.deleted, self.chat = True, None
            print("This chat was deleted, so it is no longer saved. Type /reset to start a new saved chat.", file=sys.stderr)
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
        directory, model=getattr(args, "model", None), settings=settings, replay_of=getattr(args, "replay_of", None),
    )
