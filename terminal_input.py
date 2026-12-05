"""Collect multi-line input for the chat: a pasted block, or text piped in.

This is core logic only. It never prints or prompts; the caller supplies the way to read, so
another runtime, such as a phone app, can reuse it.
"""

from typing import NamedTuple


PASTE_COMMAND = "/paste"
PASTE_END = "/end"
MAX_PASTE_CHARS = 1_048_576
MAX_STDIN_BYTES = 1_048_576


class PasteResult(NamedTuple):
    """The outcome of one pasted block.

    status says what to do with it: "sent" (text holds the message), "empty", "too_long",
    "cancelled" or "eof". text is None unless status is "sent".

    ended says how reading stopped: "end" (the end line), "eof" or "cancelled" (Ctrl+C). It
    matters for "too_long", which is reported however an oversized paste ended: with ended
    "eof" there is no more input to read.
    """

    text: str | None
    status: str
    ended: str


def collect_paste(read_line, limit=MAX_PASTE_CHARS):
    """Read lines until a line that is exactly PASTE_END and return them as one PasteResult.

    read_line() returns one line without its newline, or raises EOFError or KeyboardInterrupt,
    neither of which escapes. Every line before the end line is text, including lines that
    look like commands. limit counts characters, joining newlines included. A paste past it
    is dropped, but its lines are still read up to the end line, so none of them is left
    over to be taken as a message of its own.
    """
    lines = []
    size = -1  # the first line has no joining newline
    too_long = False
    try:
        while (line := read_line()) != PASTE_END:
            if too_long:
                continue
            size += len(line) + 1
            if size > limit:
                too_long = True
                lines.clear()
            else:
                lines.append(line)
        ended = "end"
    except EOFError:
        ended = "eof"
    except KeyboardInterrupt:
        ended = "cancelled"
    if too_long:
        return PasteResult(None, "too_long", ended)
    if ended != "end":
        return PasteResult(None, ended, ended)
    text = _trim_blank_lines(lines)
    return PasteResult(text, "sent", ended) if text else PasteResult(None, "empty", ended)


def _trim_blank_lines(lines):
    """Join the lines without the blank ones around them, keeping the first line's indentation."""
    first, after_last = 0, len(lines)
    while first < after_last and not lines[first].strip():
        first += 1
    while after_last > first and not lines[after_last - 1].strip():
        after_last -= 1
    return "\n".join(lines[first:after_last]).rstrip()


def decode_stdin(data, limit=MAX_STDIN_BYTES):
    """Decode piped bytes as UTF-8, with an optional BOM, and give every line ending as LF.

    Raise ValueError for more than limit bytes or for bytes that are not valid UTF-8.
    """
    if len(data) > limit:
        raise ValueError("Piped input is larger than 1 MiB.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("Piped input is not valid UTF-8.") from error
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_stdin(stream_buffer, limit=MAX_STDIN_BYTES):
    """Read and decode a binary stream, taking at most one byte more than the limit."""
    return decode_stdin(stream_buffer.read(limit + 1), limit)
