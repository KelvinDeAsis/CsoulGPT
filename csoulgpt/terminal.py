"""The terminal chat: commands, pasted text, and printing replies as they stream."""

import sys

import chat_store
import knowledge
from terminal_input import MAX_PASTE_CHARS, PASTE_COMMAND, PASTE_END, collect_paste

from . import compaction
from .errors import ChatError, ReplyTruncated
from .language import APPROVED_LANGUAGES, LANGUAGES, shortcut_reply, suggested_language, translation_task
from .prompts import chat_messages, conversation, lookup_messages
from .replies import EMPTY_REPLY, EXCERPTS_LACKING, NO_TEXT_LIMIT, stream_reply


PASTE_HINT = f"Paste your text, then type {PASTE_END} on its own line to send it. Ctrl+C cancels."
PASTE_TOO_LONG = f"That paste is longer than {MAX_PASTE_CHARS:,} characters, so it was not sent."
LOOKUP_COMMAND = "/lookup"
LOOKUP_USAGE = f"Type {LOOKUP_COMMAND} followed by a question, for example: {LOOKUP_COMMAND} What is the capital of Australia?"
COMPACTING_NOTICE = "Summarizing earlier messages…"


def language_command(words, current):
    """Handle the words after /language and return the reply language to use from now on."""
    approved = ", ".join(APPROVED_LANGUAGES)
    if not words:
        print(f"Reply language: {LANGUAGES[current]} ({current}). Available: {approved}.")
    elif len(words) == 1 and words[0] in APPROVED_LANGUAGES:
        current = words[0]
        print(f"Reply language: {LANGUAGES[current]}.")
    else:
        print(f"Unknown reply language. Use /language with one of: {approved}.")
    return current


def print_language_tip(prompt, language):
    suggestion = suggested_language(prompt, language)
    if suggestion:
        print(f"Tip: type /language {suggestion} to get replies in {LANGUAGES[suggestion]}.")


def read_paste(read_line=input):
    """Collect a pasted block at the terminal and report why, when it is not to be sent."""
    print(PASTE_HINT)
    paste = collect_paste(lambda: read_line("... "))
    if paste.ended != "end":
        print()  # leave the unfinished input line
    if paste.status == "empty":
        print("Nothing to send.")
    elif paste.status == "too_long":
        print(PASTE_TOO_LONG)
    elif paste.status == "cancelled":
        print("Paste cancelled.")
    return paste


def chat(args):
    one_shot = args.prompt is not None
    history = []
    pending = None
    language = getattr(args, "language", "en")
    pack = getattr(args, "pack", None)
    recorder = None if one_shot else chat_store.recorder_for(args)  # None: saving is off
    replay = iter(getattr(args, "replay_lines", None) or ())
    # With compaction, the whole conversation is kept and older messages are summarized when they no longer fit;
    # without it (--no-compact), what was sent is what is kept, as before.
    compact = getattr(args, "compact", False)

    def read_line(label):  # saved chat lines first, then the keyboard
        line = next(replay, None)
        if line is None:
            return input(label)
        print(f"{label}{line}")
        return line

    if not one_shot:
        print(f"CsoulGPT | {args.model} via Ollama | thinking {'on' if args.think else 'off'}")
        print(f"Type {PASTE_COMMAND} to send several lines as one message (end with {PASTE_END}), "
              "/continue after a cut-off reply,\n"
              "/language to see or change the reply language, /reset to clear the conversation, or /exit to quit.")
        print(f"Type {LOOKUP_COMMAND} <question> to look something up in the offline knowledge pack.")
        if getattr(args, "rerank_status", None):
            print(args.rerank_status)

    while True:
        try:
            prompt = (args.prompt if one_shot else read_line("You> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        partial = None
        turn_language = language
        passages = None  # a list on a lookup turn: the excerpts that go with the question
        looking = one_shot and getattr(args, "lookup", False)  # the pack is still to be searched
        if not one_shot:
            if prompt == PASTE_COMMAND:
                paste = read_paste(read_line)
                if paste.ended == "eof":
                    return 0
                if paste.status != "sent":
                    continue
                prompt = paste.text  # text, even where it looks like a command
            elif prompt == "/exit":
                return 0
            elif prompt == "/reset":
                history.clear()
                pending = None
                if recorder:
                    recorder.start_over()
                print("Conversation reset.")
                continue
            elif prompt.split()[:1] == ["/language"]:
                language = language_command(prompt.split()[1:], language)
                continue
            elif prompt.split()[:1] == [LOOKUP_COMMAND]:
                words = prompt.split(maxsplit=1)
                if len(words) == 1:
                    print(LOOKUP_USAGE)
                    continue
                prompt, looking = words[1], True
            elif prompt == "/continue":
                if pending is None:
                    print("There is no cut-off reply to continue.")
                    continue
                prompt, partial, turn_language, passages = pending
            if not prompt:
                continue
            if partial is None and not looking:
                last = pending[1] if pending else history[-1]["content"] if history else None
                counted = shortcut_reply(prompt, last, language)
                if counted is not None:
                    print(f"Bot> {counted}")
                    if pending:  # keep the counted cut-off text in the conversation
                        history = [*history, {"role": "user", "content": pending[0]}, {"role": "assistant", "content": pending[1]}]
                        if recorder:
                            recorder.record(*pending[:2], language=pending[2], lookup=pending[3] is not None, truncated=True)
                    history = [*history, {"role": "user", "content": prompt}, {"role": "assistant", "content": counted}]
                    if recorder:
                        recorder.record(prompt, counted, language=language)
                    pending = None
                    continue

        chunks = []
        note = None  # names the articles behind a lookup reply
        without_excerpts = None  # the request without its excerpts, for a reply that finds they do not answer
        # A lookup may rightly repeat an earlier answer to the same question, so it is not checked for repeats.
        previous = history[-1]["content"] if history and partial is None and not looking else None
        memory = None
        try:
            if not prompt:
                raise ChatError("Enter a nonempty prompt.")
            if looking:
                passages = knowledge.lookup(pack, prompt, embed=getattr(args, "embed", None))
            if compact and history:
                saved = recorder.chat if recorder is not None and recorder.chat is not None else None
                memory = compaction.prepare(
                    history, 0, args=args, on_status=lambda status: print(COMPACTING_NOTICE, flush=True),
                    store_summaries=compaction.stored_summaries(saved, args.model, chat_store.valid_summaries) if saved else (),
                )
            if passages is None:
                messages = chat_messages(
                    history, prompt, args.max_tokens, partial, model=args.model, language=turn_language, memory=memory,
                )
            else:
                messages, used = lookup_messages(
                    history, prompt, args.max_tokens, passages, partial, model=args.model, language=turn_language,
                    memory=memory,
                )
                # A continuation may drop excerpts to make room, but the reply as a whole still used them all.
                note = knowledge.sources_note(used if looking else passages)
                if looking:
                    passages = used  # what /continue sends again
                    if used:
                        without_excerpts = chat_messages(
                            history, prompt, args.max_tokens, model=args.model, language=turn_language, memory=memory,
                        )
            translation = translation_task(history, prompt) if partial is None and passages is None else None

            def on_retry(outcome):
                nonlocal note, passages
                if outcome == EXCERPTS_LACKING:  # the retry answers without excerpts, so /continue sends none
                    note, passages = knowledge.sources_note([]), []

            replies = stream_reply(
                args, messages, previous=previous, on_retry=on_retry, translation=translation,
                without_excerpts=without_excerpts,
            )
            for chunk in replies:
                if not chunks and not one_shot:
                    print("Bot> ", end="")
                print(chunk, end="", flush=True)
                chunks.append(chunk)
            answer = "".join(chunks).strip()
            if not answer:
                raise ChatError(EMPTY_REPLY)
        except ReplyTruncated:
            if chunks:
                print()
            segment = "".join(chunks).strip()
            if segment and note:
                print(note)
            if not segment:
                print(NO_TEXT_LIMIT, file=sys.stderr)
                if one_shot:
                    return 1
                continue
            if one_shot:
                print("Reply reached the token limit. Rerun with a larger --max-tokens value.", file=sys.stderr)
                return 1
            pending = prompt, f"{partial}\n{segment}" if partial is not None else segment, turn_language, passages
            print("Reply reached the token limit. Type /continue to keep going.")
            if partial is None:
                print_language_tip(prompt, turn_language)
            continue
        except (ChatError, knowledge.PackError, KeyboardInterrupt) as error:
            if chunks:
                print()
                if note:
                    print(note)
            interrupted = isinstance(error, KeyboardInterrupt)
            print("Reply cancelled." if interrupted else error, file=sys.stderr)
            if one_shot:
                return 130 if interrupted else 1
            continue

        print()
        if note:
            print(note)
        if one_shot:
            return 0
        turns = conversation(messages)
        if partial is not None:
            turns = turns[:-2]  # the cut-off part and the continue request
        if passages is not None or compact:
            # Keep the user's own words, and every earlier exchange: the excerpts that crowded
            # some out of this request are not sent again, and with compaction nothing is trimmed away.
            turns = [*history, {"role": "user", "content": prompt}]
        if partial is not None:
            answer = f"{partial}\n{answer}"
        else:
            print_language_tip(prompt, turn_language)
        history = [*turns, {"role": "assistant", "content": answer}]
        if recorder:
            summaries = ()
            if memory is not None and recorder.chat is not None:  # only what still matches the saved messages
                summaries = compaction.matching_entries(recorder.chat["messages"], memory.unsaved())
            recorder.record(prompt, answer, language=turn_language, lookup=passages is not None, summaries=summaries)
        pending = None
