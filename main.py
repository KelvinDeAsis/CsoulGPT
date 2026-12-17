"""Local conversation through Ollama, always in English."""

import argparse
import math
import sys

import chat_store
from knowledge import find_pack, pack_status
from local_chat import (
    ENGLISH_ONLY, ChatError, DEFAULT_MAX_TOKENS, DEFAULT_MODEL, MAX_REPLY_TOKENS, RERANK_ENV, chat, check_ollama,
    SummaryCache, ollama_endpoint, rerank_model, rerank_setup, supports_thinking,
)
from terminal_input import MAX_STDIN_BYTES, read_stdin


CHATS_HELP = (
    f"Folder for saved chats (default: {chat_store.CHATS_ENV}, else the chats folder next to the app)"
)


def show_saved_chats(args):
    """Run the chats command: list, show or delete saved chats. No model is involved."""
    directory = chat_store.chats_dir(args.chats)
    try:
        if args.action == "list":
            found = chat_store.list_chats(directory)
            if not found:
                print(f"No saved chats in {directory}.")
            for item in found:
                print(f"{item['id']}  {item['updated']}  {item['messages']} messages  {item['title']}")
        elif args.id is None:
            print(f"chats {args.action} needs a chat id.", file=sys.stderr)
            return 2
        elif args.action == "show":
            saved = chat_store.load_chat(directory, args.id)
            # New chats are saved as "en"; an old chat shows the reply language it was saved with.
            print(f"{saved['id']}  {saved.get('model')}  {saved.get('language', 'en')}  {saved.get('created')}")
            for message in saved["messages"]:
                print(f"{'You' if message.get('role') == 'user' else 'Bot'}> {message.get('content')}")
        elif chat_store.delete_chat(directory, args.id):
            print(f"Deleted {args.id}.")
        else:
            print(f"There is no saved chat {args.id}.", file=sys.stderr)
            return 1
    except chat_store.ChatStoreError as error:
        print(error, file=sys.stderr)
        return 1
    except OSError as error:
        print(f"Could not use the chats folder {directory}: {error}", file=sys.stderr)
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    conversation = subcommands.add_parser("chat", help="Chat with a local Ollama model.")
    source = conversation.add_mutually_exclusive_group()
    source.add_argument("--prompt")
    source.add_argument(
        "--stdin", action="store_true", help="Read one message from piped input (UTF-8, up to 1 MiB) and print one reply.",
    )
    source.add_argument(
        "--replay", metavar="ID",
        help="Send the messages of a saved chat again, in order, with its model (see the chats command).",
    )
    # Removed: CsoulGPT replies in English only. Still accepted, so an old command line prints a note instead of failing.
    conversation.add_argument("--language", nargs="?", const="", help=argparse.SUPPRESS)
    conversation.add_argument(
        "--lookup", action="store_true",
        help="Look the --prompt or --stdin message up in the offline knowledge pack before replying.",
    )
    saved_chats = subcommands.add_parser("chats", help="List, show or delete saved chats.")
    saved_chats.add_argument("action", choices=("list", "show", "delete"))
    saved_chats.add_argument("id", nargs="?", help="The chat id, for show and delete.")
    saved_chats.add_argument("--chats", metavar="PATH", help=CHATS_HELP)
    browser = subcommands.add_parser("web", help="Open CsoulGPT in a local browser.")
    browser.add_argument("--no-browser", action="store_true", help="Print the URL without opening a browser.")
    # The browser takes no piped message.
    browser.set_defaults(stdin=False, lookup=False)
    for command in (conversation, browser):
        command.add_argument("--model", help=f"Ollama model (default: {DEFAULT_MODEL}, or the replayed chat's).")
        command.add_argument("--chats", metavar="PATH", help=CHATS_HELP)
        command.add_argument("--no-save", action="store_true", help="Do not save this conversation.")
        command.add_argument(
            "--pack", metavar="PATH",
            help="Knowledge pack for lookups (default: CSOULGPT_PACK, else the last .sqlite file by name in the packs folder)",
        )
        command.add_argument(
            "--rerank-model", metavar="MODEL",
            help="Embedding model that re-ranks lookup results by meaning (default: "
            f"{RERANK_ENV}, else a built-in choice). 'off' turns re-ranking off.",
        )
        command.add_argument("--temperature", type=float, default=0.7)
        command.add_argument(
            "--max-tokens", type=int,
            help=f"Maximum reply tokens (default: {DEFAULT_MAX_TOKENS}). "
            "The default can grow once for a reply that hits the limit before any text.",
        )
        command.add_argument(
            "--no-compact", action="store_true",
            help="Do not summarize older messages of a long chat; the oldest are dropped when they no longer fit.",
        )
        command.add_argument("--check", action="store_true", help="Check whether Ollama and the model are ready.")
        command.add_argument(
            "--think", choices=("auto", "on", "off"), default="auto",
            help="Use the model's thinking mode: auto follows Ollama's reported capabilities (default: %(default)s).",
        )
    args = parser.parse_args()
    if getattr(args, "language", None) is not None:
        print(ENGLISH_ONLY.format("--language"), file=sys.stderr)
    if args.command == "chats":
        return show_saved_chats(args)
    # A one-shot message leaves no file, so scripts and evaluations are not logged.
    directory = chat_store.chats_dir(args.chats)
    args.chats = None if args.no_save or getattr(args, "prompt", None) is not None or args.stdin else directory
    replayed = None
    if getattr(args, "replay", None) is not None:
        try:
            replayed = chat_store.load_chat(directory, args.replay)
        except chat_store.ChatStoreError as error:
            print(error, file=sys.stderr)
            return 1
        if args.model is None:
            args.model = replayed.get("model")
        args.replay_lines = chat_store.replay_inputs(replayed)
        args.replay_of = replayed["id"]
    if args.model is None:
        args.model = DEFAULT_MODEL
    if args.lookup and args.prompt is None and not args.stdin:
        parser.error("--lookup needs --prompt or --stdin")
    args.pack = find_pack(args.pack)
    args.compact = not args.no_compact
    # One bounded cache for the process; each browser chat and each terminal session reads and writes only under its
    # own scope (browser_chat.py, csoulgpt/terminal.py), so identical text in two chats never shares a summary.
    args.compaction_cache = SummaryCache()
    args.auto_max_tokens = args.max_tokens is None
    if args.auto_max_tokens:
        args.max_tokens = DEFAULT_MAX_TOKENS
    if not args.model.strip():
        parser.error("--model must not be empty")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be a finite nonnegative number")
    if not 1 <= args.max_tokens <= MAX_REPLY_TOKENS:
        parser.error(f"--max-tokens must be between 1 and {MAX_REPLY_TOKENS}")
    try:
        # Reject a bad OLLAMA_HOST before any command runs, so no path shows a traceback.
        ollama_endpoint()
        if args.check or args.command == "web":
            supported = check_ollama(args.model)
        else:
            supported = args.think == "auto" and supports_thinking(args.model)
    except ChatError as error:
        print(error, file=sys.stderr)
        return 1
    args.think = {"on": True, "off": False}.get(args.think, supported)
    # Re-ranking only matters where a lookup can happen, so Ollama is not asked about the embedding model otherwise.
    args.embed, args.rerank_status = None, None
    if args.check or args.command == "web" or args.prompt is None and not args.stdin or args.lookup:
        args.embed, args.rerank_status = rerank_setup(rerank_model(args.rerank_model))
    if args.check:
        print(f"Ready: {args.model} via Ollama (thinking {'on' if args.think else 'off'}).")
        print(pack_status(args.pack)[1])
        print(args.rerank_status)
        return 0
    if args.command == "web":
        from browser_chat import serve

        return serve(args)
    if args.stdin:
        try:
            args.prompt = read_stdin(sys.stdin.buffer, MAX_STDIN_BYTES)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("Reply cancelled.", file=sys.stderr)
            return 130
    if replayed is not None:
        print(f"Replaying chat {replayed['id']}: {len(replayed['messages'])} messages with {args.model}.")
    return chat(args)


if __name__ == "__main__":
    raise SystemExit(main())
