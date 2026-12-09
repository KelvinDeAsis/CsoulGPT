"""Local conversation through Ollama, in English unless another reply language is chosen."""

import argparse
import math
import sys

from knowledge import find_pack, pack_status
from local_chat import (
    APPROVED_LANGUAGES, ChatError, DEFAULT_MAX_TOKENS, DEFAULT_MODEL, MAX_REPLY_TOKENS, RERANK_ENV, chat, check_ollama,
    ollama_endpoint, rerank_model, rerank_setup, supports_thinking,
)
from terminal_input import MAX_STDIN_BYTES, read_stdin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    conversation = subcommands.add_parser("chat", help="Chat with a local Ollama model.")
    source = conversation.add_mutually_exclusive_group()
    source.add_argument("--prompt")
    source.add_argument(
        "--stdin", action="store_true", help="Read one message from piped input (UTF-8, up to 1 MiB) and print one reply.",
    )
    conversation.add_argument(
        "--language", choices=APPROVED_LANGUAGES, default="en", help="Reply language (default: %(default)s).",
    )
    conversation.add_argument(
        "--lookup", action="store_true",
        help="Look the --prompt or --stdin message up in the offline knowledge pack before replying.",
    )
    browser = subcommands.add_parser("web", help="Open CsoulGPT in a local browser.")
    browser.add_argument("--no-browser", action="store_true", help="Print the URL without opening a browser.")
    # The browser sends its own language with each request, and takes no piped message.
    browser.set_defaults(language="en", stdin=False, lookup=False)
    for command in (conversation, browser):
        command.add_argument("--model", default=DEFAULT_MODEL)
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
        command.add_argument("--check", action="store_true", help="Check whether Ollama and the model are ready.")
        command.add_argument(
            "--think", choices=("auto", "on", "off"), default="auto",
            help="Use the model's thinking mode: auto follows Ollama's reported capabilities (default: %(default)s).",
        )
    args = parser.parse_args()
    if args.lookup and args.prompt is None and not args.stdin:
        parser.error("--lookup needs --prompt or --stdin")
    args.pack = find_pack(args.pack)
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
    return chat(args)


if __name__ == "__main__":
    raise SystemExit(main())
