"""Local conversation through Ollama, in English unless another reply language is chosen."""

import argparse
import math
import sys

from local_chat import (
    APPROVED_LANGUAGES, ChatError, DEFAULT_MAX_TOKENS, DEFAULT_MODEL, MAX_REPLY_TOKENS, chat, check_ollama,
    ollama_endpoint, supports_thinking,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    conversation = subcommands.add_parser("chat", help="Chat with a local Ollama model.")
    conversation.add_argument("--prompt")
    conversation.add_argument(
        "--language", choices=APPROVED_LANGUAGES, default="en", help="Reply language (default: %(default)s).",
    )
    browser = subcommands.add_parser("web", help="Open CsoulGPT in a local browser.")
    browser.add_argument("--no-browser", action="store_true", help="Print the URL without opening a browser.")
    browser.set_defaults(language="en")  # the browser sends its own language with each request
    for command in (conversation, browser):
        command.add_argument("--model", default=DEFAULT_MODEL)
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
    if args.check:
        print(f"Ready: {args.model} via Ollama (thinking {'on' if args.think else 'off'}).")
        return 0
    if args.command == "web":
        from browser_chat import serve

        return serve(args)
    return chat(args)


if __name__ == "__main__":
    raise SystemExit(main())
