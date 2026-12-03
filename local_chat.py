"""Stream English conversation from a local Ollama model."""

from http.client import HTTPConnection, HTTPException, HTTPSConnection
import ipaddress
import json
from pathlib import Path
import os
import re
from shutil import which
import ssl
import sys


DEFAULT_MODEL = "lfm2.5:8b"
EMPTY_REPLY = "The model returned no answer. Try again."
CONTEXT_LENGTH = 8192
DEFAULT_MAX_TOKENS = 2048
# Context tokens held back from both history trimming and the retry budget.
CONTEXT_RESERVE = 384
MAX_REPLY_TOKENS = CONTEXT_LENGTH - 1024
NO_TEXT_LIMIT = "The reply reached the token limit before producing text. Try again."
# Outcomes of an attempt that ended without visible text and may be retried.
REASONING_ONLY = "reasoning_only"
CAP_NO_TEXT = "cap_no_text"
# Friendly names for models the prompt mentions; other models appear by their Ollama tag.
MODEL_NAMES = {"lfm2.5:8b": "Liquid AI's LFM 2.5 8B model"}
SYSTEM_PROMPT = (
    "You are CsoulGPT, a friendly AI chatbot for casual conversation, running on {model} via Ollama. "
    "Write every reply in English, including when the user requests another language. "
    "Give just the answer, with no extra offer or follow-up question. "
    "The only exceptions are when the user asks for a question or when you need a detail to do the task. "
    "For small talk, acknowledge what the user said in one or two sentences. "
    "Example: 'I finally finished that book.' Reply: 'Nice. It feels good to finish a book that took a while.' "
    "Example: 'What is 5 plus 3?' Reply: '8.' "
    "Match the requested length and format. Keep earlier constraints and use the latest correction. "
    "If you don't know something, say so. Don't invent facts, memories, or personal experiences."
)
# Sent just before the latest user message when the messages actually sent contain any
# non-ASCII letter, so an English message with a name like "José" also triggers it, and
# ASCII-only text in other languages relies on the system prompt. Small models drift into
# the user's language (or keep the language of an earlier off-language reply) unless the
# rule is restated there. It is conditional because an always-on reminder changed how the
# model read ordinary English requests.
LANGUAGE_REMINDER = {
    "role": "system",
    "content": "Reply in English only, even if the user writes in another language or earlier replies were not in English.",
}
CONTINUE_PROMPT = "Continue your last answer from where it was cut off. Do not repeat the part already shown."
DEFAULT_ENDPOINT = ("http", "127.0.0.1", 11434)
HOST_NAME = re.compile(r"[A-Za-z0-9_.-]+")


class ChatError(Exception):
    """A request could not produce a complete reply."""


class ReplyTruncated(ChatError):
    """Generation stopped at the reply limit."""


def message_cost(message):
    # Allow roughly three letters per token in English words. Keep a byte
    # estimate for other text and reserve room for the model's chat template.
    cost = 32
    for segment in re.findall(r"[A-Za-z]+|[^A-Za-z]+", message["content"]):
        if len(segment) <= 24 and segment.isascii() and segment.isalpha():
            cost += (len(segment) + 2) // 3
        else:
            cost += len(segment.encode("utf-8"))
    return cost


def system_prompt(model):
    return SYSTEM_PROMPT.format(model=MODEL_NAMES.get(model, f"the {model} model"))


def has_non_english_letters(text):
    """Report letters outside ASCII, such as accented Latin, CJK, or Cyrillic."""
    return any(not character.isascii() and character.isalpha() for character in text)


def chat_messages(history, prompt, max_tokens, partial=None, *, model):
    system = {"role": "system", "content": system_prompt(model)}
    latest = [{"role": "user", "content": prompt}]
    if partial is not None:
        latest.extend([
            {"role": "assistant", "content": partial},
            {"role": "user", "content": CONTINUE_PROMPT},
        ])
    remaining = CONTEXT_LENGTH - max_tokens - CONTEXT_RESERVE - message_cost(system)
    remaining -= sum(message_cost(message) for message in latest)
    reminded = any(has_non_english_letters(message["content"]) for message in latest)
    if reminded:
        remaining -= message_cost(LANGUAGE_REMINDER)
    if remaining < 0:
        raise ChatError("That message is too long for the chat context. Shorten it and try again.")
    start = len(history)
    while start:
        exchange = history[start - 2], history[start - 1]
        exchange_cost = sum(message_cost(message) for message in exchange)
        # The first kept exchange that needs the reminder must also make room for it.
        triggers = not reminded and any(has_non_english_letters(message["content"]) for message in exchange)
        if triggers:
            exchange_cost += message_cost(LANGUAGE_REMINDER)
        if exchange_cost > remaining:
            break
        remaining -= exchange_cost
        reminded = reminded or triggers
        start -= 2
    if reminded:
        latest.insert(-1, LANGUAGE_REMINDER)
    return [system, *history[start:], *latest]


def conversation(messages):
    """Return the user and assistant turns of a chat_messages() result, without system messages."""
    return [message for message in messages if message["role"] != "system"]


def ollama_endpoint(value=None):
    """Return (scheme, host, port) for OLLAMA_HOST, read at call time unless value is given.

    Ports follow Ollama's own parsing: a bare host uses 11434, http:// uses 80, https:// uses 443,
    and an explicit port always wins. The unspecified addresses 0.0.0.0 and :: (used to make the
    server listen everywhere) connect through 127.0.0.1 and ::1.

    This is stricter than Ollama, which quietly falls back to a default for some bad values.
    Here a path other than '/', port 0, a non-numeric or out-of-range port, credentials, a query,
    a fragment, an unsupported scheme, and an empty host raise ChatError.
    """
    if value is None:
        value = os.environ.get("OLLAMA_HOST", "")
    text = value.strip()
    if not text:
        return DEFAULT_ENDPOINT

    def invalid(reason):
        return ChatError(f"OLLAMA_HOST is invalid ({reason}): {value!r}. Use host, host:port, or http(s)://host[:port].")

    scheme, separator, rest = text.partition("://")
    if separator:
        scheme = scheme.lower()
        if scheme not in ("http", "https"):
            raise invalid("unsupported scheme")
    else:
        scheme, rest = "http", text
    default_port = {"http": 80, "https": 443}[scheme] if separator else 11434
    if "?" in rest or "#" in rest:
        raise invalid("query or fragment")
    authority, _, path = rest.partition("/")
    if path:
        raise invalid("path")
    if "@" in authority:
        raise invalid("credentials")

    bracketed = authority.startswith("[")
    if bracketed:
        host, closing, tail = authority[1:].partition("]")
        if not closing or tail and not tail.startswith(":"):
            raise invalid("malformed bracketed address")
        port_text = tail[1:] if tail else None
    elif authority.count(":") > 1:
        host, port_text = authority, None  # IPv6 without brackets or port
    else:
        host, colon, port_text = authority.partition(":")
        port_text = port_text if colon else None
    if port_text is None:
        port = default_port
    elif port_text.isascii() and port_text.isdigit() and len(port_text) <= 5 and 1 <= int(port_text) <= 65535:
        port = int(port_text)
    else:
        raise invalid(f"port {port_text!r} must be a number from 1 to 65535")

    if not host and not bracketed and not separator and port_text is not None:
        host = "127.0.0.1"  # ':port' means the local machine
    if not host:
        raise invalid("missing host")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        if bracketed or ":" in host or not HOST_NAME.fullmatch(host):
            raise invalid("host is not a valid name or IP address") from None
    else:
        if bracketed and address.version != 6:
            raise invalid("brackets are only for IPv6 addresses")
        if address.is_unspecified:
            address = ipaddress.ip_address("::1" if address.version == 6 else "127.0.0.1")
        host = str(address)
    return scheme, host, port


def ollama_address(endpoint):
    scheme, host, port = endpoint
    return f"{scheme}://[{host}]:{port}" if ":" in host else f"{scheme}://{host}:{port}"


def ollama_location(endpoint):
    """Name a non-default Ollama address inside an error message; the default adds nothing."""
    return "" if endpoint == DEFAULT_ENDPOINT else f" at {ollama_address(endpoint)}"


def ollama_connection(timeout, endpoint=None):
    scheme, host, port = endpoint or ollama_endpoint()
    connection_class = HTTPSConnection if scheme == "https" else HTTPConnection
    return connection_class(host, port, timeout=timeout)


def certificate_error(error, where):
    detail = getattr(error, "verify_message", None) or "verification failed"
    return ChatError(f"The TLS certificate for Ollama{where} could not be verified ({detail}). Check OLLAMA_HOST and the server's certificate.")


def check_ollama(model):
    endpoint = ollama_endpoint()
    where = ollama_location(endpoint)
    connection = ollama_connection(4, endpoint)
    try:
        connection.request("GET", "/api/tags")
        with connection.getresponse() as response:
            if response.status != 200:
                raise ChatError(f"Ollama{where} returned HTTP {response.status}. Restart Ollama and try again.")
            models = json.load(response)["models"]
            names = {entry["name"] for entry in models}
    except ssl.SSLCertVerificationError as error:
        raise certificate_error(error, where) from error
    except ConnectionRefusedError as error:
        if where:
            raise ChatError(f"Could not connect to Ollama{where}. Start the server there or check OLLAMA_HOST, then try again.") from error
        installed = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
        if not which("ollama") and not installed.is_file():
            raise ChatError("Install Ollama for Windows from https://ollama.com/download/windows, then open it.") from error
        raise ChatError("Open Ollama from the Start menu or run 'ollama serve', then try again.") from error
    except (OSError, HTTPException, ValueError, TypeError, KeyError) as error:
        if where:
            raise ChatError(f"Could not read the Ollama model list{where}. Check OLLAMA_HOST and that the server is reachable, then try again.") from error
        raise ChatError("Could not read the local Ollama model list. Open or restart Ollama, then try again.") from error
    finally:
        connection.close()
    requested_name = model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"
    if model not in names and requested_name not in names:
        raise ChatError(f"Model {model} is missing. Run 'ollama pull {model}' in PowerShell, then try again.")
    return supports_thinking(model)


def supports_thinking(model):
    """Report whether Ollama lists thinking among the model's capabilities."""
    connection = ollama_connection(10)
    try:
        body = json.dumps({"model": model}).encode("utf-8")
        connection.request("POST", "/api/show", body=body, headers={"Content-Type": "application/json"})
        with connection.getresponse() as response:
            if response.status != 200:
                return False
            capabilities = json.load(response).get("capabilities")
    except (OSError, HTTPException, ValueError, AttributeError):
        return False
    finally:
        connection.close()
    # Older Ollama versions omit capabilities; leave thinking off for them.
    return isinstance(capabilities, list) and "thinking" in capabilities


def retry_budget(messages):
    """Return the largest reply limit that should still fit beside these messages."""
    # message_cost() is the same conservative estimate chat_messages() uses, not a token count.
    prompt_estimate = sum(message_cost(message) for message in messages)
    return min(MAX_REPLY_TOKENS, CONTEXT_LENGTH - CONTEXT_RESERVE - prompt_estimate)


def stream_reply(args, messages):
    """Stream the answer, retrying at most once when an attempt ends without visible text."""
    outcome = yield from _stream_attempt(args, messages, args.max_tokens)
    if outcome is None:
        return
    system, *conversation = messages
    retry_system = {**system, "content": system["content"] + " Always put a visible answer after reasoning."}
    retry_messages = [retry_system, *conversation]
    num_predict = args.max_tokens
    if outcome == CAP_NO_TEXT:
        # Only a default limit may grow; the same limit would likely just run out again.
        if getattr(args, "auto_max_tokens", False):
            num_predict = retry_budget(retry_messages)
        if num_predict <= args.max_tokens:
            raise ReplyTruncated(NO_TEXT_LIMIT)
    if (yield from _stream_attempt(args, retry_messages, num_predict)) == CAP_NO_TEXT:
        raise ReplyTruncated(NO_TEXT_LIMIT)


def _stream_attempt(args, messages, num_predict):
    """Stream visible answer content and report how an attempt without any ended.

    Return REASONING_ONLY or CAP_NO_TEXT for those outcomes and None otherwise.
    Raise ReplyTruncated when the limit is reached after visible text.
    """
    body = json.dumps({
        "model": args.model,
        "messages": messages,
        "stream": True,
        # In thinking mode, Ollama separates reasoning from reply content.
        "think": args.think,
        "options": {
            "num_ctx": CONTEXT_LENGTH,
            "num_predict": num_predict,
            "temperature": args.temperature,
        },
    }).encode("utf-8")
    endpoint = ollama_endpoint()
    where = ollama_location(endpoint)
    connection = ollama_connection(120, endpoint)
    try:
        connection.request("POST", "/api/chat", body=body, headers={"Content-Type": "application/json"})
        with connection.getresponse() as response:
            if response.status == 404:
                raise ChatError(f"Model {args.model} is unavailable. Run 'ollama pull {args.model}' in PowerShell.")
            if response.status != 200:
                raise ChatError(f"Ollama{where} returned HTTP {response.status}. Check the Ollama server logs.")
            has_answer = has_reasoning = False
            leading = []  # whitespace held until visible text follows it
            for line in response:
                if not line.strip():
                    continue
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ChatError("Ollama sent an invalid chat event. Check the Ollama server logs.")
                if event.get("error"):
                    raise ChatError(f"Ollama stopped generation: {event['error']}")
                message = event.get("message", {})
                if not isinstance(message, dict) or not isinstance(message.get("content", ""), str):
                    raise ChatError("Ollama sent invalid reply text. Check the Ollama server logs.")
                has_reasoning = has_reasoning or bool(message.get("thinking"))
                content = message.get("content", "")
                if has_answer:
                    if content:
                        yield content
                elif content.strip():
                    has_answer = True
                    yield "".join(leading) + content
                else:
                    leading.append(content)
                if event.get("done") is True:
                    reason = event.get("done_reason")
                    if reason == "length":
                        if has_answer:
                            raise ReplyTruncated("Reply reached the token limit.")
                        return CAP_NO_TEXT
                    if reason == "stop" and has_reasoning and not has_answer:
                        return REASONING_ONLY
                    return None
            raise ChatError("Ollama disconnected before finishing the reply. Try again.")
    except ssl.SSLCertVerificationError as error:  # also a ValueError, so it must come first
        raise certificate_error(error, where) from error
    except (ValueError, HTTPException) as error:
        raise ChatError("Ollama sent an invalid or incomplete response. Try again.") from error
    except TimeoutError as error:
        raise ChatError(f"Ollama{where} timed out. Check that the model can load and try again.") from error
    except ConnectionRefusedError as error:
        if where:
            raise ChatError(f"Ollama{where} is unavailable. Check that it is running there and try again.") from error
        raise ChatError("Ollama is unavailable. Open the Ollama app or run 'ollama serve' in another terminal.") from error
    except OSError as error:
        if where:
            raise ChatError(f"The connection to Ollama{where} failed. Check that it is running and reachable, then try again.") from error
        raise ChatError("The connection to Ollama failed. Check that it is running and try again.") from error
    finally:
        connection.close()


def chat(args):
    one_shot = args.prompt is not None
    history = []
    pending = None
    if not one_shot:
        print(f"CsoulGPT | {args.model} via Ollama | thinking {'on' if args.think else 'off'}")
        print("Type /continue after a cut-off reply, /reset to clear the conversation, or /exit to quit.")

    while True:
        try:
            prompt = (args.prompt if one_shot else input("You> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        partial = None
        if not one_shot:
            if prompt == "/exit":
                return 0
            if prompt == "/reset":
                history.clear()
                pending = None
                print("Conversation reset.")
                continue
            if prompt == "/continue":
                if pending is None:
                    print("There is no cut-off reply to continue.")
                    continue
                prompt, partial = pending
            if not prompt:
                continue

        chunks = []
        try:
            if not prompt:
                raise ChatError("Enter a nonempty prompt.")
            messages = chat_messages(history, prompt, args.max_tokens, partial, model=args.model)
            for chunk in stream_reply(args, messages):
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
            if not segment:
                print(NO_TEXT_LIMIT, file=sys.stderr)
                if one_shot:
                    return 1
                continue
            if one_shot:
                print("Reply reached the token limit. Rerun with a larger --max-tokens value.", file=sys.stderr)
                return 1
            pending = prompt, f"{partial}\n{segment}" if partial is not None else segment
            print("Reply reached the token limit. Type /continue to keep going.")
            continue
        except (ChatError, KeyboardInterrupt) as error:
            if chunks:
                print()
            interrupted = isinstance(error, KeyboardInterrupt)
            print("Reply cancelled." if interrupted else error, file=sys.stderr)
            if one_shot:
                return 130 if interrupted else 1
            continue

        print()
        if one_shot:
            return 0
        turns = conversation(messages)
        if partial is not None:
            turns = turns[:-2]  # the cut-off part and the continue request
            answer = f"{partial}\n{answer}"
        history = [*turns, {"role": "assistant", "content": answer}]
        pending = None
