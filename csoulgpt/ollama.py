"""The Ollama server: its address, the model check, thinking support, and embeddings for re-ranking."""

import functools
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import ipaddress
import json
from pathlib import Path
import os
import re
from shutil import which
import ssl
import time

from .errors import ChatError


DEFAULT_MODEL = "lfm2.5:8b"
RERANK_ENV = "CSOULGPT_RERANK_MODEL"
# Chosen on December 9, 2026 on the dev split: within one question of the best model tried, 46 MB, and 27 MB of GPU memory
# beside lfm2.5:8b (see "Offline knowledge" in README.md).
DEFAULT_RERANK_MODEL = "all-minilm:22m"
EMBED_TIMEOUT = 20  # seconds for one batched embedding request; a cold model load took up to 7 s when measured


DEFAULT_ENDPOINT = ("http", "127.0.0.1", 11434)
HOST_NAME = re.compile(r"[A-Za-z0-9_.-]+")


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


def rerank_model(explicit=None, environ=os.environ):
    """Return the embedding model that re-ranks lookups, or None when re-ranking is off.

    An explicit name beats CSOULGPT_RERANK_MODEL (a blank variable is ignored), which beats the default.
    "off", in any case, turns re-ranking off.
    """
    name = explicit if explicit is not None else (environ.get(RERANK_ENV) or "").strip() or DEFAULT_RERANK_MODEL
    name = name.strip()
    return None if not name or name.lower() == "off" else name


def ollama_embed(model, inputs, timeout=EMBED_TIMEOUT):
    """Return one embedding vector per input text from one POST /api/embed; raise ChatError on any failure.

    `timeout` bounds the whole request, so a server that keeps sending bytes slowly cannot stall a lookup.
    """
    endpoint = ollama_endpoint()
    where = ollama_location(endpoint)
    deadline = time.monotonic() + timeout
    connection = ollama_connection(timeout, endpoint)

    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError
        if connection.sock is not None:
            connection.sock.settimeout(left)
        return left

    try:
        body = json.dumps({"model": model, "input": inputs, "truncate": True}).encode("utf-8")
        connection.request("POST", "/api/embed", body=body, headers={"Content-Type": "application/json"})
        remaining()
        with connection.getresponse() as response:
            if response.status != 200:
                raise ChatError(f"Ollama{where} returned HTTP {response.status} for embeddings.")
            chunks = []
            while remaining() and (chunk := response.read(65536)):
                chunks.append(chunk)
            embeddings = json.loads(b"".join(chunks))["embeddings"]
    except ssl.SSLCertVerificationError as error:
        raise certificate_error(error, where) from error
    except TimeoutError as error:
        raise ChatError(f"Ollama{where} took longer than {timeout} s to embed.") from error
    except (OSError, HTTPException, ValueError, TypeError, KeyError) as error:
        raise ChatError(f"Could not get embeddings from Ollama{where}.") from error
    finally:
        connection.close()
    if not isinstance(embeddings, list):
        raise ChatError("Ollama returned no embeddings list.")
    return embeddings


def rerank_setup(model):
    """Return (embed function or None, status line) for re-ranking with `model`; never raises."""
    if model is None:
        return None, "Re-ranking: off."
    try:
        endpoint = ollama_endpoint()
        connection = ollama_connection(4, endpoint)
        try:
            connection.request("GET", "/api/tags")
            with connection.getresponse() as response:
                if response.status != 200:
                    raise ChatError(f"HTTP {response.status}")
                names = {entry["name"] for entry in json.load(response)["models"]}
        finally:
            connection.close()
    except Exception:  # ChatError, OSError, HTTPException, bad JSON: all mean Ollama cannot be asked
        return None, "Re-ranking: off (Ollama is not reachable)."
    requested_name = model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"
    if model not in names and requested_name not in names:
        return None, f"Re-ranking: off. Run 'ollama pull {model}' to turn it on."
    embed = functools.partial(ollama_embed, model)
    embed.model = model  # names the text formats rerank_search uses
    return embed, f"Re-ranking: on ({model})."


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
