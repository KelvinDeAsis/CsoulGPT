# Saved chats (Task B, 2026-12-13)

## For Kelvin (plain language)

- **What it does:** every terminal or browser conversation is saved as one small JSON file. You can list, open, delete and replay saved chats. The coming UI gets a chat history from this.
- **Where:** a `chats` folder next to the app, the same way `packs` holds knowledge packs. It is git-ignored, so chats never reach GitHub. `CSOULGPT_CHATS` or `--chats PATH` picks another folder.
- **On by default** for the terminal chat and the browser, because the UI needs a history. `--no-save` turns it off for a session. One-shot `--prompt` / `--stdin` never saves, so scripts and evals leave no files.
- **Privacy:** files stay on this computer. Nothing is sent anywhere. On Linux/macOS the folder is private to your user account; on Windows, current Python versions limit a new folder to your account plus SYSTEM and administrators (checked with Python 3.13.7).
- **Replay:** `python main.py chat --replay <id>` sends a saved chat's messages again, in order, with its saved model and language, to reproduce a bug. The replay saves as a new chat that points back to the original.
- **Not included:** search inside chats, renaming, export, encryption, a history panel in the browser (that is UI work).
- **Cost:** no new dependencies. No change to prompts or replies, so no eval re-run is needed.

## Agent section

### Module `chat_store.py` (new; standard library only)

File per chat: `<dir>/<id>.json`, UTF-8, `ensure_ascii=False`, indent 1. Id: `YYYYMMDD-HHMMSS-xxxxxx` (UTC time, 6 random hex), validated by regex `^\d{8}-\d{6}-[0-9a-f]{6}$` before any path is built (no traversal).

```json
{
 "format": "csoulgpt-chat", "version": 1,
 "id": "...", "title": "first user message, first line, max 60 chars",
 "created": "2026-12-13T10:00:00Z", "updated": "...",
 "source": "terminal" | "browser",
 "model": "lfm2.5:8b", "language": "en",
 "settings": {"temperature": 0.7, "max_tokens": 2048, "think": true},
 "replay_of": null,
 "messages": [
  {"role": "user", "content": "...", "time": "...", "language": "en", "lookup": false},
  {"role": "assistant", "content": "...", "time": "...", "truncated": false}
 ]
}
```

- `chats_dir(explicit=None, environ=os.environ)`: explicit path, else `CSOULGPT_CHATS`, else `<app>/chats`.
- Writes are atomic: temp file in the same folder, then `os.replace`. Every save and delete holds a cross-process lock on `chats/.lock` (`msvcrt.locking` on Windows, `fcntl.flock` elsewhere), because the terminal, the browser server and the `chats` command can run at once. A delete atomically replaces `<id>.json` with a tombstone (`{"format", "version", "id", "deleted": true}`, no chat text); a tombstoned id is never written again. The browser holds the lock from load to save. Folder created on first save with mode `0o700`. A module lock serialises writes (browser server is threaded).
- `new_chat(...)`, `add_turn(chat, prompt, reply, *, language, lookup, truncated)`, `save_chat(directory, chat)`, `load_chat(directory, chat_id)`, `list_chats(directory)` (newest `updated` first; summaries without messages; unreadable files skipped), `delete_chat(directory, chat_id)`.
- Browser turns carry a `turn` id (from `web/chat.js`); a continued or restarted turn replaces the saved reply with that id. The terminal records finished turns directly (`Recorder.record`), and `/reset` calls `Recorder.start_over()`; it never infers turns from the trimmed model history.
- `replay_inputs(chat)`: terminal lines that reproduce the user turns: `/language xx` when the language changes, `/lookup <text>` for lookups, `/paste` blocks for multi-line prompts.
- `ChatStoreError` for bad ids, missing files, wrong format/version. Save failures never break a chat: the caller warns once and carries on.

### Hooks (kept minimal; placed per thread A's split layout)

- Terminal `chat()`: recorder created from `args` (`getattr(args, "chats", None)`; None = off, so existing tests and one-shot runs do not save); record after each completed reply and after a shortcut reply; `/reset` starts a new chat; replay lines read before `input()`.
- `browser_chat.py`: optional `chat` id in the request; after `done`, save the turn and send `chat: <id>` in the done event. `GET /api/chats`, `GET /api/chats/<id>`, `DELETE /api/chats/<id>` (same Host/Origin checks as today).
- `main.py`: `--chats PATH`, `--no-save`, `chat --replay ID`, `chats list|show|delete` (no Ollama check).
- `web/chat.js`: makes the chat id when a chat starts (same format as the server's) and a turn id per message, sends both with every request, and adopts a different id if `done` names one.
- `.gitignore`: `chats/`.

### Measurements

None needed: prompts, `stream_reply`, and replies are unchanged. One short live smoke (replay a 2-turn chat), only with thread C's OK.

### Standards applied

- Atomic file replace for crash safety (POSIX `rename`/Windows `MoveFileEx` semantics of `os.replace`, Python docs).
- Path-traversal defence by allow-list id regex (OWASP Path Traversal).
- Data minimisation and local-only storage (GDPR Art. 5(1)(c) principle, applied informally: store only what replay and history need).
- Browser endpoints keep the existing Host/Origin checks (DNS-rebinding and CSRF defence already in `browser_chat.py`).

### Done when

- `python -B -m unittest discover -v` passes, including new `test_chat_store.py` and hook tests.
- A terminal chat and a browser chat each produce a file; `chats list/show/delete` work; `--replay` re-sends the user turns.
- Docs: new "Saved chats" sections in README, `docs/usage.md`, Word guide.
- Audited by the cross-vendor auditor.

2026-12-15 · Superseded in part by [English only](2026-12-15-english-1-policy.md): new chats write `"language": "en"` at the top level only, messages carry no language, and replay emits no `/language` lines. Older files are read unchanged.
