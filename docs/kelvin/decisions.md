# Decisions

Labels: **Locked by Kelvin** (do not change; argue and wait) · **Decided on delegation** (working answer; propose changes with a reason) · **Open** (options with costs and a recommendation; never invent an answer).

| Date | Decision | Label | Why | Revisit if |
|---|---|---|---|---|
| 2026-12-13 | Saved chats are one JSON file per chat (standard library only). | Decided on delegation | Readable, portable to phones, easy to replay and to diff when reproducing a bug; no schema migrations. | Chat counts reach the thousands or the UI needs full-text search; then SQLite. |
| 2026-12-13 | Chats live in a `chats` folder next to the app (git-ignored); `CSOULGPT_CHATS` or `--chats` overrides. | Decided on delegation | Same pattern as `packs`; the copy in `E:\Chatbot` keeps its own chats; nothing leaves the computer. | The desktop app installs into a read-only folder; then the user's app-data folder. |
| 2026-12-13 | Saving is on by default for terminal and browser chats; `--no-save` turns it off; one-shot `--prompt`/`--stdin` never saves. | Decided on delegation | The coming UI needs a history, and a bug can only be replayed if the chat was saved. Scripts and evals stay file-free. | Kelvin prefers opt-in for privacy. |
