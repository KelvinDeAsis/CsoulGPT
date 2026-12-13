# Decisions

Labels: **Locked by Kelvin** (do not change; argue and wait) · **Decided on delegation** (working answer; propose changes with a reason) · **Open** (options with costs and a recommendation; never invent an answer).

| Date | Decision | Label | Why | Revisit if |
|---|---|---|---|---|
| 2026-12-13 | Saved chats are one JSON file per chat (standard library only). | Decided on delegation | Readable, portable to phones, easy to replay and to diff when reproducing a bug; no schema migrations. | Chat counts reach the thousands or the UI needs full-text search; then SQLite. |
| 2026-12-13 | Chats live in a `chats` folder next to the app (git-ignored); `CSOULGPT_CHATS` or `--chats` overrides. | Decided on delegation | Same pattern as `packs`; the copy in `E:\Chatbot` keeps its own chats; nothing leaves the computer. | The desktop app installs into a read-only folder; then the user's app-data folder. |
| 2026-12-13 | Saving is on by default for terminal and browser chats; `--no-save` turns it off; one-shot `--prompt`/`--stdin` never saves. | Decided on delegation | The coming UI needs a history, and a bug can only be replayed if the chat was saved. Scripts and evals stay file-free. | Kelvin prefers opt-in for privacy. |
| 2026-12-14 | Context window is 32,768 tokens (`CONTEXT_LENGTH`), up from 8,192. | Locked by Kelvin | Longer chat memory in one conversation; 32K stays fully on the 8 GB GPU (5.6 GB), 64K is slower to prefill and 128K spills to CPU. | Hardware changes, or auto-compaction makes a smaller window enough. |
| 2026-12-14 | The reply ceiling `MAX_REPLY_TOKENS` stays 7,168 and no longer follows the context size. | Locked by Kelvin | Longer memory without letting a runaway reply run for minutes. | A real need for replies above 7,168 tokens. |
| 2026-12-14 | Auto-compact only, no `/compact` command; trigger ~80% of history room, compact to ~55%; newest exchange never compacted. | Locked by Kelvin | Keeps long chats from forgetting their start without user effort. | Evidence shows a different trigger works better. |
| 2026-12-14 | Guards: pinned facts verbatim (rule-based, ~25% cap) → every summary verified (numbers/names in source; retry once, then trim) → never summarize summaries. Exact-message retrieval later. | Locked by Kelvin | The 8B summarizer can lose or distort details. | — |
| 2026-12-14 | Summaries kept in memory and in a separate `summaries` field of the saved chat; saved messages never changed. Short "Summarizing earlier messages…" notice. | Locked by Kelvin | No re-summarizing after a restart; original stays intact. | — |
| 2026-12-14 | Pass mark: at ~48K tokens ≥ 50% early-fact recall with compaction; at ~24K not worse than off; no regression in the 24-case eval. | Locked by Kelvin | Set before measuring. | — |
