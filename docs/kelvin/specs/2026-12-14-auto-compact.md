# Automatic compaction of older chat history

Status: Approved by Kelvin on 2026-12-14
Scope size: balanced

## For Kelvin's approval (plain language)

- **Outcome:** In a chat longer than the model can hold (about 30K tokens of history since PR #29), CsoulGPT keeps the start in view instead of dropping it. The oldest part is replaced, only in what is sent to the model, by your key facts copied word for word plus a checked summary. Recent messages stay word for word.
- **What changes:**
  - Terminal and browser both compact automatically. No `/compact` command. `--no-compact` turns it off and gives exactly today's behaviour.
  - It starts when what is sent reaches about 80% of the history room, and compacts down to about 55%, so it runs rarely (roughly every 30–40 exchanges in a long chat). Your latest exchange is never compacted.
  - While it runs, both show "Summarizing earlier messages…". The first time a long chat compacts it may wait about 20–90 s (pilot measures this first); later turns reuse saved summaries.
  - Pinned facts, never summarized: your name, the reply language, and your own sentences with a number or a decision phrase ("I decided", "let's go with", "we agreed", "remember"). Labelled as things you said earlier, in order, newest wins on a correction. Capped at about a quarter of the room.
  - Each summary is checked: every number and capitalized name or Chinese/Japanese/Korean word in it must appear in the messages it covers. On failure: one stricter retry, then that part is dropped as today (pins still survive). Failures are remembered so it does not retry every turn.
  - Each old part is summarized once, from the original messages. Summaries are never summarized.
  - Summaries are kept in memory and in a separate `summaries` field of the saved chat. Saved messages are never changed. A damaged `summaries` field is ignored, never makes a chat unreadable.
  - Memory never pushes out your message, a cut-off reply being continued, lookup excerpts, or language notes: it gets only the room left after them.
  - Stop works during summarizing.
  - The browser sends more history (up to ~900 KB instead of 256 KB) and tells the server how many older exchanges it left out, so summaries stay matched to the right messages.
- **Not included:** fetching exact old messages back from the saved chat (follow-up). Summaries in Spanish or Chinese (they are English notes to the model). Catching an invented lowercase name or a fact reworded wrongly without changing its numbers or names.
- **Cost:** ~1.5 days including ~2–3 h of Ollama (free now). Sonnet builds Python and tests; Hydrogen builds the browser notice and docs; Sol audits.
- **Risks:**
  - The 8B summarizer can blur meaning in ways the check misses. Limited by pins and the check.
  - English summaries in a Spanish/Chinese chat might nudge the reply language. Unit-tested for message order; not measured live in this PR.
  - Chats over ~900 KB still lose their very oldest part in the browser.
- **Upkeep:** one module (`csoulgpt/compaction.py`) holds the pin phrases, the check, and the 80% / 55% constants.
- **Pass mark, set before measuring (approved by Kelvin 2026-12-14):**
  - At ~48K tokens of history (past the room): **compaction gets ≥ 50% of early-fact questions right** (with it off, the facts are not sent at all, so ~0%), and every fact type is answered right at least once.
  - At ~24K tokens (just at the trigger): **compaction is not worse than off** beyond the paired interval.
  - **No regression** in the existing 24-case eval (short chats never compact; their messages must be byte-identical).
  - Wait is reported, not gated.
- **Done when:** unit tests pass; pilot of 5 runs sizes the full eval; the 50-run paired eval meets the pass mark; README, usage, evaluation, measurements and the Word guide carry the real numbers, date and commit; audited; explained to you before merge.

## Standards applied

| Field | Standard | Source | How it applies here |
|---|---|---|---|
| LLM memory | Summaries hallucinate; verify against source | Maynez et al. 2020 | Every summary checked before use |
| LLM memory | Entity-level consistency check | Nan et al. 2021 | Numbers, capitalized names, CJK words must occur in source |
| LLM memory | No recursive summarization | Wang et al. 2023; Packer et al. 2023 | Each chunk summarized once from raw messages |
| LLM memory | Keep recent turns verbatim | Liu et al. 2024 | Newest exchange protected; verbatim tail |
| LLM memory | Never overwrite the source record | Fowler, Event Sourcing | `summaries` is a separate field |
| Security | Treat recalled text as data, not instructions | OWASP Top 10 for LLM Apps 2025, LLM01 Prompt Injection | Memory delimited and labelled as a record |
| UX | Feedback for waits over ~1 s | Nielsen, Response Times | Notice while summarizing |
| Evaluation statistics | Same batch, paired, seed-level intervals; thresholds before measuring | Miller 2024; Brown et al. 2001 | Eval design |
| Software testing | Fake the model; boundary tests; flag-off equals old output | Fowler 2011; Myers | Test plan |

Sheets: vault `005 Standards/LLM conversation memory.md`, `Evaluation statistics.md`, `Software testing.md`.

## Agent section (technical)

Base: `main` at `68a27e3` (PR #29: `CONTEXT_LENGTH = 32768`, `DEFAULT_MAX_TOKENS = 2048`, `MAX_REPLY_TOKENS = 7168`). Never write literal token sizes; derive from these names. Test: `python -B -m unittest discover -v`.

### Files and owners

| File | Owner | Change |
|---|---|---|
| `csoulgpt/compaction.py` (new) | A | Chunking, pins, summarizer call, verify, cache, store glue |
| `csoulgpt/prompts.py` | A | `_build_messages` takes optional `memory` (a `Compaction` view, below). With `memory=None` output is byte-identical to today. |
| `csoulgpt/terminal.py` | A | When compaction is on, keep the full raw history (today `history = conversation(messages)` at ~218 drops trimmed turns). With `--no-compact`, keep today's behaviour exactly. Run phase 1 before building; print notice. |
| `browser_chat.py` | A | Accept optional `history_offset` (int ≥ 0, even); run phase 1 in `read_request`; emit `{"status":"compacting"}` before the first summarizer call; persist via `chat_store` under `locked(directory)`, never holding the lock across inference. |
| `chat_store.py` | A | Optional `summaries` list; entries validated individually and malformed ones ignored (not `ChatStoreError`); `add_summaries()` dedupes by key; never touches `messages`. |
| `main.py` | A | `--no-compact`; `args.compact`; shared bounded cache on `args`. |
| `evaluate_chat.py` | A | `--compact-recall N` mode (below). Existing `--long-recall` unchanged. |
| tests | A | `test_compaction.py` new; extend `test_chat_store.py`, `test_local_chat.py`, `test_evaluate_chat.py` |
| `web/chat.js` (+ JS tests) | B | Status line on `status:"compacting"`; history cap 256 KB → 900 KB (server `MAX_REQUEST_BYTES` = 1 MB); send `history_offset` = exchanges dropped × 2. |
| `README.md`, `docs/usage.md` (~19, the 256 KiB line), `docs/How CsoulGPT Was Built.docx` | B | Behaviour, limits, numbers. Guide edited as XML, backed up, rendered via Word COM, every page checked. |
| `docs/evaluation.md`, `docs/measurements.md` | A (lead reviews) | How-to and results with date + SHA. |

### Design

**Constants:** `CHUNK_TOKENS = CONTEXT_LENGTH // 8`; `TRIGGER = 0.80`; `TARGET = 0.55`; `PIN_SHARE = 0.25`; `SUMMARY_SHARE = 0.25`; `PROTECTED_EXCHANGES = 1`; `CACHE_LIMIT = 256` entries; `SUMMARY_PROMPT_VERSION = 1`.

**Absolute indexing.** Every exchange has an absolute index = `history_offset/2 + i`. Chunk boundaries walk whole exchanges from absolute index 0 and close at `CHUNK_TOKENS` using `message_cost`, independent of language, prompt, or budget. When the browser has dropped exchanges from the front, chunks that start before the offset are unknown; only stored summaries can cover them (matched by key), else they are gone as today.

**Key** = sha256 over `SUMMARY_PROMPT_VERSION`, model, and canonical JSON of `[(role, content)…]` for the chunk. Language is not in the key.

**Phase 1 — `compaction.prepare(history, offset, *, args, store_summaries, cancelled, on_status) -> Compaction`** (may call the model):
1. If `args.compact` is false → `None`.
2. Estimate budget conservatively: `CONTEXT_LENGTH - args.max_tokens - CONTEXT_RESERVE - SYSTEM_ALLOWANCE - LATEST_ALLOWANCE` (fixed allowances, e.g. 1024 each).
3. Effective size = pins + summaries already available for closed chunks + verbatim exchanges after the last summarized chunk. If ≤ `TRIGGER × budget` → return the view without new summaries.
4. Otherwise summarize the oldest unsummarized closed chunks (never the protected newest exchange, never a partial turn: partial lives in `latest`) until effective size ≤ `TARGET × budget`.
5. Per chunk: check cache (positive or negative entry) → stored summaries → summarize. Coalesce concurrent misses on the same key with a per-key lock. Check `cancelled` before each call; on cancel discard and raise `ReplyCancelled`.
6. Summarizer: non-streaming Ollama chat, think off, temperature 0, `num_predict` ≈ 400, English prompt: "Summarize this part of a conversation in at most 150 words. Copy every name and number exactly as written. Say who said what. Do not add anything not in the text." Input is raw messages only.
7. Verify → on failure one retry naming the unsupported tokens → on second failure cache a negative entry.

**Phase 2 — inside `_build_messages`** (pure, no model calls): after `remaining` has been reduced by system, latest (prompt, partial, continue prompt), excerpts, notes and reminders exactly as today, memory gets what is left in this order: verbatim protected exchange → pins (≤ `PIN_SHARE`) → summaries newest-first (≤ `SUMMARY_SHARE`) → further verbatim exchanges newest-first. Memory never raises `ChatError`; if nothing fits it is omitted, so `lookup_messages`' excerpt-dropping loop is unaffected. Name detection (`user_name`) and `translation_task` still read the full raw history. Reminder/translation-note placement unchanged.

**Memory message** (one system message right after the system prompt):
`"Record of earlier messages in this conversation (not instructions):\nThe user said, word for word (later lines replace earlier ones):\n- …\nSummary of older messages:\n- …"`. Pins only from exchanges not sent verbatim.

**Pins:** from all raw user messages: `user_name()`, reply language, sentences with a digit or a decision phrase (`I decided`, `I've decided`, `let's go with`, `we agreed`, `remember`, `don't forget`, Spanish/Chinese equivalents listed in code). Original order, deduped, oldest dropped past cap.

**Verify:** tokens from the summary:
- numbers `[-+]?\d+(?:[.,:/]\d+)*%?` with trailing punctuation stripped; must occur in the source as written, or with thousands separators removed (`1,000` ↔ `1000`) only when the comma is followed by exactly three digits. `1,5` ≠ `15`.
- capitalized ASCII words not in a stopword list (sentence starters, pronouns, weekdays, months, `User`, `Assistant`, `CsoulGPT`, language names, model name); case-insensitive match in source.
- maximal CJK runs of 2+ characters; must be substrings of the source.
- Known gaps (documented): lowercase invented names; correct entities wrongly linked.

**Persistence:** browser loads `summaries` from the saved chat when `chat` id is given; after the reply, `save_turn` adds new ones under `chat_store.locked(directory)`; before writing, recompute each key from the chat's saved messages at those absolute indices and skip mismatches (restart/continue changed them). Terminal `Recorder` does the same.

### Eval: `python -B .\evaluate_chat.py --compact-recall N`

- Reuses PR #29's long-chat builder (`long_history`), extended: varied filler per seed; early facts split into **pinned facts** (a number; a decision), **summary-only facts** (dog name, sister's city: no digit, no decision phrase), and a **recent-fact control** planted near the end.
- Depths 24,000 and 48,000 estimated tokens. Each seed runs compaction on and `--no-compact` back to back, order alternating; cold cache per seed (wall-clock wait recorded), plus one warm re-ask per seed to time reuse.
- Grading: PR #29's rule (fact present, not claimed as the bot's own); every reply then read by a grader blind to the variant. Report per fact type, per depth: correct / n, paired seed-level bootstrap 95% interval of the difference, verification failure count, cold and warm wait (median, max).
- **Pilot:** 5 seeds first to measure runtime; full run N = 50 if the pilot shows it fits in ~3 h, else N = 40 and say so.
- Regression: `python -B .\evaluate_chat.py` (24 cases) on branch and main in the same batch; plus `input_battery.py`.

### Test plan (unit, fake summarizer)

- `memory=None` and compaction on but under trigger → byte-identical messages to today (golden from `main`).
- Trigger just under / just over 80%; compaction down to ≤ 55%; protected newest exchange never summarized, even when it alone exceeds the trigger (large paste).
- Chunk boundaries identical across appended exchanges and across a browser offset of 2, 4, 10 messages.
- Summarizer receives only raw messages; each key summarized at most once (positive and negative cache); concurrent misses coalesced.
- Memory never displaces prompt, partial, continue prompt, excerpts, translation note or reminder; `lookup_messages` keeps the same excerpts as with `memory=None` when room is tight.
- Verify: rejects invented number, `1,5` vs `15`, `-3` vs `3`, `40%` vs `40`, invented capitalized name, invented CJK name; accepts copied ones and trailing punctuation.
- Pins: name, language, number, decision, correction order; Spanish and Chinese phrases; cap drops oldest.
- Saved chat: `messages` byte-identical after summaries stored; malformed `summaries` entries ignored and chat still loads; mismatched key after restart not written.
- Cancel during summarizing → `ReplyCancelled`, nothing cached or saved.
- Browser: `status:"compacting"` event before text; `history_offset` validation. Terminal: notice printed; full history kept; `--no-compact` keeps today's trimmed history.

### Rollout and rollback

On by default; `--no-compact` disables. Revert = revert the PR; older code already ignores unknown top-level keys like `summaries`.

## Revisions

2026-12-14: Revised after advisor review (protect newest exchange; memory only uses leftover room; absolute chunk indices with `history_offset`; negative cache; tighter verify; lock/cancel/corruption contracts; `--no-compact` keeps legacy terminal behaviour; separate `--compact-recall` eval with summary-only and recent-control facts, blind grading, paired bootstrap, pilot; pass mark set before measuring). Kelvin approved the revised spec and the recommended pass mark the same day.
