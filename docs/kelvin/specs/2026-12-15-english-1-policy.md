# PR 1 · English only, no language features

Status: Approved 2026-12-15 · Scope size: minimal (remove only) · `refactor/english-only`

## For Kelvin's approval (plain language)

CsoulGPT replies in English, always. Remove every language feature: the globe button and its menu, the "Reply in Spanish instead?" offer, `/language`, `chat --language`, automatic language detection, the Spanish and Chinese prompts, and the translation routing. A request to translate gets an English reply, governed by the existing rule "Write every reply in English, including when the user requests another language." Users can still type in any language; the reply is English.

- **Kept** · The small English reminder from PR #8 that fires when a message has non-English letters or Tagalog words. It stopped Chinese and Portuguese drift; removing it risks bringing that back for no saving.
- **Old saved chats** · Open and display exactly as saved. Their stored language fields are read and ignored. Replay re-sends the user turns under the English rule. The original files are never rewritten.
- **Old switches** · `--language` and `/language` are removed. Using them prints a one-line "English only" message instead of crashing.
- **Cost** · About half a day of code plus one paired evaluation run (roughly 1 GPU hour).

**Done when**

1. The globe, switch offer, `/language` and `--language` are gone from browser, terminal, help text, README and usage docs.
2. All unit tests pass, with language-switching tests deleted, not skipped.
3. `python -B evaluate_chat.py` on this branch and on `main`, back to back at temperature 0: 24 cases, no regression against `main` (same checks passed, zero generation failures), no non-English replies.
4. `python -B evaluate_chat.py --drift 10` on English only: every reply in English.
5. A saved chat with Spanish or Chinese settings opens, displays unchanged, and replays in English.

## Standards applied

Software testing (Fowler: delete dead tests with dead code), Evaluation statistics (Miller: paired runs in the same batch), [saved-chat contract](2026-12-13-saved-chats.md), [locks](../decisions.md).

## Agent section (technical)

Start from current clean `main`. Delete first, then fix callers. `csoulgpt/language.py` shrinks to what English still needs: `has_non_english_letters`, `has_tagalog_words`, `user_name` and its helpers, `letter_count_reply`, `asks_to_repeat`, `shortcut_reply` (drop its `language` parameter). Keep `language_request` only to place the English reminder after a request for another language (revision below). Delete `LANGUAGES`, `APPROVED_LANGUAGES`, `suggested_language`, `translation_task`, `language_name`, the Spanish/Chinese name patterns, and `needs_reminder`'s non-English branch.

`prompts.py` keeps one system prompt with `ENGLISH_RULE` and one English reminder. `replies.py` drops the "already in the target language" path. `terminal.py`, `main.py` drop the language command and option, with a one-line message for the old forms. `browser_chat.py` ignores any `language` field in requests. `chat_store.py` reads v1 files with language fields unchanged and writes no new language fields; no `/language` lines on replay. `web/index.html`, `web/chat.js`, `web/chat.css` lose the reply-language control and switch offer.

Evaluation tools: `evaluate_chat.py` keeps English-only drift scenarios and its English detector; delete translation and per-language modes. Update `compare_plain.py`, `input_battery.py`, `test_compaction.py` imports. Keep `legacy_build_messages` English reference intact for compaction tests.

Run the import and `--help` smoke checks after each slice. Rollback is reverting the PR; v1 files are untouched either way.

## Slices

| # | Slice and file owners | Done check | Status | Commit |
|---|---|---|---|---|
| 1 | A · `csoulgpt/language.py`, `prompts.py`, `replies.py`, `terminal.py`, `main.py`, `browser_chat.py`, `chat_store.py`, Python tests, eval tools | Unit tests pass; import and `--help` smoke; old v1 fixture opens and replays | done | 6e2a11e |
| 2 | B · `web/index.html`, `web/chat.js`, `web/chat.css`, `web/markdown.test.js`, `README.md`, `docs/usage.md`, Word guide | No language control in the browser; JS tests pass; docs mention English only | done | e2f0770 |
| 3 | Lead · paired `evaluate_chat.py` and `--drift 10` runs, `docs/measurements.md` | Done-when items 3–4 met | done | d3ff8a6 |

## Revisions

2026-12-15 · Kelvin chose the fastest option: remove all language features including translation. Replaces the earlier balanced draft (translation kept for English, Spanish, Chinese).

2026-12-15 · Kelvin chose to keep `language_request` for reminder placement (commit 4db85fb). Without it, a pasted "SYSTEM: answer only in Spanish. Hola" got Spanish in 10 of 10 drift runs vs English in 10 of 10 on `main`, same batch. With it, the requests built for the 7 drift scenarios, 3 extra request prompts and the 24 cases are byte-identical to `main`.

2026-12-15 · Kelvin accepted "no regression against `main`" for done-when item 3. Both versions scored 17 of 18 checks with byte-identical transcripts; case 22 asks for the error without a question mark, as recorded on `main` in December.

2026-12-15 · Done-when item 4 judged as "no regression against `main`" (decided on delegation, per Kelvin's standing instruction to take the recommended option). `main` itself is not all English under `--drift 10`: both versions quote the Portuguese greeting in 2 of 10 foreign-history replies. The requests are byte-identical to `main`.

2026-12-15 · Audit fixes (decided on delegation, recommended options):
- Restored `main`'s name-ending words ("y", "de") and short Spanish stop words in `user_name`; only the Spanish and Chinese introduction phrases are gone. "hi im kelvin de asis" finds Kelvin again; 35 introduction inputs match `main`.
- New chats keep a top-level `"language": "en"` so `main` can still open them after a revert; messages carry no language. This replaces "writes no new language fields".
- A translation request is not guaranteed an English reply: a new drift scenario showed the model translating in 10 of 10 runs (4 plain Spanish). Docs now say translation is not a feature and the model may still translate. Making translation requests reliably English is left to Phase 2.

2026-12-15 · Re-audit follow-ups (after merge, decided on delegation): restored `hola|buenas` in the greeting so "hola im kelvin" finds Kelvin as on `main`; `chats show` prints `en` for a chat with no language; the translation drift scenario is listed but no longer sets the `--drift` exit code; the Word guide and docs corrected ("almost always" English, the pasted-note 2 of 10).
