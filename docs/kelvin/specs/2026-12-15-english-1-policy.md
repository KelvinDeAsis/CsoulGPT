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
3. `python -B evaluate_chat.py` on this branch and on `main`, back to back at temperature 0: 24 cases, 18/18 checks, zero generation failures, no non-English replies.
4. `python -B evaluate_chat.py --drift 10` on English only: every reply in English.
5. A saved chat with Spanish or Chinese settings opens, displays unchanged, and replays in English.

## Standards applied

Software testing (Fowler: delete dead tests with dead code), Evaluation statistics (Miller: paired runs in the same batch), [saved-chat contract](2026-12-13-saved-chats.md), [locks](../decisions.md).

## Agent section (technical)

Start from current clean `main`. Delete first, then fix callers. `csoulgpt/language.py` shrinks to what English still needs: `has_non_english_letters`, `has_tagalog_words`, `user_name` and its helpers, `letter_count_reply`, `asks_to_repeat`, `shortcut_reply` (drop its `language` parameter). Delete `LANGUAGES`, `APPROVED_LANGUAGES`, `suggested_language`, `language_request`, `translation_task`, `language_name`, the Spanish/Chinese name patterns, and `needs_reminder`'s non-English branch.

`prompts.py` keeps one system prompt with `ENGLISH_RULE` and one English reminder. `replies.py` drops the "already in the target language" path. `terminal.py`, `main.py` drop the language command and option, with a one-line message for the old forms. `browser_chat.py` ignores any `language` field in requests. `chat_store.py` reads v1 files with language fields unchanged and writes no new language fields; no `/language` lines on replay. `web/index.html`, `web/chat.js`, `web/chat.css` lose the reply-language control and switch offer.

Evaluation tools: `evaluate_chat.py` keeps English-only drift scenarios and its English detector; delete translation and per-language modes. Update `compare_plain.py`, `input_battery.py`, `test_compaction.py` imports. Keep `legacy_build_messages` English reference intact for compaction tests.

Run the import and `--help` smoke checks after each slice. Rollback is reverting the PR; v1 files are untouched either way.

## Slices

| # | Slice and file owners | Done check | Status | Commit |
|---|---|---|---|---|
| 1 | A · `csoulgpt/language.py`, `prompts.py`, `replies.py`, `terminal.py`, `main.py`, `browser_chat.py`, `chat_store.py`, Python tests, eval tools | Unit tests pass; import and `--help` smoke; old v1 fixture opens and replays | todo | — |
| 2 | B · `web/index.html`, `web/chat.js`, `web/chat.css`, `web/markdown.test.js`, `README.md`, `docs/usage.md`, Word guide | No language control in the browser; JS tests pass; docs mention English only | todo | — |
| 3 | Lead · paired `evaluate_chat.py` and `--drift 10` runs, `docs/measurements.md` | Done-when items 3–4 met | todo | — |

## Revisions

2026-12-15 · Kelvin chose the fastest option: remove all language features including translation. Replaces the earlier balanced draft (translation kept for English, Spanish, Chinese).
