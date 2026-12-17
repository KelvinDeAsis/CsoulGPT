# PR 3 · Reopen saved browser conversations

Status: Built (PR 36, awaiting merge) · Scope size: balanced proposal · `feat/browser-history` · after PR 2 sync

## For Kelvin's approval (plain language)

Start with a blank composer and a newest-first list of saved browser chats from this app's configured folder. Select a title to read and continue that chat. New chat starts clean. History survives refresh, a different launcher port and restart. Completed saves are recoverable. Drafts and interrupted streams stay in the current tab. A save or load failure gives a visible recovery action.

- **Choice** · Recommend browser chats only, with terminal chats still available through the CLI. Showing terminal transcripts read-only adds about half a day. Each installation has its own folder. Combining folders, search, rename and new delete controls are outside this phase.
- **Choice** · Recommend rejecting a stale save and offering reload with a copyable draft. Automatic branching adds about a day and more files. A previously saved cut-off answer stays visible. To protect that original, offer a new follow-up turn to finish it when reopened. Live Continue and Retry keep their existing behavior.
- **Cost and risk** · 1–2 days plus a short local smoke. Titles become visible on launch. A plain sidebar and lazy loading limit clutter. Old files may lack source labels or turn IDs. Show only recorded details. Maintain v1 compatibility and race tests.

**Done when**

1. As a returning user, I can open, switch and continue two chats with identical titles. Across 10 refresh and 10 full restart cycles, every saved message appears in order once and the next reply goes to the right file.
2. As a user, I can open an older Spanish or Chinese chat, read the original wording and continue in English. Opening preserves bytes. An append preserves every old message and its metadata.
3. As a user, I see when saving is off, a file is unavailable or another tab has changed the chat. Zero silent overwrites, resurrections or cross-chat disclosures in the race suite. Apply the [common contract](2026-12-15-english-roadmap.md).

## Standards applied

Vault Web accessibility (WCAG 2.2 2.1.1, 2.4.3, 2.4.7, 4.1.2–3), UX writing and microcopy (GOV.UK error messages), Local chat data integrity, [v1 store](2026-12-13-saved-chats.md) and [PR 30 lock](../decisions.md). Keyboard selection, status announcements and conservative writes are release checks.

## Agent section (technical)

Highest seam is the rendered page against the loopback server with fake Ollama and temporary `--chats` folders. Baseline a seeded restart with list/detail available and sidebar empty. Inspect configured paths without printing personal content. Use `GET /api/chats` (`saving`, `chats`, `source`, `id`, `updated`) then `GET /api/chats/<id>` on selection. Keep the existing API for other clients. Merge late list loads by ID with live rows. Guard detail responses against stale selection. Render titles as text and historical answers via the existing safe Markdown path. Isolate drafts, controllers, partials and busy state per ID. Reconstruct pairs with role/content, stored turn IDs, lookup and truncated flags. Treat missing optional metadata conservatively. Never refetch a historical lookup just to display it.

Use an opaque revision of the exact saved state on detail and successful save, plus an explicit new-chat precondition. Validate source, chat ID, revision, offset, turn identity and matching history before shortcuts, saved summary reuse or inference. Check the revision again under the existing cross-process lock at save. Reject mismatches before returning private context. Old tabs without a provable revision must reload before resuming. Preserve recoverable drafts. Keep the bounded page-supplied history for inference. Phase 4 owns reading additional original messages into the model context.

Scope the shared cache in `main.py` and the default cache in `csoulgpt/compaction.py` to each chat or unsaved session, including terminal reset and replay. Keep cache size bounded and preserve the v1 summary keys. Test identical chunks with distinct synthetic summary markers in two simultaneous chats, after reset and with saving off. Inspect model inputs and resulting files for contamination.

Require a fresh turn ID on append. Permit replacing a saved reply only for explicit live continuation of the matching latest truncated turn, with matching prompt, partial prefix and revision. An interrupted unsaved turn can complete once. Reconcile lost completion events by reloading the persisted turn before retrying. Test duplicate submissions, historical IDs, changed prompts and a lost acknowledgment. Require zero duplicates and byte-equivalent historical content. Never hold the lock during generation. Surface save failure even after text streamed. On conflict preserve the unsaved text locally, require explicit reload before further writes and never silently rebase or recreate a missing file. Preserve atomic replace, tombstones, Host and Origin checks, ID validation, `--no-save`, CLI and separate directory overrides.

Test corrupted siblings, invalid summaries, missing storage, unreadable folder versus empty, revoked/deleted IDs, failed writes, identical titles, old missing turn IDs, hostile markup, keyboard focus, switch during stream, delayed startup/detail, double send and competing tabs. Compare file bytes before and after reads, then compare original message prefix after append. No real chat writes. Rollback restores the prior sidebar/server over readable v1 files.

## Slices

| # | Slice and file owners | Done check | Status | Commit |
|---|---|---|---|---|
| 1 | A · `browser_chat.py`, `chat_store.py`, `main.py`, `csoulgpt/terminal.py`, `csoulgpt/compaction.py`, `test_compaction.py`, `test_chat_store.py`, `test_local_chat.py`. B · `web/chat.js`, `web/index.html`, `web/chat.css`, `web/markdown.test.js` | Seeded read-only sidebar and detail survive restart, opt-out, failed reads and rapid switching. Cache isolation passes before enabling resume | done | 52c33cd, a1eb454 |
| 2 | A and B · same respective files. B and lead · common docs and delivery | Safe resume, truncation, conflict recovery and stored-prefix assertions pass in both installations' isolated launch tests | done | 21cf954 |

## Revisions

2026-12-15 · Visibility, restored partials and conflict behavior await approval.

2026-12-17 · Built at the recommended choices with the advisor's changes (see decisions.md). Audit round 1 and 2 findings fixed; the saved-reply language label is omitted rather than guessed.
