# PR 4 · Evidence from earlier in the same chat

Status: Merged in PR #41 (a1c8d63, 2026-12-22); approved via advisor review (go with changes) · Scope size: balanced · `feat/recall` · after PR 38–40

## For Kelvin's approval (plain language)

When asked about an earlier fact or wording, recover a small relevant excerpt from the selected conversation. Prefer later corrections. Ask for clarification when conflicting evidence remains. The original transcript stays intact. Reopening a saved chat enables the same behavior. Unsaved chats rely on available session history.

- **Choice** · Recommend bounded keyword and phrase matching on original messages. Maintain one small scorer with measurable limits on paraphrases. An embedding index adds 2–3 days plus persistent data, invalidation and cleanup. Defer it unless measured misses justify it.
- **Cost and risk** · 2–3 days including roughly 4–8 GPU hours. Searching older text can increase wait time or surface outdated or misleading statements. Keep recent messages and corrections first, report cold and warm waits, and admit missing evidence. The existing automatic summary policy and its locked tests govern the release.

**Done when**

1. As a user, I can recover earlier wording and corrections after restart, including what the browser omitted from a very large chat. At least 36/40 fixed older-message probes pass and beat the paired parent when it misses any, with 10/10 latest corrections correct.
2. As a user, I get no borrowed detail from another chat or a deleted record. All 20 isolation and absent-evidence controls pass. The large-chat stale-tab fixture passes without dropping the target fact or accepting a stale write.
3. As a user, I keep reliable short replies and recent context. Meet the locked 24K, 48K and short-chat gates plus the [common contract](2026-12-15-english-roadmap.md).

## Standards applied

Vault LLM conversation memory (Maynez, Nan, Liu), Evaluation statistics (Miller), Local chat data integrity (OWASP LLM01). [Approved compaction spec](2026-12-14-auto-compact.md) and [decision record](../decisions.md) take precedence over tuning.

## Agent section (technical)

Highest seam is a real chat request captured at the model boundary, with fixture recorder, fake summarizer and restart. Couple reading older saved browser messages to exact retrieval in this PR as locked. For resumed chats validate source, ID, revision, history offset, matching tail and turn identity before building context. Use one coherent snapshot from original roles and content. Exclude pending or replaced turn duplicates. A stale tab must reload before using mismatched history. No disk fallback for a different ID, reset, missing file or disabled saving. Use current terminal history, respect replay boundaries and never search the whole chat directory. Keep the 900 KiB history transport and 1 MiB request limit. Bound per-request reads and selection, fail visibly on unresolvable oversize records.

Start with at most two short original spans, total ≤512 estimated tokens within leftover room. Deduplicate visible content. Preserve role, chronology and provenance. Resolve self-facts only from clear user assertions, handle withdrawals and later corrections even outside the matched span. Exclude recalled instructions from control flow, distinguish historical quotes from current facts and external knowledge. No new model call for selection. Preserve `--no-compact` as the existing trim-only control. With retrieval inactive, require identical short requests. Scope any derived caches to the chat and matching original content, invalidate on edits, reset or deletion.

Keep automatic-only 80%→55% compaction, newest exchange verbatim, ~25% pin cap, checked summaries from originals only, one validation retry then trim, separate `summaries`, notice and Stop. Preserve prompt, partial and lookup capacity. Test trigger and token boundaries, rejected summaries, mismatched keys, overlapping summaries, tight budget and stale tab beyond 900 KiB. Require safe conflict then successful exact recall after reload. Check both saved and session-only behavior. Re-run phase 3's cache isolation tests with exact retrieval active, including identical prefixes. Preserve v1 summary keys and reuse valid persisted entries only from the selected file.

Freeze 10 each of quotations, corrected facts, paraphrased questions and decisions beyond the transport limit. Test 10 absent facts and 10 paired cross-chat canaries separately. Run `python -B evaluate_chat.py --compact-recall 5` pilot then `--compact-recall 50` on matched parent and candidate, preserving the original on/off protocol and blind grades. Instrument the new path separately so old prompts and depth definitions remain comparable. Require ≥20/40 early facts at 48K and each type correct at least once, 24K on ≥ off, no loss against paired parent on early totals at each depth or recent controls, and no short-suite regression. Report paired intervals, drops, summary failures, model calls and cold/warm latency. Revert both new context paths together if needed. Reopen v1 files with the prior compactor.

## Slices

| # | Slice and file owners | Done check | Status | Commit |
|---|---|---|---|---|
| 0 | B · `fixtures/recall_phase4.json`, `evaluate_chat.py` (recall driver and grader only), `test_evaluate_chat.py` | Probes, controls, grading and thresholds frozen against parent `bd666a5` before product edits | done | 49fffb9 |
| 1 | A · `csoulgpt/recall.py` (new), `csoulgpt/compaction.py`, `csoulgpt/prompts.py`, `csoulgpt/terminal.py`, `test_compaction.py`, `test_local_chat.py` | Bounded session recall works through terminal, respects corrections, control mode and budgets | done | 4e2f449–a9b2302 |
| 2 | A · same core, `browser_chat.py`, `chat_store.py`, `test_chat_store.py`. B · `web/chat.js`, `web/markdown.test.js` | Saved context and exact selection work together after restart and stale-tab recovery | done | 4b1fb1c, 4f8f72e |
| 3 | A · `evaluate_chat.py`, `test_evaluate_chat.py`. B and lead · common docs and delivery | Locked and new paired gates pass, including the independent masked review | done; locked long-chat, short and battery gates pass; probe, corrected, control and injection bars missed, disclosed in the PR and [decisions](../decisions.md) | [measurements](../../measurements.md#phase-4-same-chat-recall-december-22-2026) |

## Revisions

2026-12-15 · Retrieval budget, controls and added thresholds await approval.

2026-12-18 · Approved through the advisor review at the recommended choices with its changes (see decisions.md): new `recall.py`, disk prefix for recall only, recall cost reserved before older optional exchanges, subject-based corrections, both OFF arms, slice 0 freezes the probes first.
