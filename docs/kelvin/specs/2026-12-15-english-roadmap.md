# English-only CsoulGPT · approval and handoff

Status: Draft · December 15, 2026 · planning only. Local base `main` at `21c05022a7b5d43a56bb6d8a370a3054562bdbc4`. The numbers below identify phases, independent of GitHub PR numbers.

## For Kelvin's approval

Kelvin confirmed English-only conversation with every language feature removed, translation included (a translation request gets an English reply), memory confined to the current chat, and preservation of existing saved conversations. The [decision record](../decisions.md) governs every phase. Approve a scope and each phase's choices before starting that phase. Each merge needs its own command.

| Order and approval page | Observable outcome | Why here | Estimated effort |
|---|---|---|---|
| [1 · English](2026-12-15-english-1-policy.md) **Approved, minimal** | Every reply in English; all language features removed | Remove competing instructions before tuning conversational behavior | ½ day + ~1 GPU hour |
| [2 · Conversation](2026-12-15-english-2-conversation.md) | Recognize a casual introduction, answer about the right person and follow corrections | Fix short exchanges before testing long memory | 1–2 days |
| [3 · Browser history](2026-12-15-english-3-history.md) | Reopen and continue the right saved thread after restart | Prove identity and concurrency before using disk as context | 1–2 days |
| [4 · Recall](2026-12-15-english-4-recall.md) | Recover relevant original messages from that chat | Use validated history for both exact retrieval and the large-chat fix | 2–3 days |
| [5 · Lookup](2026-12-15-english-5-lookup.md) **Not doing, label only** | Improve factual answers and say when evidence runs out | Measure external evidence against a stable chat and memory path | 2–3 days |

**Recommended scope** is balanced, 7–12 working days, plus Kelvin's review waits. Phase GPU estimates cover targeted evaluations. Allow additional time for shared checks and paired long-chat runs. The historical cold medians alone suggest about 3.4 GPU hours per paired 50-seed compaction evaluation at both depths. Reforecast from a five-seed pilot before each full run. Use the installed `/harness` roster for each PR, one logic pass, one UI/docs pass and an independent audit, with corrections as needed. Reuse local Ollama, Python standard library, vanilla browser code and the existing pack.

| Choice | Coverage and tradeoff | Estimate |
|---|---|---|
| Minimal | Same five outcomes and locked gates, smaller translation and adversarial samples, manual browser checks. Weaker estimates of rare failures. | 5–8 days |
| **Balanced** | Five linked drafts, repeatable fixtures, paired measurements, browser races, independent grading and rollback checks | 7–12 days |
| Hardened | Add broader target-language coverage, large-library performance, extended fault testing and a newly authored blind factual set. More data and maintenance. | 13–19 days |

These drafts describe balanced. Choosing another size requires revised acceptance criteria first. Proposed defaults are open for approval. The highest-impact choice is how to answer a lookup with weak evidence in phase 5. A stricter answer can increase abstentions.

## What the December 15 test caught

Reviewed the Obsidian note `000 Index/problems i ran on while testing CsoulGPT.md` and its five screenshots. Keep private screenshots, real chats and raw logs outside Git. Reproduce with synthetic transcripts.

| Evidence | Interpretation and regression owner |
|---|---|
| 00:51 · `im kelvin` in one selected thread, `whats my name?` in a different thread | The first response misses the introduction. The second should say the user's name is unknown there. Answering about the assistant is a separate error. Test both threads plus a same-thread question in 2, reopen in 3 and long delays in 4. |
| 00:54 · 1,000-word essay → Spanish translation → `rate the translation of the english to spanish` | The reply starts another Spanish essay. Phase 1 removes translation routing, so the reply is English. Phase 2 requires a specific critique. |
| 01:02 · empty sidebar on launch | The server already exposes list and detail. The page starts with `chats = []` and fetches knowledge status only at startup. Check the launcher's actual store before diagnosing missing files. Phase 3 restores access. |
| 01:59 · mugs essay → selector change → `in this language` | The response acknowledged a switch. Phase 1 removes the selector and language switching; replies stay English. |

## Baseline ledger

**Measured locally on the base above**, December 15, Python 3.13.7 and Node 22.19.0. Model-free observations only.

| Check | Observed |
|---|---|
| `python -B -m unittest discover -q` | Exit 0, 873 run in 66.874 s, 871 passed, 2 skipped |
| `node --test web/markdown.test.js` | Exit 0, 40 passed, 0 skipped |
| `csoulgpt.language.user_name` and `chat_messages` after greeting | Bare `im kelvin` → `None`, missing name note. `hi im kelvin` → `Kelvin`, note present. |
| `translation_task([], 'rate the translation of the english to spanish')` | Incorrectly selects `es`, also reproduced after a Spanish answer. `translate it to Spanish` selects `es` as intended. |
| `python -B evaluate_knowledge.py --pack E:\Chatbot\packs\simplewiki-20261201.sqlite --split dev --retrieval-only --rerank-model off` | Exit 0. Keyword expected article in top three 46/72 (Wilson 95% 52.4–74.0%), answer hit 62/72 (76.3–92.3%). Median query 389.7 ms. Reranked and generated answers require separate runs. |

**Historical anchors** from [measurements](../../measurements.md). December 14 compact evaluation, automated early facts at 24K 30/40 on vs 22/40 off (blind 29 vs 22), 48K 34/40 vs 0/40. Recent control 7/10 on at both depths. Median cold waits 30.6/91.6 s. Short evaluation 18/18 checks and zero failures. Battery 41/46 vs 44/46, including multilingual cases. `build_cases()` currently returns 46 despite README saying 45. December 13 comparison, name after essay and translation 44/50, lookup test 140/154 and fresh 98/104. The November 30 human rubric was 68/72. Each belongs to its original protocol. A fresh paired parent run determines regressions.

## Common acceptance contract for all five specs

1. Before product edits, freeze the parent SHA, case IDs, scripted inputs, grading examples, denominators and thresholds. Capture new baseline cases with the same driver against parent and candidate. Use isolated temporary chat directories per run, synthetic v1 files and unique output paths outside Git. Keep real chat folders private. Record model tag/digest, Ollama version, pack hash, settings, hardware, date, commit and case manifest. A missing baseline blocks the affected claim and release.
2. Run the same inputs back to back, alternating arm order with matched seeds where supported. Grade masked replies for correctness, speaker, language, task and support as applicable. Count empty, unclassifiable after review, failed and contradictory responses as misses. Include retries, latency to first visible text, total time and exact counts. Give Wilson 95% intervals for independent proportions and paired 95% bootstrap differences by independent conversation/seed or question, keeping repeats together. Report uncertainty even on a passing sample. Require an interval excluding zero to claim a statistically demonstrated gain. Freeze changes before holdout scoring. Report failed runs and reapproval needs rather than tuning on held-out answers.
3. Every PR runs `python -B -m unittest discover -v` and `node --test web/markdown.test.js` locally and in existing Windows/Ubuntu CI (Python 3.12, Node 22). Include new browser tests in CI. Explain any skips or retired checks. Browser changes require a rendered browser run on a disposable store. Test terminal and browser where behavior is shared. A mocked stream proves request construction, live runs prove reply quality.
4. Every PR runs `python -B evaluate_chat.py` paired at temperature 0. Require 24 cases, 33 visible replies, 18/18 existing checks, zero generation failures and a blind [rubric](../../evaluation.md) total at least the parent /72. Review every newly lost criterion before release. Run `python -B input_battery.py` on the common English cases and the replacement cases, report both denominators. For a new failure, repeat both arms 10 times on that case and require candidate passes ≥ parent. Preserve prior approved phase gates on affected paths, rerun the original named evaluations when their inputs or outputs can change. Re-run the locked compaction evaluation on prompt, budget or memory changes. Share one Ollama queue. Record failures even when the process exits 0.
5. Keep the 32,768 context, 2,048 default, 7,168 ceiling, reserve and shared single reply retry. Protect Stop during loading, reasoning and summarizing, Continue, Retry, exact repeat, Unicode letter counts, paste, Markdown safety, lookup controls and credit, missing-pack behavior, CLI replay/reset and save opt-outs. Exercise hostile or malformed input, oversized requests, and cross-chat sentinels. Any evidence of private context crossing chats, data loss, reasoning exposure or an unsafe write blocks release.

## Delivery, ownership and recovery

This section is part of each approval. A owns named Python files and tests, B owns named browser files, browser tests and documentation. Lead owns this roadmap, each spec checklist, `docs/kelvin/decisions.md`, measurements sign-off, rollout and post-merge checks. Resolve extra file ownership before edits. Record scope decisions and locks only as confirmed. These drafts start as local files. After approval use a clean checkout for the build, preserving local work. Include the complete linked planning set as a separate documentation commit in PR 1, labeling later phases Draft. Each subsequent PR owns its phase's checklist and decision updates. Keep unrelated files outside the phase diff.

- B updates `README.md`, `docs/usage.md`, `docs/evaluation.md`, `docs/measurements.md` and `docs/How CsoulGPT Was Built.docx` as affected in each PR. Keep dated results and label obsolete modes historically. Back up the guide outside Git, render and check the contents, page layout, diagrams and links. Review `docs/index.html`, `docs/rag-pipeline.html` and recorded examples when claims change. Keep historical recordings dated. Document commands and actual results alongside limitations.
- Lead resumes first `todo` on a branch from current clean `main`, checks the base against earlier approvals, records passing slice commits and independently reruns checks. Attach commands, actual output, exit codes, tested SHA, CI and a read-only audit per PR. Use a different vendor for audit per roster. Resolve findings and repeat verification on changed heads. Stop on a blocked check. Obtain Kelvin's explicit merge instruction for the reviewed head and guard the merge with that SHA. After sync delete only the phase branch created by the lead.
- After each merge, confirm remote merge SHA, fast-forward clean local main and inspect `E:\Chatbot` for local changes. Back up affected files before copying only reviewed app, tests and docs. Account for retired files individually. Preserve each store, packs, overrides, backups, local work and private paper. Compare file hashes with documented checkout newline handling. Repeat suites and `python -B main.py chat --check` in the runnable copy, smoke its launcher and affected flows with a temporary `CSOULGPT_CHATS`. Confirm actual paths and port before testing.
- Update affected sections of the private research paper in `E:\Chatbot\docs` with dated results and limitations, verify rendered pages, refresh Obsidian progress, follow-ups and Codex continuity, check links and report any pending sync. Verify which vault copies are maintained before overwriting older snapshots. Gate the next phase on reconciliation. Roll back through a reviewed code revert and resync affected files. Preserve every chat created since release. Restore user data only on separate authorization.

## Standards applied

Vault `005 Standards` · Software testing (Beck, Fowler, Myers), Evaluation statistics (Brown et al., Miller), Git and code review (GitHub merge API and `/harness`), Local chat data integrity (saved-chat spec and OWASP LLM01), LLM conversation memory (Maynez et al., Nan et al., Liu et al.). Apply the additional sources on each approval page.

## Handoff to `/harness`

Each command below is for a separately approved phase. Confirm the selected spec and this common contract are approved, read current decisions and the predecessor's merge and sync report, then take only that phase. A draft calls for review and a stop before build. Return material revisions to Kelvin. Keep the next phase pending.

```text
/harness docs/kelvin/specs/2026-12-15-english-1-policy.md
/harness docs/kelvin/specs/2026-12-15-english-2-conversation.md
/harness docs/kelvin/specs/2026-12-15-english-3-history.md
/harness docs/kelvin/specs/2026-12-15-english-4-recall.md
/harness docs/kelvin/specs/2026-12-15-english-5-lookup.md
```
