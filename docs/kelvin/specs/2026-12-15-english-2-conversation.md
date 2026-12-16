# PR 2 · Recognize the speaker and follow the current request

Status: Approved with revisions (Kelvin's go, December 15) · Scope size: balanced · `fix/conversation-follow-through` · after PR 1 sync

## For Kelvin's approval (plain language)

Recognize a short self-introduction such as `im kelvin`, acknowledge it naturally and use the latest correction. Answer about the person who asked. When the user asks to rate a translation, discuss the translation and explain the assessment. Honor current length and format requests, carry active constraints across follow-ups and drop superseded ones.

- **Choice** · Recommend a narrow, predictable answer for direct name-only questions with clear evidence or an unknown name. Keep compound requests conversational. Prompt-only tuning saves about half a day but leaves simple answers subject to model variation.
- **Cost and risk** · 1–2 days, roughly 2–4 GPU hours. A broad `I am` rule can turn moods, jobs and quoted names into identities. Prefer uncertainty over guessing. Maintain a small set of positive and negative examples. Scope is the conversation available to the current turn. Older omitted messages belong to phase 4.

**Done when**

1. As a user, I can introduce myself casually, correct my name and ask again. Every direct-name fixture passes, including unknown and assistant-identity cases. At least 47/50 delayed questions identify the user correctly and match or beat the paired parent count.
2. As a user, I can open a different chat and get an honest unknown-name answer there. Zero borrowed names in 20 paired chat switches and resets.
3. As a user, I can ask for a rating, a correction or a particular format and get that task completed. Require at least 18/20 per group and at least the parent's count per group. Apply the [common acceptance and delivery contract](2026-12-15-english-roadmap.md).

## Standards applied

Vault LLM conversation memory (source fidelity), Software testing (Beck, behavior first), Evaluation statistics (Miller, paired grading). Use the project's [24-case rubric](../../evaluation.md) to protect natural conversation.

## Agent section (technical)

Test both interactive paths with scripted streams, observing the final visible reply, saved turn and the actual next model request. Reproduce bare `im` vs `hi im` before editing `user_name`. Reuse the existing extractor, name note and shortcut path. Respect latest unambiguous user correction, ambiguity, withdrawal and Unicode spelling. Ignore assistant, third-party, negative, hypothetical, role-labelled, quoted, pasted translation and code examples. Include `im tired`, `I am a student`, `I’m Ana`, `call me Jo`, `my name isn't Jo`, `my friend is Kai`, `whats my name?`, `what's your name?`, and `my name and how many cats?`. Keep normal reasoning for compound requests. Unknown means the user hasn't supplied a clear name here. Record shortcuts exactly once. Clear derived state on `/reset` or New chat.

The existing `--name-recall` runner streams straight from the model and grades Riley. For the 47/50 release gate, freeze 50 distinct conversations varying names, spelling, corrections, intervening topics and delays. Include English essay → explicit Spanish translation → delayed question. Exercise all 50 through both `/api/chat` and interactive terminal dispatch on each revision. Require 47/50 per client and no drop against its parent. Grade the final visible answer against each case's latest user name, rejecting contradictory identity. Record shortcut and generated counts separately. Retain `python -B evaluate_chat.py --name-recall 50 --name-gap` as a separate model-only diagnostic with its original scenario and historical grading.

In the three 20-case groups freeze distinct examples before tuning. A rating requires an assessment with a defensible detail from the pair, a correction must use the latest value and respect remaining constraints, format must satisfy exact item counts or explicit word tolerances. Include greeting → introduction, brief vent without advice, mugs essay, pronouns, task switch, exact repeat, letter count, Markdown and story failures. Re-run `python -B evaluate_chat.py --repeats 10` and require no increase in repeated follow-ups. Roll back the conversational changes independently of PR 1.

## Slices

| # | Slice and file owners | Done check | Status | Commit |
|---|---|---|---|---|
| 0 | A · `fixtures/conversation_phase2.json`, `evaluate_chat.py`, `test_evaluate_chat.py` (no product edits) | Frozen name, switch and four 20-case groups with tuning/holdout split; runner drives both clients; parent measured | done | `6f4b944`, graders `76882e3` |
| 1 | A · `csoulgpt/language.py`, `csoulgpt/prompts.py`, `csoulgpt/terminal.py`, `browser_chat.py`, `test_local_chat.py`, `test_csoulgpt.py`, `test_chat_store.py`, `test_compaction.py` | Direct, ambiguous, compound, corrected, withdrawn and isolated name cases pass in both clients; current identity outranks pinned memory | done | `564db36`, `af6bae9` |
| 2 | A · same prompt files, `input_battery.py`, `test_input_battery.py`. B · `README.md`, `docs/usage.md`, `docs/evaluation.md`, `docs/measurements.md`, Word guide. Lead · spec, decisions, sign-off | Rating, correction, format and translation groups, name gate, switches, repeats, drift, battery, 24-case and compaction gates pass against the parent | done; rating 12/20 and translation 16/20 below bar (open) | `dec064b`, audit fixes `f7e9ccd`–`34924dc` |

## Revisions

2026-12-15 · Narrow direct answers and quality thresholds await approval.
2026-12-15 · Kelvin said go. Narrow direct answers and the thresholds above approved. Advisor (Astra) changes taken: withdrawals and hypotheticals, pasted text, NFC names, order-aware parsing, only whole-message `what's my name` / `do you remember my name` / `what's your name` shortcuts (`who am I` / `who are you` stay with the model), current identity outranks compaction pins. Scope revision: a fourth 20-case group makes translation requests get an English reply (locked policy deferred from Phase 1). Cases frozen before product edits with a tuning/holdout split. Compaction gate re-runs (pilot of five seeds first). GPU estimate 6–8 hours.
2026-12-16 · Built and measured. Three Sol audit rounds and fixes; final paired batch (parent `0d8648e` = `main` product, candidate `1168a11`). Names 49/50 per client, correction 18/20, format 20/20 pass; rating 12/20 (`main` 2/20) and translation 16/20 (`main` 10/20) are significant gains below the 18/20 bar; switches 17/20 on both with 0 borrowed. Full compaction re-run skipped (500 requests byte-identical). Results: [measurements](../../measurements.md#conversation-follow-through-december-16-2026).

2026-12-17 · Hardened the browser save protocol and Phase 2 evidence checks. Switches now require both saved conversations to match the script. Recollect to apply the updated evidence requirements. The dated measurements above retain their original protocol. [Evaluation workflow](../../evaluation.md#evaluate-phase-2-conversation-cases)
