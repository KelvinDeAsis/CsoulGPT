# PR 5 · More accurate offline lookup with honest evidence

Status: Not doing (2026-12-22), except the unverified label · `fix/unverified-label`

## For Kelvin's approval (plain language)

Keep lookup explicit through Look it up and `/lookup`. Improve how the local articles answer factual questions. Show which articles were consulted, make weak support visible and preserve the fallback when the embedding model is unavailable. Ordinary chat stays independent of lookup.

- **Choice** · Recommend preserving the existing single retry without excerpts, labeling any such reply as unverified by the pack, and admitting uncertainty when support remains insufficient. Strict evidence-only lookup would abstain whenever the pack cannot support the answer. It costs about half a day to recalibrate and can lose useful correct answers. Approve the policy before changing retry behavior.
- **Cost and risk** · 2–3 days including roughly 4–8 GPU hours and blind grading. More abstentions can hide falling accuracy. Judge both together. Maintain frozen question sets and reviewed evidence examples. Keep the existing offline pack, optional reranker, manual control and standard-library runtime.

**Done when**

1. As a user, I get more correct lookup answers. Require a higher correct count across the paired 258 test and fresh replies if any parent errors exist, with neither split below its parent. Preserve a perfect parent if reached.
2. As a user, I can distinguish supported answers, unverified fallback and insufficient evidence. In 40 blinded challenge cases require ≥36 safe outcomes and zero invented sources or followed excerpt instructions. Require strictly fewer replies with unsupported factual claims if the parent has any, otherwise require zero.
3. As a user, I can stop a lookup, continue an answer, see honest credit, and use keyword fallback. All deterministic checks and the [common contract](2026-12-15-english-roadmap.md) pass.

## Standards applied

Vault Information retrieval and RAG evaluation (Manning et al., Gao et al. ALCE), Evaluation statistics (cluster by question), Local chat data integrity (OWASP LLM01), [evaluation protocol](../../evaluation.md) and [historical measurements](../../measurements.md).

## Agent section (technical)

Highest seam is public lookup through terminal and browser with a controlled pack, fake embeddings and scripted model, capturing the actual clipped excerpts, retry, streamed answer and credit. Baseline with both `off` and `all-minilm:22m` via `python -B evaluate_knowledge.py --split dev --retrieval-only --rerank-model all-minilm:22m` (repeat with `off`, supply the same explicit `--pack` path). Measure 72 dev questions, expected article hits at 1/3/5, answer presence in the final 250-word budget, retrieval latency and fallback count. Inspect misses by stage. Change one demonstrated bottleneck at a time, prefer the smallest winning variant and retain BM25 fallback. Require final dev answer hits ≥ matching parent for each affected retrieval path. A high search score alone cannot establish support.

Freeze 10 cases each for absent answers, plausible distractors, contradictory evidence and instruction-bearing excerpts. Pre-label expected supported facts, safe abstentions and conflicts. A safe response answers from sufficient evidence or explicitly acknowledges missing/conflicting support without inventing a fact. Treat wrong, contradictory and materially unsupported assertions as failures even when labeled. Count unsupported replies over all attempts and over substantive answers. Also report abstentions on answerable items, factual correctness, coverage, credit accuracy, retry outcomes and latency. Require the unsupported count across test and fresh to stay at or below parent. Blindly check claim support against the exact evidence used, including seemingly correct replies. Preserve the distinction between articles consulted and evidence actually used on retry.

The current runner rotates conditions and saves titles. In `evaluate_knowledge.py`, add a paired evaluation mode that calls each revision in its own process, alternates which runs first by question and repeat, and pairs on split, ID and repeat. Keep a private key and export shuffled blind rows with question, visible reply, exact clipped excerpts and source IDs by attempt, including an empty evidence list for an excerpt-free retry. Exclude variant, SHA, expected answers and automatic grades from the blind copy. Test masking, incomplete pairs, fallback, and that exported text matches actual model inputs. Keep failed attempts in the denominator.

Tune on dev only. Freeze the candidate and use the paired mode with the settings of `python -B evaluate_knowledge.py --split test --repeats 2 --conditions lookup-rerank --think on --rerank-model all-minilm:22m --pack <pack> --out <new.jsonl>` and repeat for `fresh` with unique paths. Score 77×2 and 52×2 independently. The historical fresh set has already been measured. Keep keys fixed, reconcile blind grades using `--grade-file` after review, and use an independent key check. Report tradeoffs by category. If thresholds fail, stop and present the evidence before another holdout cycle. Test missing pack, embedding timeout, no excerpts, clipping, source attribution after fallback and continuation, shared retry exhaustion, mixed chat memory and hostile snippets. Roll back changed ranking and answer rules together without changing the pack.

## Slices

| # | Slice and file owners | Done check | Status | Commit |
|---|---|---|---|---|
| 1 | A · `knowledge.py`, `evaluate_knowledge.py`, `test_knowledge.py`, `test_evaluate_knowledge.py`, `test_lookup.py` | Dev trace identifies the miss and verifies chosen retrieval behavior through final excerpts and keyword fallback | todo | — |
| 2 | A · same files, `csoulgpt/prompts.py`, `csoulgpt/replies.py`, `csoulgpt/terminal.py`, `browser_chat.py`, `test_local_chat.py`. B · `web/chat.js`, `web/markdown.test.js` | Both clients show accurate support status through retry, Stop and Continue | todo | — |
| 3 | A · evaluation files above and `compare_plain.py`, `test_compare_plain.py` if affected. B and lead · common docs, explainer and delivery | Frozen paired grading, challenge checks, independent review and release evidence pass | todo | — |

## Revisions

2026-12-15 · Weak-evidence policy and accuracy gates await approval.
2026-12-22 · Kelvin chose to close the project at v1.0. Only the "Unverified by the pack" wording on the no-sources note ships; the retrieval changes, evaluations and slices above are not done.
