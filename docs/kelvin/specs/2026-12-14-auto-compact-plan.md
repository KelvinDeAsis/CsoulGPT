# Plan: automatic compaction

Spec: `2026-12-14-auto-compact.md` (approved 2026-12-14). Branch `feat/auto-compact` from `main` `68a27e3`.

1. Implementation A (Python + tests), per the spec's file table: compaction.py → prompts.py phase 2 → chat_store.py summaries → main.py flag → terminal.py → browser_chat.py (status event, history_offset, persistence) → evaluate_chat.py `--compact-recall` → tests. Golden test: `memory=None` output equals main.
2. Lead reviews the diff, re-runs `python -B -m unittest discover -v`.
3. Implementation B: web/chat.js (status line, 900 KB cap, history_offset) + JS tests.
4. Lead: pilot `--compact-recall 5`, then full paired run (N=50, or 40 if the pilot says it will not fit ~3 h); `evaluate_chat.py` 24 cases branch vs main same batch; `input_battery.py` both. Blind grading of replies by a separate agent.
5. Implementation B: README, docs/usage.md, Word guide (XML, backup, Word COM render, page check). A/lead: docs/evaluation.md, docs/measurements.md with real numbers, date, SHA.
6. Audit (Sol), fix, PR, explain to Kelvin, merge on his word, post-merge steps.

Measurements re-run: compact-recall (new), 24-case eval, input battery. Not benchmark.py (no speed setting changes).
