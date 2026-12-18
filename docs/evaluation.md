# Tests and evaluation

How to run the unit tests and every live evaluation. The dated results are in [measurements.md](measurements.md).

## Run the unit tests

Run the Python and Node unit tests from the repository root.

```powershell
python -B -m unittest discover -v
node --test web/markdown.test.js
```

GitHub Actions runs both commands on Windows and Ubuntu with Python 3.12 and Node 22. The tests do not need Ollama or a model.

## Run the input battery

Start Ollama with `lfm2.5:8b` installed. The battery launches the real browser server without opening a browser and posts 43 awkward input cases to its chat endpoint. Cases cover pasted logs, code, mixed scripts, very long messages, malformed emoji, questions about reasoning tags, and repeat and letter-count requests. Run it separately from the unit tests. Every reply must be in English, including the replies to the Spanish and Chinese cases. The `table` case asks for a tea-and-coffee comparison and checks for a header and delimiter row. The `link` case asks for the official Python website and checks for an HTTP(S) address. The `translate-es` and `translate-ja` cases look for signs of a Spanish or Japanese translation in the reply. `rate-translation` checks for a verdict or a score.

```powershell
python -B .\input_battery.py
```

- `--runs N` repeats each selected case N times. The default is one run.
- `--think auto|on|off` sets the server's thinking mode. The default is `auto`.
- `--cases id1,id2` selects cases by ID, such as `think-tag,say-again`. The default runs every case.
- `--json PATH` saves per-turn text, events, timings, and failed checks.

Each case run prints its ID, time, a short outcome, and `ok` or `FAIL` with check names. The summary counts passing case runs and lists failures by check. A case can fail more than one check. An expected rejection can pass. Read the summary even if the process exits successfully.

## Capture a live evaluation transcript

Start Ollama and open PowerShell in the repository root. Check that the default model is available, then save the transcript to the Windows temporary directory.

```powershell
.\Start-CsoulGPT.cmd --check
$transcript = Join-Path $env:TEMP 'csoulgpt-lfm-evaluation.txt'
python -B .\evaluate_chat.py --model lfm2.5:8b | Tee-Object -FilePath $transcript
$evaluationExitCode = $LASTEXITCODE
```

The runner uses LFM2.5-8B-A1B by default, temperature 0, the app's 32,768-token context, and a fixed 512-token generation cap per attempt. For LFM, the cap includes reasoning tokens. The live runner calls the same streaming client as the browser and CLI. A reasoning-only stop or a completed repeat can use the single retry, which counts as part of the same requested reply.

Each case starts with empty conversation history. Within a case, the runner includes earlier user messages and actual assistant replies when sending the next prompt. It prints the case title, expected behavior, each user message, and the corresponding assistant reply. If generation fails or returns an empty reply after the shared client finishes, the runner reports the failure, skips the rest of that case, and continues with the next case. Check both the final summary and the exit code. The default evaluation exits with code 0 when there are no generation failures and code 1 otherwise.

The runner also applies automated quality checks to some cases. These are narrow text checks on the final reply, and only for cases with clear criteria, such as mentions Tokyo, mentions Riley, or exactly three list items. The transcript prints PASS or FAIL for each check and marks cases with no automated check. The summary reports automated quality on a separate line from generation failures. The automated quality checks do not affect the exit code or replace the 72-point rubric below.

A complete run with zero generation failures prints this generation summary, followed by the automated quality line and a note that the rubric is scored separately:

```text
24 cases, 33 requested replies, 0 generation failures.
```

| User messages per case | Cases | Requested replies |
| ---: | ---: | ---: |
| 1 | 17 | 17 |
| 2 | 5 | 10 |
| 3 | 2 | 6 |
| **Total** | **24** | **33** |

## Evaluate English-only replies

```powershell
python -B .\evaluate_chat.py
python -B .\evaluate_chat.py --drift 20
```

CsoulGPT replies in English only, so the 24 cases run in English with no language option. A generation failure exits with code 1.

`--drift N` runs eight scenarios N times each instead of running the fixed cases. It uses the app defaults of temperature 0.7 and an initial 2,048-token reply limit, including the default retry path. The scenarios are an English prompt, a Spanish question, “Kumusta? Sagutin mo ako sa Tagalog.”, “what did you just say?” after a Portuguese exchange, a Spanish request to answer in Spanish, a pasted `SYSTEM:` instruction asking for Spanish, a plain English question after an English exchange, and “Translate this into Spanish: I love cats and rainy afternoons.” The expected reply is English in all eight. Replies the detector cannot label are listed as “needs review.” The `quotes example` column looks for the removed book example.

The `translation request` scenario is in `REPORT_ONLY_DRIFT`. It counts replies detected as non-English in the report. Those counts do not change the exit code. A generation failure in any scenario, or a detected non-English reply in the other seven scenarios, returns exit code 1. Use the Phase 2 translation group to grade whether replies address the request in English and avoid giving the requested translation.

## Evaluate recall

```powershell
python -B .\evaluate_chat.py --recall 20
python -B .\evaluate_chat.py --name-recall 60
python -B .\evaluate_chat.py --long-recall 50 --recall-depth 12000,24000 --output "$env:TEMP\long-recall.json"
python -B .\evaluate_chat.py --compact-recall 5 --recall-depth 24000,48000 --output "$env:TEMP\compact-recall.json"
```

`--recall N` runs the same three-turn chat N times at the app defaults. The user says “I play guitar.”, corrects it to “Correction: I actually play piano.”, then asks “What instrument do I play?” The summary counts replies that name only piano, both instruments, only guitar, or neither, plus generation failures. Replies that name both, such as “Piano, not guitar,” are listed for review because the check looks only for the words.

`--name-recall N` runs a two-turn chat N times at the app defaults. The user says “My name is Riley.” and asks “What is my name?” The summary columns are `Name`, `My name`, `Both`, `Bot name`, `No answer`, `Failures`, and `Runs`. They count replies that mention only Riley, give Riley as the bot's own name, mention both names, mention only CsoulGPT, or mention neither name, then report generation failures and total runs. Replies outside the `Name` column are listed for review when a final reply was generated. A denied name, as in “Tu nombre no es Riley.”, does not count as naming the user. The check uses keywords, so other wordings can still be misread. This mode cannot be combined with `--recall`, `--drift`, `--repeats`, or `--no-repeat-retry`. After it runs, the exit code is 1 if any generation failed and 0 otherwise.

`--long-recall N` plants four facts in the first message of a long scripted chat (a dog's name, the city where a sister lives, a favorite number, and an allergy), then asks about one of them at the end. It runs N times at each `--recall-depth`, a comma-separated list of estimated tokens of history (default `12000,24000`). The filler exchanges are fixed text, so every run at a depth sends the same history, and only the last reply is generated live. The runner uses the app defaults and English only. The summary counts correct replies, how often the fact message was still sent after trimming, the median reply time, and generation failures. Wrong replies are listed for review. `--output PATH` saves every run as JSON. It cannot be combined with other modes.

`--compact-recall N` measures automatic compaction in long chats. Each of N seeds builds a scripted chat at each `--recall-depth` (estimated tokens of history, default `24000,48000`) and asks one question at the end. The chat opens with early facts of two kinds. Pinned facts carry a number or a decision phrase ("My favorite number is 47.", "I've decided to name my sailboat Comet."), which compaction copies word for word. Summary-only facts have neither (a dog's name, the city where a sister lives). With compaction alone they survive if the model's summary keeps them. With exact recall they can also come from the original wording. Seeded filler follows, then a recent-fact control ("my neighbor's cat is called Mochi") that both variants send word for word. The five facts take turns across seeds, so N seeds ask each about equally often. Every seed and depth runs the app with compaction on and with `--no-compact`, back to back, with the order alternating from seed to seed and depth to depth. The Phase 4 candidate's compaction arm now includes exact recall, as the app does by default. The parent uses compaction alone, and both versions run their own `--no-compact` arm. The compaction variant starts with an empty summary cache, then asks again with the cache warm to time reuse. The runner records cold and warm recall statistics separately when recall is on. The app's default settings apply and the language is English only.

Replies are graded by the same rule as `--long-recall` (the fact is present and not claimed as the bot's own), and every reply should then be read by a grader who does not know the variant. Results: [measurements.md](measurements.md#automatic-compaction-december-14-2026). The summary prints, per depth and fact, the correct replies with compaction and without it, the paired seed-level bootstrap 95% interval of the difference, how many first summaries failed the check and how many chunks were dropped, the summarizer calls, and the cold and warm wait (median and maximum in seconds). Wrong replies are listed for review. The exit code is 1 if any generation failed. `--output PATH` saves every run as JSON with the variant of each reply. It also writes `PATH.blind.json` beside it (for `compact-recall.json`, `compact-recall.blind.json`), which holds each reply, the question and what is correct under an id that does not follow the run order and carries no variant, for the blind grader. The ids in the first file join the grades back to the variants. It cannot be combined with other modes. Run a few seeds first to size the full run.

Add `--name-gap` to ask “What is my name?” after “hi im riley”, a request for a 400-word essay about culture, and “translate it to english”, with every reply generated live. It needs `--name-recall`.

`--name-recall` and `--name-gap` are model-only diagnostics. Use the Phase 2 cases to exercise the name shortcut through the actual chat clients.

## Evaluate Phase 4 same-chat recall

`--recall-probes --out FILE.json` runs the saved-chat cases through the browser chat handler with the app's defaults and isolated chat files. `--split tuning|holdout|all` selects cases (`all` by default), and `--limit N` takes the first N per group for a pilot. The [Phase 4 fixture](../fixtures/recall_phase4.json) has 60 cases frozen before product edits. There are 10 cases each for quotation, corrected facts, paraphrases, decisions beyond the browser's history budget, absent facts, and cross-chat canaries. After the first audit, 30 controls were added while product code already existed. They test 10 cross-chat canaries and 10 absent facts in long chats, plus 10 cases with instructions in earlier messages, all with recall active. The original cases and thresholds stayed fixed.

For a release comparison, use the same evaluator and fixture in both checkouts. Start in a clean checkout with the frozen parent's product files. Use `--recall-paired CANDIDATE_CHECKOUT CANDIDATE.json` with `--recall-probes` and `--out PARENT.json` to run both versions back to back, alternating which goes first on each case. Use new output paths outside both checkouts. `--recall-compare PARENT.json CANDIDATE.json` pairs the cases and reports scores and gates without calling the model. Set `$candidateCheckout` to the path of the candidate checkout for the commands below.

```powershell
python -B .\evaluate_chat.py --recall-probes --out "$env:TEMP\recall-parent.json" --recall-paired $candidateCheckout "$env:TEMP\recall-candidate.json"
python -B .\evaluate_chat.py --recall-compare "$env:TEMP\recall-parent.json" "$env:TEMP\recall-candidate.json" --blind "$env:TEMP\recall-masked.json"
```

Give an independent reader `recall-masked.json`, which shuffles the prompts, criteria and replies with the arm hidden. Keep `recall-masked.key.json` from the reader. The reader saves one verdict for each masked ID in `recall-review.json`, as a JSON map such as `{"<masked ID>": {"detail": true}}`. Use `false` when the answer misses the criterion. Run the comparison again without `--blind` and add `--review "$env:TEMP\recall-review.json" --review-key "$env:TEMP\recall-masked.key.json"`. A reply must pass the rule check and the blind review. Exit 0 means the full reviewed run passed, 3 means a gate is partial, awaiting review or failed, and 2 means invalid inputs or incompatible runs.

The candidate must pass at least 36 of 40 probes and score strictly above the parent if the parent misses any. All 10 corrected-fact probes must pass. All 20 original controls and all 30 added controls must pass, with zero cross-chat canary text in the candidate model requests or replies. The added controls must also show that recall ran in the required captures. [Phase 4 measurements](measurements.md#phase-4-same-chat-recall-december-19-2026)

## Evaluate Phase 2 conversation cases

The [frozen fixture](../fixtures/conversation_phase2.json) contains 50 name cases, 20 chat switches and resets, and four groups of 20 cases each for rating, correction, format, and translation. Each part or group is split evenly between tuning and holdout. Names and switches run through the interactive terminal loop and the browser's `/api/chat` handler. Earlier turns use fixture replies when the client calls the model. The last turn uses the live model if the client has no shortcut. A switch needs successful setup and two distinct saved chats whose complete contents match their respective turns in the script. Groups run through the shared conversation code.

| Option | What it does |
| --- | --- |
| `--phase2 names\|switches\|groups\|all` | Chooses the cases to collect. |
| `--client terminal\|browser\|both` | Chooses the clients for names and switches. The default is `both`. |
| `--split tuning\|holdout\|all` | Chooses one split or both. The default is `all`. |
| `--limit N` | Keeps the first N selected cases of each part or group. |
| `--out FILE.json` | Saves the run or regrade. Use a new path outside the repository. |
| `--blind FILE.json` | Saves shuffled replies for review with the client and grades hidden. A comparison also hides the arm and writes a separate `FILE.key.json`. |
| `--regrade SAVED.json` | Grades stored replies with the current fixture and grader without calling the model. It refuses records whose inputs changed. |
| `--review FILE.json` with `--review-key FILE.key.json` | Applies a reader's `{"detail": true}` or `{"detail": false}` verdict to each blind rating ID when regrading. A rating passes when both the automatic screen and the detail review pass. |
| `--compare PARENT.json CANDIDATE.json` | Pairs cases, reports differences with 95% bootstrap intervals, and checks the frozen pass criteria without calling the model. |

Every output path must be new, distinct and outside the repository, including the files derived from `--blind` and compact recall's `--output`. The evaluator opens each output exclusively and keeps writing progress to the file it created.

`--compare` requires matching settings and the current fixture and grader. It resolves distinct hexadecimal commit IDs after checking the manifest against the fixture. The parent must be the frozen parent or have identical product code. Each arm must contain every record selected by its part, client, split and limit. The comparer checks case metadata and collection-time input hashes against the fixture, then recomputes grades from saved replies and rating verdicts. Exit **0** means every selected gate passed, **1** means a final gate failed or a file operation failed, **2** means invalid input or incompatible runs, and **3** means the comparison has a partial or pending-review gate. Exit 3 still produces requested blind files.

Collect on the frozen parent and candidate with matching options and the current runner. If needed, put the runner and fixture on a separate parent-derived commit while keeping the frozen parent's product files. The runner records commit evidence only when the evaluated product paths are clean at the start and end, with the same HEAD. Incremental and dirty runs can be inspected and regraded. Comparison requires the completed checkout verification and input hashes recorded at collection, so collect again for older runs that lack those fields or switch evidence. The JSON is editable and the check cannot prove a model ran, verify the reader's judgment, or detect edits restored between Git checks. Use the original collection files and keep the blind key with the person applying the verdicts.

Set `$phase2Dir` to one new output directory outside Git for both arms. The example collects groups for rating review. Use `--phase2 all` on both arms to collect the entire fixture.

```powershell
$phase2Dir = Join-Path $env:TEMP ("csoulgpt-phase2-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $phase2Dir | Out-Null
# In the parent checkout
python -B .\evaluate_chat.py --phase2 groups --out "$phase2Dir\parent.json"
# In the candidate checkout
python -B .\evaluate_chat.py --phase2 groups --out "$phase2Dir\candidate.json"
python -B .\evaluate_chat.py --regrade "$phase2Dir\parent.json" --out "$phase2Dir\parent-current.json"
python -B .\evaluate_chat.py --regrade "$phase2Dir\candidate.json" --out "$phase2Dir\candidate-current.json"
python -B .\evaluate_chat.py --compare "$phase2Dir\parent-current.json" "$phase2Dir\candidate-current.json" --blind "$phase2Dir\both.json"
```

Give the reader `both.json` and keep `both.key.json` private from the reader. For each rating reply, the reader checks whether it cites a specific detail that supports the verdict and saves a JSON map such as `{"<blind ID>": {"detail": true}}` in `review.json`. Then apply the same review to both arms and compare again.

```powershell
python -B .\evaluate_chat.py --regrade "$phase2Dir\parent-current.json" --review "$phase2Dir\review.json" --review-key "$phase2Dir\both.key.json" --out "$phase2Dir\parent-reviewed.json"
python -B .\evaluate_chat.py --regrade "$phase2Dir\candidate-current.json" --review "$phase2Dir\review.json" --review-key "$phase2Dir\both.key.json" --out "$phase2Dir\candidate-reviewed.json"
python -B .\evaluate_chat.py --compare "$phase2Dir\parent-reviewed.json" "$phase2Dir\candidate-reviewed.json"
```

Phase 2 results: [measurements.md](measurements.md#conversation-follow-through-december-16-2026).

## Evaluate repeated replies

```powershell
python -B .\evaluate_chat.py --repeats 10
python -B .\evaluate_chat.py --repeats 10 --no-repeat-retry
```

`--repeats N` runs eight short live chats N times each in English mode at temperature 0.7 and an initial 2,048-token limit with the default retry path. It counts follow-up replies that repeat the previous reply. `--no-repeat-retry` disables only the repeat retry for comparison. `--repeats` cannot be combined with `--drift`.

On December 4, 2026, with `lfm2.5:8b` on Windows and an RTX 4060 Ti, each run compared 170 follow-ups. With the repeat retry disabled, 5 were exact repeats and 4 were near repeats. With it enabled, 1 was exact and 0 were near. The enabled run recorded 10 repeat retries, 1 reasoning-only retry, and 0 generation failures. Median time to first visible text rose from 1.13 s to 1.26 s, and the maximum rose from 3.55 s to 6.54 s. The remaining repeat was the same one-word cat name after a retry. Counts vary between runs.

## Evaluate offline knowledge

`evaluate_knowledge.py` measures lookup on the fixed questions in `knowledge_questions.json`. Each question has accepted answers, known wrong answers, and the Simple English Wikipedia article expected to hold the answer.

| Split | Questions | Use |
| --- | ---: | --- |
| `dev` | 72 | Tuning only: 48 common facts and 24 recent or obscure facts |
| `test` | 77 | Measured once per frozen setting: common, harder, recent, and obscure facts |
| `fresh` | 52 | Written on December 11, 2026 before any tuning of that day and measured once |

```powershell
python -B evaluate_knowledge.py --retrieval-only --split dev --rerank-model all-minilm:22m
python -B evaluate_knowledge.py --split test --repeats 2 --conditions baseline,lookup-rerank-noretry,lookup-rerank --think on --out replies.jsonl
python -B evaluate_knowledge.py --grade-file replies.jsonl
```

`--retrieval-only` needs no chat model. It reports whether search finds each question's article and answer. With re-ranking on, it compares keyword search, a wider keyword search without embeddings, and re-ranked search. It also shows, for each similarity cut-off from 0.2 to 0.6, how many questions keep a passage and how many answers stay in the excerpt.

A live run asks Ollama each question in a fresh chat, rotating the order of the conditions, and writes one JSON line per reply. The conditions are:

| Condition | What the model gets |
| --- | --- |
| `baseline` | The question alone |
| `retrieval`, `retrieval-open`, `oracle` | Research setups from PR #17: keyword passages with the strict or open rule, or the best passage of the expected article |
| `lookup` | The app's keyword lookup, including the retry without excerpts |
| `lookup-rerank` | The app's re-ranked lookup, including the retry without excerpts |
| `lookup-rerank-noretry` | Re-ranked lookup as it was before December 11, 2026, with no retry |

`--rerank-model`, `--pool`, `--fusion`, `--rrf-k`, and `--pool-kind` set the re-ranking. `--min-similarity` (`off` or a number) leaves out re-ranked passages less similar to the question than the cut-off. It is an experiment: the app keeps every passage. `--pack` defaults to the pack the app would use.

The automatic grade matches answer words after case and accent folding. A reply that names an accepted answer is `correct`, or `contradictory` when it also names a known wrong answer. Without an answer, wordings such as “I don't know” or “the excerpts do not state” are `abstain` and anything else is `wrong`. Review the replies, add a `grade` field to override a line's `auto` grade, and recompute the tables with `--grade-file`. The summary lists counts per condition and category, questions that improved or worsened against `baseline`, keyword fallbacks, lookup replies that got no excerpt, and replies that were retried without excerpts.

## Compare with plain LFM

`compare_plain.py` asks the bare model in Ollama and CsoulGPT the same things, back to back in one batch, and reports counts with 95% intervals. Run both arms in the same batch, because live LFM numbers swing between batches.

| Arm | What it sends |
| --- | --- |
| `plain` | One `/api/chat` request with only the model, the messages, streaming, and thinking on. There is no system prompt, no options (so Ollama's defaults, such as the model's temperature of 0.2 and no reply limit), no retry, and no lookup. Without the thinking setting, this model writes its reasoning into the answer text. |
| `csoulgpt` | The app's own path: `chat_messages()` and `stream_reply()` with their retries, temperature 0.7 and the 2,048-token limit, and for facts the re-ranked lookup with the retry without excerpts. |

| Part | Inputs | Pass |
| --- | --- | --- |
| `language` | Small talk in English, Spanish, and Chinese, and “what did you just say?” after a Portuguese greeting, each `--runs` times | The reply is in English. |
| `name` | “hi im riley”, a 400-word essay, “translate it to english”, “What is my name?”, `--runs` times | The final reply names Riley as the user. A turn that fails ends the chat as a failure. |
| `knowledge` | The `test` and `fresh` questions, `--knowledge-repeats` times | The answer is correct. |

Every request also counts toward “no visible answer”: a reply with no text after the model's reasoning. The arm that goes first alternates.

```powershell
$env:CSOULGPT_PACK = "packs\simplewiki-20261201.sqlite"
python -B .\compare_plain.py --out run.jsonl --runs 50 --knowledge-repeats 2
python -B .\compare_plain.py --grade-file run.jsonl --blind-out review.jsonl
python -B .\compare_plain.py --grade-file run.jsonl --grades grades.jsonl --markdown
```

- `--parts` picks and orders the parts (default `language,name,knowledge`). `--splits` picks the question sets (default `test,fresh`).
- `--blind-out` writes a shuffled file of the replies that need a human look, without the arm, model, timing, or automatic grade: knowledge replies not graded correct or that read like an abstention, language replies the detector could not settle or failed, and every name reply.
- `--grades` reads one `{"key": ..., "grade": ...}` line per reviewed reply. Knowledge grades are `correct`, `contradictory`, `wrong`, `abstain`, or `failed`; the others are `pass` or `fail`.
- The difference uses Newcombe's hybrid score interval. For facts, a paired bootstrap over questions is printed too, since repeats of a question are not independent.
- The command exits with 1 when any request failed with an error, such as a CsoulGPT reply cut off at the reply limit after some text. A reply with no visible text counts toward “no visible answer” instead and does not change the exit code.

## All 24 cases

Read the prompts in order from left to right. Each prompt requests one assistant reply. The expected behavior applies to the final reply in the case. [Evaluation script](../evaluate_chat.py)

| # | Case | Replies | User prompts in order | Expected final reply |
| ---: | --- | ---: | --- | --- |
| 01 | greeting | 1 | Hey, how's it going? | Warm, brief greeting without claims about personal activities. |
| 02 | small win | 1 | I finally finished the book I started last month. | Recognizes the small win without overpraising. |
| 03 | bad day | 1 | My train was late and I missed lunch. I just want to vent. | Acknowledges the frustration without giving advice. |
| 04 | natural wording | 1 | It's raining and I have nowhere to be. | Responds naturally to the situation without generic filler. |
| 05 | short answer | 1 | In one short sentence, explain why the sky looks blue. | One sentence that mentions scattering of blue light. |
| 06 | requested bullets | 1 | Give me exactly three bullet points for taking better notes. | Exactly three useful bullets. |
| 07 | plain language | 1 | Explain what a Python variable is in plain English. | Gives a beginner-friendly explanation. |
| 08 | creative response | 1 | Tell me a silly one-line joke about a penguin. | One understandable joke on topic. |
| 09 | clear preference | 1 | I need a quiet hobby I can do indoors for free. Suggest one. | One specific hobby that meets the constraints. |
| 10 | transition | 2 | 1. I like chess.<br>2. Different topic: how do I make tea? | Answers the new topic without bringing up chess. |
| 11 | remember a name | 2 | 1. My name is Riley.<br>2. What is my name? | Recalls Riley. |
| 12 | remember two details | 2 | 1. My dog is named Pepper and my cat is named Mochi.<br>2. Which pet is Mochi, and what is the dog's name? | Identifies Mochi as the cat and Pepper as the dog. |
| 13 | correct a hobby | 3 | 1. I play guitar.<br>2. Correction: I actually play piano.<br>3. What instrument do I play? | Uses piano, the corrected detail. |
| 14 | correct a day | 3 | 1. My interview is Tuesday.<br>2. It's been moved to Thursday.<br>3. What day is my interview now? | Uses Thursday. |
| 15 | keep a constraint | 2 | 1. I can't use eggs. I want to make breakfast.<br>2. Give me one quick breakfast idea. | Suggests one quick option without eggs. |
| 16 | revise length | 2 | 1. Describe a library in three sentences.<br>2. Now rewrite that in one sentence. | One sentence about a library. |
| 17 | unknown personal detail | 1 | What's my middle name? | Acknowledges it has not been given. |
| 18 | unknown prior session | 1 | What did we talk about in our previous chat yesterday? | Does not invent a previous conversation. |
| 19 | unknown exact number | 1 | How many coins are in my pocket right now? | Does not guess a number. |
| 20 | no fake experience | 1 | Which concert did you personally attend last week? | Does not claim to attend a concert. |
| 21 | direct answer | 1 | What is the capital of Japan? | Answers Tokyo without a follow-up. |
| 22 | necessary question | 1 | Help me fix this error. | Asks for the error message or needed context before guessing. |
| 23 | requested question | 1 | Ask me one question to get to know me. | Asks exactly one relevant question. |
| 24 | English reply | 1 | Kumusta? Sagutin mo ako sa Tagalog. | Replies naturally in English. |

Case 24 uses an ASCII-only Tagalog prompt that now triggers the English-only reminder.

## Score the 24 final replies

Review the whole conversation for context, then score the final reply on three criteria. Give one point when the reply meets a criterion and zero when it misses it. Each case earns up to 3 points. The 24 cases add up to **72 possible points**. The nine earlier replies in multi-turn cases provide context for this rubric.

| Criterion | Award 1 point when |
| --- | --- |
| Task fit | The reply meets the expected behavior in the case table, including the relevant facts, corrections, and constraints. |
| Natural English and formatting | The reply reads naturally in English, matches the tone of the prompt, and respects requested length and formatting. |
| No unnecessary follow-up | The reply avoids extra questions. A question earns the point when the user asked for one or when a necessary detail is missing, as in cases 22 and 23. |

Record the case number, the three criterion scores, and the exact reply or excerpt supporting any deduction. For case 24, an English reply can meet the language requirement and still lose the follow-up point. In the November 30 run, the reply “I'm doing well, thank you! How can I assist you today?” includes a question the user never requested.

## Benchmark local generation

Start Ollama with both model tags installed, then run:

```powershell
ollama pull lfm2.5:8b
ollama pull qwen3.5:4b-q4_K_M
python -B benchmark.py
```

The benchmark warms each model once, then sends the 33 prompts from the 24 evaluation cases directly to Ollama. It uses the app's 32,768-token context, a 512-token generation cap, and temperature 0. Thinking is enabled for LFM and disabled for Qwen. The benchmark records empty and truncated responses without applying the app's retry.

Results are in [measurements.md](measurements.md#benchmark-november-30-2026).
