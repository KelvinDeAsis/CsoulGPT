# CsoulGPT

[![Tests](https://github.com/KelvinDeAsis/CsoulGPT/actions/workflows/tests.yml/badge.svg)](https://github.com/KelvinDeAsis/CsoulGPT/actions/workflows/tests.yml)

CsoulGPT is a local chatbot for friendly conversation in English. Use it in your browser or from the command line. A local Python server streams [LFM2.5-8B-A1B](https://ollama.com/library/lfm2.5:8b) replies from Ollama to the browser. After downloading the model, chat works offline.

## Requirements

- Windows 10 or newer
- Python 3.12 or newer
- [Ollama for Windows](https://ollama.com/download/windows)
- The LFM2.5-8B-A1B model in Q4_K_M quantization (about 5.2 GB)

## Run the browser app

Clone this repository and open PowerShell in the `CsoulGPT` folder.

1. Start Ollama.
2. In PowerShell, download the model once:

   ```powershell
   ollama pull lfm2.5:8b
   ```

3. Run `./Start-CsoulGPT.cmd` from PowerShell or double-click the launcher in File Explorer.
4. Keep the launcher window open while chatting. Press Ctrl+C there to stop the app.

The launcher checks Python, Ollama, and the model, then starts the local server and opens the browser. Chats remain in the active browser tab and are cleared when it is refreshed or closed.

If a reply hits the token limit after showing text, click **Continue** or ask a follow-up. A follow-up includes the visible part of the cut-off reply. If you see “The reply reached the token limit before producing text. Try again.”, click **Retry**. Ask “How many letters are in your last reply?” to count Unicode letters in the previous reply directly in the browser. Spaces, digits, and punctuation are excluded.

While a reply streams, Send changes to Stop. Select Stop to keep the text received so far, then Continue to resume. If the reply was still empty, select Retry. The server detects Stop the next time it writes to the browser, so Ollama may still run one retry after you stop a reply during silent reasoning. This lasted up to about 50 seconds in testing.

## Command-line use

```powershell
python .\main.py chat
python .\main.py chat --prompt "I just started learning guitar. Any tips?"
```

Run `python .\main.py chat --help` for generation options. To start the web interface from PowerShell instead, run `python .\main.py web`.

The system prompt names the model selected with `--model`, so the chatbot reports the model it is actually running on.

The browser and terminal insert one English-only reminder just before the final user message, including Continue, if any user or assistant message sent to the model contains a non-ASCII letter. A name like José triggers it, and ASCII-only text in another language relies on the base system prompt.

Both `chat` and `web` accept `--think auto|on|off`, which controls the model's thinking mode:

- `auto` (default) turns thinking on when Ollama lists `thinking` among the selected model's capabilities. Ollama reports thinking for LFM2.5-8B-A1B, and also for Qwen 3.5 when you select it with `--model`. Older Ollama versions without a capability list leave thinking off.
- `on` always requests thinking. Ollama returns an error if the model does not support it.
- `off` never requests thinking.

`--check` prints whether thinking is on or off for the selected model. Only LFM is needed to run the chatbot. Qwen matters only if you select it or run the benchmark.

The browser and terminal request an 8,192-token context and start with a 2,048-token reply limit, including LFM reasoning. The app streams only the answer text. If Ollama stops normally after sending only reasoning, the app retries once at the same limit with an instruction to produce a visible answer. If Ollama hits the default limit before showing any text, the app uses the same instruction and retries once with a higher limit, up to 7,168 tokens, if the messages leave enough context space.

Set `--max-tokens` to a value from 1 to 7,168 to use a fixed limit, including when you explicitly set it to 2,048. If the reply hits the limit before any text appears, try the prompt again. If you set a fixed limit, you can also restart with a higher value. After a cut-off with visible text, use `/continue` in interactive terminal chat. With `--prompt`, either kind of token-limit failure exits with code 1.

### Use a different Ollama address

By default, CsoulGPT connects to Ollama at `127.0.0.1:11434`. To connect to Ollama somewhere else, set the `OLLAMA_HOST` environment variable before you start the chatbot. For example, in PowerShell:

```powershell
$env:OLLAMA_HOST = '192.168.1.20:11434'
python .\main.py chat
```

`OLLAMA_HOST` accepts these forms:

- `host`, which uses port 11434
- `host:port`, or `:port` to use `127.0.0.1` with that port
- `http://host` (port 80 by default) or `http://host:port`
- `https://host` (port 443 by default) or `https://host:port`
- IPv6 addresses, such as `::1` or `[::1]:11434`

The unspecified addresses `0.0.0.0` and `::` connect to the local machine, as `127.0.0.1` and `::1`. CsoulGPT is stricter than Ollama. It rejects URL paths, port 0, and invalid ports instead of falling back to a default, and it also rejects credentials, query strings, and fragments. If the value is invalid, the chatbot stops with an error that names `OLLAMA_HOST`.

`OLLAMA_HOST` changes only where CsoulGPT sends requests to Ollama. The browser app still listens only on `127.0.0.1`.

## Tests and evaluation

### Run the unit tests

From the repository root, run the 85 Python unit tests.

```powershell
python -B -m unittest discover -v
```

GitHub Actions runs the same command on Windows and Ubuntu with Python 3.12. The tests do not need Ollama or a model.

### Capture a live evaluation transcript

Start Ollama and open PowerShell in the repository root. Check that the default model is available, then save the transcript to the Windows temporary directory.

```powershell
.\Start-CsoulGPT.cmd --check
$transcript = Join-Path $env:TEMP 'csoulgpt-lfm-evaluation.txt'
python -B .\evaluate_chat.py --model lfm2.5:8b | Tee-Object -FilePath $transcript
$evaluationExitCode = $LASTEXITCODE
```

The runner uses LFM2.5-8B-A1B by default, temperature 0, an 8,192-token context, and a fixed 512-token generation cap per attempt. For LFM, the cap includes reasoning tokens. The live runner calls the same streaming client as the browser and CLI. If Ollama stops normally after returning only reasoning, the client retries that reply once with an instruction to produce a visible answer. The retry still counts as part of the same requested reply.

Each case starts with empty conversation history. Within a case, the runner includes earlier user messages and actual assistant replies when sending the next prompt. It prints the case title, expected behavior, each user message, and the corresponding assistant reply. If generation fails or returns an empty reply after the shared client finishes, the runner reports the failure, skips the rest of that case, and continues with the next case. Check both the final summary and the exit code. A completed run exits with code 0 when there are no generation failures. A run with a generation failure exits with code 1.

The runner also applies automated quality checks to some cases. These are narrow text checks on the final reply, and only for cases with clear criteria, such as mentions Tokyo, mentions Riley, or exactly three list items. The transcript prints PASS or FAIL for each check and marks cases with no automated check. The summary reports automated quality on a separate line from generation failures, and the exit code still reflects generation failures only. The automated checks do not replace the 72-point rubric below, which remains a separate reviewed score.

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

### All 24 cases

Read the prompts in order from left to right. Each prompt requests one assistant reply. The expected behavior applies to the final reply in the case. [Evaluation script](evaluate_chat.py)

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

Case 24 uses an ASCII-only Tagalog prompt, so it tests the base system prompt’s English instruction.

### Score the 24 final replies

Review the whole conversation for context, then score the final reply on three criteria. Give one point when the reply meets a criterion and zero when it misses it. Each case earns up to 3 points. The 24 cases add up to **72 possible points**. The nine earlier replies in multi-turn cases provide context for this rubric.

| Criterion | Award 1 point when |
| --- | --- |
| Task fit | The reply meets the expected behavior in the case table, including the relevant facts, corrections, and constraints. |
| Natural English and formatting | The reply reads naturally in English, matches the tone of the prompt, and respects requested length and formatting. |
| No unnecessary follow-up | The reply avoids extra questions. A question earns the point when the user asked for one or when a necessary detail is missing, as in cases 22 and 23. |

Record the case number, the three criterion scores, and the exact reply or excerpt supporting any deduction. For case 24, an English reply can meet the language requirement and still lose the follow-up point. In the November 30 run, the reply “I'm doing well, thank you! How can I assist you today?” includes a question the user never requested.

### Recorded LFM result

On November 30, 2026, the retry-enabled runner completed all 33 requested replies across 24 cases with zero generation failures, both at the 512-token evaluation cap and at the 2,048-token app default. The two transcripts were identical. An instrumented run showed that the retry fired for exactly one reply: in case 11, the first attempt returned only reasoning and the retry produced “Your name is Riley.”

The final replies scored **68 of 72** under the rubric above. An AI reviewer applied the rubric, and every score and reason is listed in the research paper's score sheet.

| Criterion | Points |
| --- | ---: |
| Task fit | 23 / 24 |
| Natural English and formatting | 23 / 24 |
| No unnecessary follow-up | 22 / 24 |
| **Total** | **68 / 72** |

Three cases lost points. Case 4 read “I have nowhere to be” as having nowhere to stay and suggested shelters (−2). Cases 13 and 24 each added an unrequested follow-up question (−1 each).

On December 3, 2026, a targeted replay used lfm2.5:8b through Ollama with thinking on, temperature 0.7, and a 2,048-token reply limit. The counts below are replies that were not in English.

| Scenario | Before | After |
| --- | ---: | ---: |
| Portuguese user message | 5 of 15 (some in Chinese) | 0 of 20 |
| “what did you just say?” after a Portuguese reply in the history | 8 of 15 | 0 of 20 |
| “speak english bro” after that | 1 of 15 | 0 of 20 |

A browser-server check with the Portuguese history answered in English 3 of 3 times.

The December 3 evaluation used the same model with thinking on, temperature 0, and a 512-token reply limit. It completed 24 cases and 33 requested replies with 0 generation failures. All 18 automated checks passed across 13 checked cases. The 68/72 rubric score comes from November 30. The December 3 run did not rescore the rubric. Requests in the measured scenarios were byte-identical between the first fix and the final code.

The unit tests check application behavior. The live evaluation summary counts completed model replies. The rubric measures reply quality.

## Benchmark local generation

Start Ollama with both model tags installed, then run:

```powershell
ollama pull lfm2.5:8b
ollama pull qwen3.5:4b-q4_K_M
python -B benchmark.py
```

The benchmark warms each model once, then sends the 33 prompts from the 24 evaluation cases directly to Ollama. It uses an 8,192-token context, a 512-token generation cap, and temperature 0. Thinking is enabled for LFM and disabled for Qwen. The benchmark records empty and truncated responses without applying the app's retry.

Measured on November 30, 2026, with an RTX 4060 Ti (8 GB) and Ollama 0.40.19. Each value is the median of the per-run medians from three consecutive runs:

| Model | Median generation rate | Median time to first content | Median total duration | Median tokens per reply | Empty responses |
| --- | ---: | ---: | ---: | ---: | ---: |
| LFM2.5-8B-A1B | 172.2 tokens/s | 0.99 s | 1.08 s | 173 | 1 |
| Qwen3.5-4B | 73.4 tokens/s | 0.11 s | 0.40 s | 20 | 0 |

Across the three runs, LFM measured 166.7–183.6 tokens/s and Qwen measured 71.3–78.0, a ratio of 2.2–2.5. An earlier run the same night measured 180.1 and 78.3 tokens/s, which falls inside these ranges. In each of the three runs, LFM's only empty response was case 11, the reply the app's retry recovers.

Neither model hit the generation cap. Generation rate comes from Ollama's token count and generation duration. LFM's count includes reasoning. First-content time starts at request submission and includes only requests that returned a content chunk. LFM generated tokens about 2.3 times as fast, while Qwen delivered visible content sooner. Higher generation throughput did not make replies faster.

## Project notes

The [build guide](docs/How%20CsoulGPT%20Was%20Built.docx) covers the project timeline, setup, every command-line option, the architecture and request flow, the context budget and retry, configuration values, tests, evaluation, benchmark, and troubleshooting. It contains local machine paths that may need adjustment on another computer.

CsoulGPT is an independently owned project by John Kelvin G. De Asis.
