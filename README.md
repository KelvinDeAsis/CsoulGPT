# CsoulGPT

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

## Command-line use

```powershell
python .\main.py chat
python .\main.py chat --prompt "I just started learning guitar. Any tips?"
```

Run `python .\main.py chat --help` for generation options. To start the web interface from PowerShell instead, run `python .\main.py web`.

The browser and terminal request an 8,192-token context and cap each generation at 2,048 tokens by default, including LFM reasoning. The app streams only the answer text. If Ollama stops normally after sending reasoning without an answer, the shared client retries once with a clearer instruction to produce visible text.

## Tests and evaluation

```powershell
python -B -m unittest -v test_local_chat
```

With Ollama running, generate the fixed 24-case evaluation transcript:

```powershell
python .\evaluate_chat.py
```

The evaluation uses temperature 0 and a 512-token generation cap. Review the expected behavior and score each final answer for task fit, natural English and formatting, and avoiding unnecessary follow-up questions.

On November 29, 2026, LFM completed 33 of 33 replies across 24 cases with zero generation failures at temperature 0 and a 512-token cap. In case 11 ("remember a name"), the retry returned "Your name is Riley." The English-only case produced an English reply with an unnecessary follow-up. The reported result measures generation completion. The separate quality rubric is described above.

## Benchmark local generation

Start Ollama with both model tags installed, then run:

```powershell
ollama pull lfm2.5:8b
ollama pull qwen3.5:4b-q4_K_M
python -B benchmark.py
```

The benchmark warms each model once, then sends the 33 prompts from the 24 evaluation cases directly to Ollama. It uses an 8,192-token context, a 512-token generation cap, and temperature 0. Thinking is enabled for LFM and disabled for Qwen. The benchmark records empty and truncated responses without applying the app's retry.

Measured on November 30, 2026, using an RTX 4060 Ti and Ollama 0.40.19:

| Model | Median generation rate | Median time to first content | Median total duration | Empty responses |
| --- | ---: | ---: | ---: | ---: |
| LFM2.5-8B-A1B | 180.1 tokens/s | 0.94 s | 1.06 s | 1 |
| Qwen3.5-4B | 78.3 tokens/s | 0.11 s | 0.39 s | 0 |

Neither model hit the generation cap. Generation rate comes from Ollama's token count and generation duration. LFM's count includes reasoning. First-content time starts at request submission and includes only requests that returned a content chunk. In this run, LFM generated tokens about 2.3 times as fast, while Qwen delivered visible content sooner. This timing run did not score reply quality.

## Project notes

The [implementation walkthrough](docs/How%20CsoulGPT%20Was%20Built.docx) explains setup and architecture. It contains local machine paths that may need adjustment on another computer.

CsoulGPT is an independently owned project by John Kelvin G. De Asis.
