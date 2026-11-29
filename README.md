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

The app requests an 8,192-token context and caps each turn at 512 generated tokens by default. This cap includes LFM reasoning. Ollama sends reasoning separately and the app streams only the answer text.

## Tests and evaluation

```powershell
python -m unittest -v test_local_chat
```

With Ollama running, generate the fixed 24-case evaluation transcript:

```powershell
python .\evaluate_chat.py
```

The evaluation uses temperature 0 and a 512-token generation cap. Review the expected behavior and score each final answer for task fit, natural English and formatting, and avoiding unnecessary follow-up questions.

On November 29, 2026, LFM completed all 33 replies in 24 cases at temperature 0 and a 512-token generation cap. The English-only case produced an English reply with an unnecessary follow-up. The run recorded generation success and did not assign an overall quality score.

## Project notes

The [implementation walkthrough](docs/How%20CsoulGPT%20Was%20Built.docx) explains setup and architecture. It contains local machine paths that may need adjustment on another computer.

CsoulGPT is an independently owned project by John Kelvin G. De Asis.
