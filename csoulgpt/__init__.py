"""The CsoulGPT chat code.

The core works without a terminal or a web server, so any interface can use it:
- errors: the errors the core raises
- language: what English needs (letters and words that call for the reminder), the user's name, and replies given without the model
- prompts: the messages sent to the model and the context budget
- ollama: the Ollama server address, the model check, and embeddings
- replies: streaming a reply, with its checks and retries

terminal holds the terminal chat. browser_chat.py at the repository root serves the browser page.

Each module imports the names it uses, so patching a name in one module changes only that module. Patch the
module that uses the name, or patch local_chat.NAME to change it in every module that holds it.
"""
