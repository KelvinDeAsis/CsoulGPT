"""The CsoulGPT chat code.

The core works without a terminal or a web server, so any interface can use it:
- errors: the errors the core raises
- language: reply languages, translation requests, the user's name, and replies given without the model
- prompts: the messages sent to the model and the context budget
- ollama: the Ollama server address, the model check, and embeddings
- replies: streaming a reply, with its checks and retries

terminal holds the terminal chat. browser_chat.py at the repository root serves the browser page.
"""
