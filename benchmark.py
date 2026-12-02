"""Compare raw Ollama generation on the CsoulGPT evaluation conversations."""

import json
from statistics import median
from time import perf_counter

from evaluate_chat import CASES
from local_chat import CONTEXT_LENGTH, DEFAULT_MODEL, ChatError, chat_messages, check_ollama, conversation, ollama_connection


MAX_TOKENS = 512
TEMPERATURE = 0
# Fixed think settings keep results comparable with the published run.
MODELS = [(DEFAULT_MODEL, True), ("qwen3.5:4b-q4_K_M", False)]


def measure(model, think, messages):
    body = json.dumps({
        "model": model,
        "stream": True,
        "think": think,
        "messages": messages,
        "options": {"num_ctx": CONTEXT_LENGTH, "num_predict": MAX_TOKENS, "temperature": TEMPERATURE},
    }).encode()
    connection = ollama_connection(300)
    chunks = []
    first_content = None
    start = perf_counter()
    try:
        connection.request("POST", "/api/chat", body, {"Content-Type": "application/json"})
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"Ollama returned HTTP {response.status} for {model}.")
            for line in response:
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("error"):
                    raise RuntimeError(f"Ollama generation failed for {model}: {event['error']}")
                content = event.get("message", {}).get("content")
                if content:
                    if first_content is None:
                        first_content = perf_counter() - start
                    chunks.append(content)
                if event.get("done") is True:
                    tokens = event["eval_count"]
                    return {
                        "answer": "".join(chunks).strip(),
                        "first_content": first_content,
                        "total": perf_counter() - start,
                        "tokens": tokens,
                        "tokens_per_second": tokens / (event["eval_duration"] / 1e9),
                        "stop_reason": event["done_reason"],
                    }
            raise RuntimeError(f"Ollama disconnected before completing the reply for {model}.")
    finally:
        connection.close()


def main():
    try:
        for model, _ in MODELS:
            check_ollama(model)
    except ChatError as error:
        raise SystemExit(str(error)) from None
    print(f"{len(CASES)} cases, {MAX_TOKENS}-token cap, temperature {TEMPERATURE}", flush=True)
    for model, think in MODELS:
        print(f"Measuring {model} (think={think})...", flush=True)
        measure(model, think, [{"role": "user", "content": "hello"}])
        samples = []
        truncated = []
        empty = []
        for index, (name, prompts, _) in enumerate(CASES, 1):
            history = []
            for prompt in prompts:
                messages = chat_messages(history, prompt, MAX_TOKENS, model=model)
                result = measure(model, think, messages)
                samples.append(result)
                if result["stop_reason"] == "length":
                    truncated.append(f"{index:02d} {name}")
                if not result["answer"]:
                    empty.append(f"{index:02d} {name}")
                history = [*conversation(messages), {"role": "assistant", "content": result["answer"]}]

        first = [row["first_content"] for row in samples if row["first_content"] is not None]
        totals = [row["total"] for row in samples]
        print(f"{model} (think={think}): {len(samples)} requested replies")
        print(f"  Truncated: {len(truncated)} {truncated}")
        print(f"  Empty content: {len(empty)} {empty}")
        if first:
            print(f"  Median time to first content: {median(first):.2f} s")
        print(f"  Median total duration: {median(totals):.2f} s")
        print(f"  Median generated tokens/reply: {median(row['tokens'] for row in samples):g}")
        print(f"  Median generation rate: {median(row['tokens_per_second'] for row in samples):.1f} tokens/s", flush=True)


if __name__ == "__main__":
    main()
