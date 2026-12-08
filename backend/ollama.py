"""Talks to Ollama, which runs the AI models on your own computer."""

import hashlib
import json

import httpx

URL = "http://127.0.0.1:11434"
CHAT_MODEL = "qwen3.5:4b"
EMBED_MODEL = "nomic-embed-text"

# How the model should answer.
RULES = (
    "Answer in 1 to 3 short sentences. Give the answer first. "
    "Use plain text only: no LaTeX, no $ signs, no headings, no bold. "
    "Write maths like 17 x 24 = 408. Put code inside ``` marks. "
    "Explain in detail only if the user asks. "
    "Do not add extra facts. If you are not sure, say you are not sure."
)

# Changes whenever RULES changes, so answers written with older rules are not reused.
PROMPT_VERSION = hashlib.sha1(RULES.encode()).hexdigest()[:8]


def embed(text):
    """Turn text into a list of numbers (an embedding)."""
    r = httpx.post(URL + "/api/embed",
                   json={"model": EMBED_MODEL, "input": "search_query: " + text},
                   timeout=120)
    r.raise_for_status()
    return r.json()["embeddings"][0]


def stream(question, history=(), images=()):
    """Gives the answer piece by piece as (text, tokens)."""
    message = {"role": "user", "content": question}
    if images:
        message["images"] = list(images)
    body = {
        "model": CHAT_MODEL,
        "messages": [{"role": "system", "content": RULES}] + list(history) + [message],
        "stream": True,
        "think": False,
        "options": {"temperature": 0.2},
    }
    with httpx.stream("POST", URL + "/api/chat", json=body, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            data = json.loads(line)
            tokens = 0
            if data.get("done"):
                tokens = data.get("prompt_eval_count", 0) + data.get("eval_count", 0)
            yield data.get("message", {}).get("content", ""), tokens
