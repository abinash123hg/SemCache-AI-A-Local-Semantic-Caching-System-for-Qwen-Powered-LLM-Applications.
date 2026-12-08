"""Talks to Ollama, which runs the AI models on your own computer."""

import httpx

URL = "http://127.0.0.1:11434"
CHAT_MODEL = "qwen3.5:4b"
EMBED_MODEL = "nomic-embed-text"


def embed(text):
    """Turn text into a list of numbers (an embedding)."""
    r = httpx.post(URL + "/api/embed",
                   json={"model": EMBED_MODEL, "input": "search_query: " + text},
                   timeout=120)
    r.raise_for_status()
    return r.json()["embeddings"][0]


def generate(question, history=()):
    """Ask the chat model. Returns (answer, tokens used)."""
    messages = list(history) + [{"role": "user", "content": question}]
    r = httpx.post(URL + "/api/chat",
                   json={"model": CHAT_MODEL, "messages": messages, "stream": False,
                         "think": False},  # skip the thinking step: faster
                   timeout=120)
    r.raise_for_status()
    data = r.json()
    tokens = data.get("prompt_eval_count", 0) + data.get("eval_count", 0)
    return data["message"]["content"], tokens
