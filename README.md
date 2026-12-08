# SemCache AI

A small semantic cache for a local LLM. If you ask the same or a very similar
question again, the saved answer is returned without running the model.
The page also shows a dashboard: calls, errors, time, cost and alerts.

## How it works

1. The question is turned into a list of numbers (embedding).
2. ChromaDB (a vector database) finds the closest saved questions by cosine similarity.
3. If the similarity is 0.90 or more, the saved answer is returned.
4. Otherwise the model answers, and the answer is saved for one day.

## Chat history

Each chat is saved separately. Use **New chat** to start one, and open old ones
from **Recents** in the sidebar.

## Analysis page

Analytics, Cache Explorer, Benchmark (cache time vs model time) and Settings.
The button at the bottom of the sidebar switches between day and dark mode.

## Accuracy evaluation

102 question pairs check the cache: precision, recall and false hits for no cache,
exact cache and semantic cache, plus a study of Hinglish questions.
Run `python -m backend.evaluate`, then read [docs/EVALUATION.md](docs/EVALUATION.md)
for the report, the architecture diagram and the graphs.

## Limitations and fixes

| Limitation | Fix in this project |
|------------|---------------------|
| Similar questions with different numbers | numbers must match |
| Answers that change with time | words like "today" or "latest" skip the cache |
| A wrong saved answer | "Wrong answer" button removes it |
| Search gets slower as the cache grows | ChromaDB indexed search, newest 5000 answers kept |
| Opposite words ("ascending" / "descending") | a list of opposite pairs blocks the match |
| Follow-up questions ("explain it") | last 3 turns of that chat are sent; not cached |
| Cost is not real | shown as an estimate next to the actual $0 bill |

These are simple rules, so some cases can still slip through.

## Run (Windows)

1. Install Python 3.11+ and [Ollama](https://ollama.com/).
   `start.bat` downloads the models: `qwen3.5:4b` (answers, about 3.5 GB) and
   `nomic-embed-text` (embeddings, about 274 MB).
2. Double-click `start.bat`.
3. Open <http://127.0.0.1:8000>. Press Ctrl+C in the window to stop.

## Files

| File | Work |
|------|------|
| `data/semcache.db` | chats, messages and call log |
| `backend/main.py` | web server (FastAPI) |
| `backend/cache.py` | ChromaDB cache, SQLite call log, dashboard numbers |
| `backend/ollama.py` | talks to the models |
| `backend/evaluate.py` | accuracy benchmark (102 pairs) and graphs |
| `docs/EVALUATION.md` | evaluation report, architecture diagram, results |
| `frontend/` | web page |
| `tests/test_cache.py` | tests: `python -m unittest tests.test_cache` |

The cost is imaginary (what a paid API might charge). Ollama is free.
