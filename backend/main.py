"""The web server. Run: python -m uvicorn backend.main:app --port 8000"""

import time

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend import cache, ollama

app = FastAPI(title="SemCache AI")


# Shown on the page while the answer is being prepared.
THINKING_WORDS = ["Mulling", "Musing", "Cogitating", "Pondering", "Percolating",
                  "Brewing", "Noodling", "Ruminating", "Contemplating", "Deliberating"]


class Question(BaseModel):
    question: str
    history: list[dict] = []


@app.get("/")
def home():
    return FileResponse("frontend/index.html")


@app.get("/app.js")
def script():
    return FileResponse("frontend/app.js")


@app.get("/words")
def words():
    return THINKING_WORDS


@app.post("/chat")
def chat(body: Question):
    question = body.question.strip()
    if not question:
        return {"error": "Please type a question."}

    start = time.time()
    try:
        # A follow-up needs the earlier chat, so its answer is never cached.
        follow_up = bool(body.history) and cache.is_follow_up(question)
        history = body.history[-6:] if follow_up else []
        use_cache = not follow_up and not cache.changes_with_time(question)
        vector = ollama.embed(question) if use_cache else None
        found = cache.find(vector, question) if use_cache else None
        if found:
            answer, tokens = found["answer"], found["tokens"]
        else:
            answer, tokens = ollama.generate(question, history)
            if use_cache:
                cache.save(question, vector, answer, tokens)
    except Exception as error:
        cache.log(question, error=str(error))
        return {"error": "Could not get an answer. Is Ollama running?"}

    ms = round((time.time() - start) * 1000)
    cache.log(question, answer, hit=bool(found), ms=ms, tokens=tokens)
    saved_question = found["question"] if found else question
    return {"answer": answer, "hit": bool(found), "ms": ms, "saved_question": saved_question}


@app.get("/stats")
def stats():
    return cache.stats()


@app.post("/wrong")
def wrong(body: Question):
    cache.remove(body.question)
    return {"message": "Removed from cache."}


@app.post("/clear")
def clear():
    cache.clear()
    return {"message": "Cache cleared."}
