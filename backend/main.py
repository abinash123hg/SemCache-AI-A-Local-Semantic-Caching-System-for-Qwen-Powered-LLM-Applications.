"""The web server. Run: python -m uvicorn backend.main:app --port 8000"""

import time

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend import cache, ollama

app = FastAPI(title="SemCache AI")


# Shown on the page while the answer is being prepared.
THINKING_WORDS = ["Mulling", "Musing", "Cogitating", "Pondering", "Percolating",
                  "Brewing", "Noodling", "Ruminating", "Contemplating", "Deliberating"]


class Question(BaseModel):
    question: str
    chat_id: int | None = None


class Settings(BaseModel):
    similarity: float = Field(ge=0.5, le=1.0)
    hours: float = Field(gt=0, le=720)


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

    chat_id = body.chat_id
    old_messages = cache.messages(chat_id) if chat_id else []

    start = time.time()
    try:
        # A follow-up needs the earlier chat, so its answer is never cached.
        follow_up = bool(old_messages) and cache.is_follow_up(question)
        history = []
        if follow_up:
            history = [{"role": m["role"], "content": m["content"]} for m in old_messages[-6:]]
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
    saved_question = ""
    if use_cache:
        saved_question = found["question"] if found else question

    if not old_messages:
        chat_id = cache.new_chat(question)
    cache.add_message(chat_id, "user", question)
    cache.add_message(chat_id, "assistant", answer, saved_question)
    return {"answer": answer, "hit": bool(found), "ms": ms,
            "saved_question": saved_question, "chat_id": chat_id}


@app.get("/chats")
def chats():
    return cache.chats()


@app.get("/chats/{chat_id}")
def chat_messages(chat_id: int):
    return cache.messages(chat_id)


@app.delete("/chats/{chat_id}")
def delete_chat(chat_id: int):
    cache.delete_chat(chat_id)
    return {"message": "Chat deleted."}


@app.get("/answers")
def answers():
    return cache.saved_answers()


@app.get("/settings")
def get_settings():
    return {**cache.settings(), "chat_model": ollama.CHAT_MODEL, "embed_model": ollama.EMBED_MODEL}


@app.post("/settings")
def set_settings(body: Settings):
    cache.change_settings(body.similarity, body.hours)
    return {"message": "Saved."}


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
