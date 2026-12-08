"""The web server. Run: python -m uvicorn backend.main:app --port 8000"""

import json
import os
import time

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend import cache, ollama

app = FastAPI(title="SemCache AI")


# Shown on the page while the answer is being prepared.
THINKING_WORDS = ["Mulling", "Musing", "Cogitating", "Pondering", "Percolating",
                  "Brewing", "Noodling", "Ruminating", "Contemplating", "Deliberating"]


class Question(BaseModel):
    question: str
    chat_id: int | None = None
    request_id: str = ""
    images: list[str] = []


class Settings(BaseModel):
    similarity: float = Field(ge=0.5, le=1.0)
    hours: float = Field(gt=0, le=720)


# no-store so an edit in the editor shows up on the next page refresh
@app.get("/")
def home():
    return FileResponse("frontend/index.html", headers={"Cache-Control": "no-store"})


@app.get("/app.js")
def script():
    return FileResponse("frontend/app.js", headers={"Cache-Control": "no-store"})


# Changes when a frontend file is saved, so the open page can refresh itself.
@app.get("/version")
def version():
    stamps = [str(os.path.getmtime("frontend/" + name)) for name in ("index.html", "app.js")]
    return {"version": "-".join(stamps)}


@app.get("/words")
def words():
    return THINKING_WORDS


stopped = set()


class Stop(BaseModel):
    request_id: str


@app.post("/stop")
def stop(body: Stop):
    stopped.add(body.request_id)
    return {"message": "Stopping."}


def line(data):
    return json.dumps(data) + "\n"


def reply(body):
    question = body.question.strip()
    if not question:
        yield line({"error": "Please type a question."})
        return
    chat_id = body.chat_id
    old = cache.messages(chat_id) if chat_id else []
    start = time.time()
    try:
        follow_up = bool(old) and cache.is_follow_up(question)
        history = []
        if follow_up:
            history = [{"role": m["role"], "content": m["content"]} for m in old[-6:]]
        # an image makes every answer different, so it is never cached
        use_cache = not follow_up and not body.images and not cache.changes_with_time(question)
        vector = ollama.embed(question) if use_cache else None
        found = cache.find(vector, question, ollama.PROMPT_VERSION) if use_cache else None
        if found:
            answer, tokens = found["answer"], found["tokens"]
            yield line({"piece": answer})
        else:
            answer, tokens = "", 0
            for piece, count in ollama.stream(question, history, body.images):
                if body.request_id in stopped:
                    stopped.discard(body.request_id)
                    return
                answer += piece
                tokens += count
                yield line({"piece": piece})
            if use_cache:
                cache.save(question, vector, answer, tokens, ollama.PROMPT_VERSION)
    except Exception as error:
        cache.log(question, error=str(error))
        yield line({"error": "Could not get an answer. Is Ollama running?"})
        return

    ms = round((time.time() - start) * 1000)
    cache.log(question, answer, hit=bool(found), ms=ms, tokens=tokens)
    saved_question = ""
    if use_cache:
        saved_question = found["question"] if found else question
    if not old:
        chat_id = cache.new_chat(question)
    cache.add_message(chat_id, "user", question)
    cache.add_message(chat_id, "assistant", answer, saved_question)
    yield line({"done": True, "hit": bool(found), "ms": ms,
                "saved_question": saved_question, "chat_id": chat_id})


@app.post("/chat")
def chat(body: Question):
    return StreamingResponse(reply(body), media_type="application/x-ndjson")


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


# The evaluation numbers and graphs made by backend/evaluate.py, shown in the "In details" box.
@app.get("/evaluation")
def evaluation():
    if not os.path.exists("docs/results.json"):
        return {"error": "Run python -m backend.evaluate first."}
    return FileResponse("docs/results.json", headers={"Cache-Control": "no-store"})


GRAPHS = {"cache_modes", "language", "kinds", "threshold"}


@app.get("/graph/{name}")
def graph(name: str):
    if name not in GRAPHS:
        return {"error": "No such graph."}
    return FileResponse("docs/graphs/" + name + ".svg", media_type="image/svg+xml")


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
