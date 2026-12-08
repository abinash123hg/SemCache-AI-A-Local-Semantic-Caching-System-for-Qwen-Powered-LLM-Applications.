"""Saved answers are kept in ChromaDB (a vector database), the call log and chats in SQLite."""

import os
import re
import sqlite3
import time
import uuid

import chromadb
from chromadb.config import Settings

DB_PATH = "data/semcache.db"
MIN_SIMILARITY = 0.90          # how close two questions must be to reuse an answer
EXPIRY_HOURS = 24              # saved answers are used for one day
PRICE_PER_1M_TOKENS = 0.20     # imaginary price in USD, Ollama itself is free
SPEND_LIMIT_USD = 1.0          # alert if one day costs more than this
MAX_ANSWERS = 5000             # oldest answers are removed after this
TIME_WORDS = {"today", "now", "latest", "current", "tomorrow", "yesterday", "weather"}
OPPOSITES = [("ascending", "descending"), ("increase", "decrease"), ("max", "min"),
             ("maximum", "minimum"), ("start", "stop"), ("enable", "disable"),
             ("add", "remove"), ("open", "close"), ("advantages", "disadvantages")]
FOLLOW_UP_WORDS = {"it", "its", "this", "that", "these", "those", "they", "them",
                   "he", "she", "above", "previous", "more", "again"}


def connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE IF NOT EXISTS calls "
               "(time REAL, question TEXT, answer TEXT, error TEXT, hit INTEGER, "
               "ms REAL, tokens INTEGER)")
    db.execute("CREATE TABLE IF NOT EXISTS chats (id INTEGER PRIMARY KEY, title TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS messages "
               "(chat_id INTEGER, role TEXT, content TEXT, saved_question TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS settings (similarity REAL, hours REAL)")
    return db


def settings():
    rows = run("SELECT * FROM settings")
    return rows[0] if rows else {"similarity": MIN_SIMILARITY, "hours": EXPIRY_HOURS}


def change_settings(similarity, hours):
    run("DELETE FROM settings")
    run("INSERT INTO settings VALUES (?, ?)", (similarity, hours))


def saved_answers():
    """Everything in the cache, newest first (for the Cache Explorer)."""
    saved = answers().get(include=["metadatas"])["metadatas"]
    return sorted(saved, key=lambda item: item["created"], reverse=True)


def new_chat(first_question):
    """Create a chat, named after its first question. Returns its id."""
    db = connect()
    with db:
        chat_id = db.execute("INSERT INTO chats (title) VALUES (?)",
                             (first_question[:40],)).lastrowid
    db.close()
    return chat_id


def chats():
    return run("SELECT id, title FROM chats ORDER BY id DESC")


def add_message(chat_id, role, content, saved_question=""):
    run("INSERT INTO messages VALUES (?, ?, ?, ?)", (chat_id, role, content, saved_question))


def messages(chat_id):
    return run("SELECT role, content, saved_question FROM messages "
               "WHERE chat_id = ? ORDER BY rowid", (chat_id,))


def delete_chat(chat_id):
    run("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
    run("DELETE FROM chats WHERE id = ?", (chat_id,))


def run(sql, values=()):
    """Run one SQL command and return the rows."""
    db = connect()
    with db:
        rows = [dict(r) for r in db.execute(sql, values).fetchall()]
    db.close()
    return rows


def answers():
    """The ChromaDB collection that holds the saved answers."""
    folder = os.path.join(os.path.dirname(DB_PATH), "chroma")
    client = chromadb.PersistentClient(path=folder,
                                       settings=Settings(anonymized_telemetry=False))
    # "cosine" means distance = 1 - cosine similarity
    return client.get_or_create_collection("answers", metadata={"hnsw:space": "cosine"},
                                           embedding_function=None)


def numbers(text):
    return re.findall(r"\d+", text)


def changes_with_time(question):
    """True if the answer can be different later, so it must not be cached."""
    words = re.findall(r"[a-z]+", question.lower())
    return any(word in TIME_WORDS for word in words)


def words_in(text):
    return set(re.findall(r"[a-z]+", text.lower()))


def are_opposite(first, second):
    """True if one question says "ascending" and the other "descending"."""
    a, b = words_in(first), words_in(second)
    for x, y in OPPOSITES:
        if (x in a and y in b) or (y in a and x in b):
            return True
    return False


def is_follow_up(question):
    """True if the question only makes sense together with the earlier chat."""
    words = words_in(question)
    return len(question.split()) <= 2 or bool(words & FOLLOW_UP_WORDS)


def find(vector, question="", version=""):
    """Return the most similar saved answer written with the same rules, or None."""
    current = settings()
    oldest_allowed = time.time() - current["hours"] * 3600
    result = answers().query(query_embeddings=[vector], n_results=5,
                             where={"$and": [{"created": {"$gt": oldest_allowed}},
                                             {"version": version}]})
    # results come nearest first
    for data, distance in zip(result["metadatas"][0], result["distances"][0]):
        if 1 - distance < current["similarity"]:
            break
        if question and numbers(question) != numbers(data["question"]):
            continue  # "5 + 5" and "5 + 6" look alike but are different
        if are_opposite(question, data["question"]):
            continue
        return data
    return None


def save(question, vector, answer, tokens, version=""):
    collection = answers()
    collection.add(ids=[str(uuid.uuid4())], embeddings=[vector],
                   metadatas=[{"question": question, "answer": answer, "tokens": tokens,
                               "created": time.time(), "version": version}])
    # keep only the newest answers
    if collection.count() > MAX_ANSWERS:
        saved = collection.get(include=["metadatas"])
        oldest_first = sorted(zip(saved["ids"], saved["metadatas"]),
                              key=lambda item: item[1]["created"])
        extra = len(oldest_first) - MAX_ANSWERS
        collection.delete(ids=[item[0] for item in oldest_first[:extra]])


def remove(question):
    answers().delete(where={"question": question})


def clear():
    collection = answers()
    ids = collection.get()["ids"]
    if ids:
        collection.delete(ids=ids)


def log(question, answer="", error=None, hit=False, ms=0, tokens=0):
    run("INSERT INTO calls VALUES (?, ?, ?, ?, ?, ?, ?)",
        (time.time(), question, answer, error, int(hit), ms, tokens))


def price(tokens):
    return tokens / 1_000_000 * PRICE_PER_1M_TOKENS


def average_ms(calls):
    return round(sum(c["ms"] for c in calls) / len(calls)) if calls else 0


def stats():
    """Everything the dashboard shows."""
    calls = run("SELECT * FROM calls ORDER BY time DESC")
    good = [c for c in calls if not c["error"]]
    hits = sum(c["hit"] for c in good)

    day_ago = time.time() - 24 * 3600
    today = [c for c in calls if c["time"] > day_ago]
    spend = price(sum(c["tokens"] for c in today if not c["hit"]))
    errors_today = sum(1 for c in today if c["error"])

    alerts = []
    if spend > SPEND_LIMIT_USD:
        alerts.append("Spending is above the daily limit.")
    if today and errors_today / len(today) > 0.2:
        alerts.append("More than 20% of calls failed in the last 24 hours.")

    return {
        "total": len(calls),
        "hits": hits,
        "misses": len(good) - hits,
        "errors": len(calls) - len(good),
        "average_ms": average_ms(good),
        "cache_ms": average_ms([c for c in good if c["hit"]]),
        "model_ms": average_ms([c for c in good if not c["hit"]]),
        "spend_today": spend,
        "saved_total": price(sum(c["tokens"] for c in good if c["hit"])),
        "alerts": alerts,
        "recent": calls[:20],
    }
