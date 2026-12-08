"""Saved answers and the call log, both kept in SQLite."""

import json
import math
import os
import re
import sqlite3
import time

DB_PATH = "data/semcache.db"
MIN_SIMILARITY = 0.90          # how close two questions must be to reuse an answer
EXPIRY_SECONDS = 24 * 3600     # saved answers are used for one day
PRICE_PER_1M_TOKENS = 0.20     # imaginary price in USD, Ollama itself is free
SPEND_LIMIT_USD = 1.0          # alert if one day costs more than this
MAX_ANSWERS = 500              # more saved answers would make searching slow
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
    db.execute("CREATE TABLE IF NOT EXISTS answers "
               "(question TEXT, vector TEXT, answer TEXT, tokens INTEGER, created REAL)")
    db.execute("CREATE TABLE IF NOT EXISTS calls "
               "(time REAL, question TEXT, answer TEXT, error TEXT, hit INTEGER, "
               "ms REAL, tokens INTEGER)")
    return db


def run(sql, values=()):
    """Run one SQL command and return the rows."""
    db = connect()
    with db:
        rows = [dict(r) for r in db.execute(sql, values).fetchall()]
    db.close()
    return rows


def similarity(a, b):
    """Cosine similarity: 1.0 means the two vectors point the same way."""
    dot = sum(x * y for x, y in zip(a, b))
    size_a = math.sqrt(sum(x * x for x in a))
    size_b = math.sqrt(sum(y * y for y in b))
    return dot / (size_a * size_b)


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


def find(vector, question=""):
    """Return the most similar saved answer, or None."""
    best, best_score = None, MIN_SIMILARITY
    for row in run("SELECT * FROM answers WHERE created > ?", (time.time() - EXPIRY_SECONDS,)):
        if question and numbers(question) != numbers(row["question"]):
            continue  # "5 + 5" and "5 + 6" look alike but are different
        if are_opposite(question, row["question"]):
            continue
        score = similarity(vector, json.loads(row["vector"]))
        if score >= best_score:
            best, best_score = row, score
    return best


def save(question, vector, answer, tokens):
    run("INSERT INTO answers VALUES (?, ?, ?, ?, ?)",
        (question, json.dumps(vector), answer, tokens, time.time()))
    # keep only the newest answers
    run("DELETE FROM answers WHERE rowid NOT IN "
        "(SELECT rowid FROM answers ORDER BY rowid DESC LIMIT ?)", (MAX_ANSWERS,))


def remove(question):
    run("DELETE FROM answers WHERE question = ?", (question,))


def clear():
    run("DELETE FROM answers")


def log(question, answer="", error=None, hit=False, ms=0, tokens=0):
    run("INSERT INTO calls VALUES (?, ?, ?, ?, ?, ?, ?)",
        (time.time(), question, answer, error, int(hit), ms, tokens))


def price(tokens):
    return tokens / 1_000_000 * PRICE_PER_1M_TOKENS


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
        "average_ms": round(sum(c["ms"] for c in good) / len(good)) if good else 0,
        "spend_today": spend,
        "saved_total": price(sum(c["tokens"] for c in good if c["hit"])),
        "alerts": alerts,
        "recent": calls[:20],
    }
