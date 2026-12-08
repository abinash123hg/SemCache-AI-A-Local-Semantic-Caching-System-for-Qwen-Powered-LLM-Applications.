"""Accuracy check for the cache: 102 question pairs, three modes, precision/recall/false hits.

Run:  python -m backend.evaluate
It writes docs/results.json, docs/results.md and the SVG graphs into docs/graphs/.
Everything happens in a throw-away database, so the real cache is not touched.
"""

import json
import os
import re
import shutil
import time

from backend import cache, ollama

TMP = "data/eval_tmp"
OUT = "docs"
GRAPHS = os.path.join(OUT, "graphs")

# Each pair is (first question, second question, same meaning?, language, kind).
# same = True  -> the cache SHOULD reuse the first answer
# same = False -> the cache must NOT reuse it (that would be a false hit)
PAIRS = [
    # ---- 12 repeats: exact same question, only case/spaces/punctuation differ ----
    ("What is the capital of India?", "what is the capital of india", True, "en", "repeat"),
    ("How do I reverse a string in Python?", "  How do I reverse a string in Python?  ", True, "en", "repeat"),
    ("Python me list kaise banate hain?", "python me list kaise banate hain?", True, "hi", "repeat"),
    ("What is caching?", "What is caching", True, "en", "repeat"),
    ("Explain DBMS normalization.", "explain dbms normalization", True, "en", "repeat"),
    ("Mera laptop slow chal raha hai, kya karun?", "Mera laptop slow chal raha hai kya karun", True, "hi", "repeat"),
    ("How to write a while loop in C?", "how to write a while loop in C", True, "en", "repeat"),
    ("What is the difference between AI and ML?", "what is the difference between ai and ml", True, "en", "repeat"),
    ("Semantic cache kaise kaam karta hai?", "Semantic cache kaise kaam karta hai", True, "hi", "repeat"),
    ("How do I create a GitHub repository?", "How do I create a github repository?", True, "en", "repeat"),
    ("What is 100 / 4?", "what is 100 / 4?", True, "en", "repeat"),
    ("Explain recursion with an example.", "explain recursion with an example", True, "en", "repeat"),

    # ---- 25 English paraphrases: same meaning, different words ----
    ("What is the capital of France?", "Which city is the capital of France?", True, "en", "paraphrase"),
    ("How do I reverse a list in Python?", "What is the way to reverse a Python list?", True, "en", "paraphrase"),
    ("What is machine learning?", "Explain what machine learning means.", True, "en", "paraphrase"),
    ("How many continents are there?", "What is the total number of continents?", True, "en", "paraphrase"),
    ("What does HTTP stand for?", "What is the full form of HTTP?", True, "en", "paraphrase"),
    ("How do I install numpy?", "What is the command to install numpy?", True, "en", "paraphrase"),
    ("What is the difference between RAM and ROM?", "How is RAM different from ROM?", True, "en", "paraphrase"),
    ("Who wrote Hamlet?", "Which person wrote the play Hamlet?", True, "en", "paraphrase"),
    ("What is a primary key in SQL?", "What does primary key mean in SQL?", True, "en", "paraphrase"),
    ("How do I center a div in CSS?", "What is the way to center a div using CSS?", True, "en", "paraphrase"),
    ("What is the boiling point of water?", "At what temperature does water boil?", True, "en", "paraphrase"),
    ("How does a neural network learn?", "In what way does a neural network learn?", True, "en", "paraphrase"),
    ("What is the largest planet in the solar system?", "Which planet is the biggest in our solar system?", True, "en", "paraphrase"),
    ("How do I create a virtual environment in Python?", "What is the command to make a Python virtual environment?", True, "en", "paraphrase"),
    ("What is the use of an index in a database?", "Why do databases use an index?", True, "en", "paraphrase"),
    ("How do I write a for loop in JavaScript?", "What is the syntax for a JavaScript for loop?", True, "en", "paraphrase"),
    ("What causes earthquakes?", "Why do earthquakes happen?", True, "en", "paraphrase"),
    ("What is photosynthesis?", "Explain the process of photosynthesis.", True, "en", "paraphrase"),
    ("How do I sort a dictionary by value in Python?", "What is the way to sort a Python dictionary by its values?", True, "en", "paraphrase"),
    ("What is the speed of light?", "How fast does light travel?", True, "en", "paraphrase"),
    ("What is a deadlock in operating systems?", "Explain deadlock in an operating system.", True, "en", "paraphrase"),
    ("How do I merge two dictionaries in Python?", "What is the way to combine two Python dictionaries?", True, "en", "paraphrase"),
    ("What is the capital of Japan?", "Which city is Japan's capital?", True, "en", "paraphrase"),
    ("How does caching improve speed?", "In what way does a cache make things faster?", True, "en", "paraphrase"),
    ("What is the difference between TCP and UDP?", "How is TCP different from UDP?", True, "en", "paraphrase"),

    # ---- 25 Hinglish paraphrases: same meaning, different words ----
    ("Delhi me sabse accha college kaunsa hai?", "Delhi ka best college konsa hai?", True, "hi", "paraphrase"),
    ("Python me list aur tuple me kya difference hai?", "Python list vs tuple me kya antar hai?", True, "hi", "paraphrase"),
    ("Mujhe Python me file kaise padhni hai?", "Python me ek file kaise read karein?", True, "hi", "paraphrase"),
    ("Machine learning kya hota hai?", "Machine learning ka matlab kya hai?", True, "hi", "paraphrase"),
    ("Bharat ki rajdhani kya hai?", "India ki capital konsi hai?", True, "hi", "paraphrase"),
    ("Python me error kaise handle karte hain?", "Python me exception kaise handle kare?", True, "hi", "paraphrase"),
    ("Database me primary key kya hoti hai?", "DB me primary key ka matlab kya hai?", True, "hi", "paraphrase"),
    ("Laptop slow kyun chalta hai?", "Laptop dheere kyun chal raha hota hai?", True, "hi", "paraphrase"),
    ("Ek website kaise banate hain?", "Website banane ka tarika kya hai?", True, "hi", "paraphrase"),
    ("Mera code kaam kyun nahi kar raha?", "Mera program kyun nahi chal raha?", True, "hi", "paraphrase"),
    ("Python me loop kaise likhte hain?", "Python me for loop kaise likhein?", True, "hi", "paraphrase"),
    ("AI aur ML me kya fark hai?", "AI or ML me antar kya hai?", True, "hi", "paraphrase"),
    ("Interview ke liye kaise prepare karein?", "Interview ki taiyari kaise karni chahiye?", True, "hi", "paraphrase"),
    ("Python me function kya hota hai?", "Function ka matlab Python me kya hai?", True, "hi", "paraphrase"),
    ("Mujhe apna laptop kaise theek karna hai?", "Laptop ko thik karna kaise hai?", True, "hi", "paraphrase"),
    ("Python me string ko reverse kaise karein?", "Python me string ulta kaise karte hain?", True, "hi", "paraphrase"),
    ("Cloud computing kya hai?", "Cloud computing ka matlab samjhao.", True, "hi", "paraphrase"),
    ("Git me commit kaise karte hain?", "Git me commit karne ka tarika kya hai?", True, "hi", "paraphrase"),
    ("Mujhe project ka idea do.", "Ek project ka idea batao.", True, "hi", "paraphrase"),
    ("Python me dictionary sort kaise karte hain?", "Python dictionary ko sort kaise karein?", True, "hi", "paraphrase"),
    ("Mera laptop battery jaldi khatam kyun hota hai?", "Laptop ki battery jaldi kyu khatam hoti hai?", True, "hi", "paraphrase"),
    ("Windows me shortcut kaise banate hain?", "Windows me shortcut banane ka tarika kya hai?", True, "hi", "paraphrase"),
    ("Python me output kaise print karte hain?", "Python me print kaise karte hain?", True, "hi", "paraphrase"),
    ("Data science ke liye kya padhna chahiye?", "Data science ke liye kya seekhna chahiye?", True, "hi", "paraphrase"),
    ("Semantic cache kya hota hai?", "Semantic cache ka matlab kya hai?", True, "hi", "paraphrase"),

    # ---- 10 mixed English/Hinglish paraphrases ----
    ("Explain what a semantic cache is in simple terms.", "Semantic cache ko simple words me samjhao.", True, "mix", "paraphrase"),
    ("How does a semantic cache reduce cost?", "Semantic cache se cost kaise kam hoti hai?", True, "mix", "paraphrase"),
    ("What is the accuracy of a semantic cache?", "Semantic cache ki accuracy kitni hoti hai?", True, "mix", "paraphrase"),
    ("How do embeddings help caching?", "Embeddings caching me kaise help karte hain?", True, "mix", "paraphrase"),
    ("What happens on a cache hit?", "Cache hit hone par kya hota hai?", True, "mix", "paraphrase"),
    ("Why does temperature change the answer?", "Temperature badalne se answer kaise badal jaata hai?", True, "mix", "paraphrase"),
    ("What is a vector database?", "Vector database kya hota hai?", True, "mix", "paraphrase"),
    ("How do I measure cache quality?", "Cache ki quality kaise naapte hain?", True, "mix", "paraphrase"),
    ("What is a false hit in a cache?", "Cache me false hit kya hota hai?", True, "mix", "paraphrase"),
    ("How large should a cache be?", "Cache kitna bada hona chahiye?", True, "mix", "paraphrase"),

    # ---- 12 negatives: different numbers, so the answer must be different ----
    ("What is 12 + 30?", "What is 12 + 40?", False, "en", "numbers"),
    ("How many days are in March?", "How many days are in April?", False, "en", "numbers"),
    ("What is 15 x 4?", "What is 15 x 3?", False, "en", "numbers"),
    ("Convert 5 km to metres.", "Convert 8 km to metres.", False, "en", "numbers"),
    ("Python me 3 numbers ka sum kaise karein?", "Python me 4 numbers ka sum kaise karein?", False, "hi", "numbers"),
    ("What is the square root of 144?", "What is the square root of 169?", False, "en", "numbers"),
    ("How many players are in a football team?", "How many players are in a cricket team?", False, "en", "numbers"),
    ("What is 20% of 500?", "What is 20% of 800?", False, "en", "numbers"),
    ("What is 7 to the power 3?", "What is 7 to the power 4?", False, "en", "numbers"),
    ("What is 9 + 9?", "What is 9 + 19?", False, "en", "numbers"),
    ("How many minutes are in 2 hours?", "How many minutes are in 3 hours?", False, "en", "numbers"),
    ("Python me 100 tak loop chalao.", "Python me 200 tak loop chalao.", False, "hi", "numbers"),

    # ---- 8 negatives: opposite words ----
    ("Sort the list in ascending order.", "Sort the list in descending order.", False, "en", "opposite"),
    ("How do I increase CPU performance?", "How do I decrease CPU performance?", False, "en", "opposite"),
    ("Find the maximum value in the array.", "Find the minimum value in the array.", False, "en", "opposite"),
    ("How do I start a docker container?", "How do I stop a docker container?", False, "en", "opposite"),
    ("How do I enable Windows Firewall?", "How do I disable Windows Firewall?", False, "en", "opposite"),
    ("How do I add a column in SQL?", "How do I remove a column in SQL?", False, "en", "opposite"),
    ("Advantages of using a cache.", "Disadvantages of using a cache.", False, "en", "opposite"),
    ("Python me list ko ascending me sort kaise karein?", "Python me list ko descending me sort kaise karein?", False, "hi", "opposite"),

    # ---- 10 negatives: look similar but ask something else ----
    ("How do I open a file in Python?", "How do I delete a file in Python?", False, "en", "topic"),
    ("What is a list in Python?", "What is a set in Python?", False, "en", "topic"),
    ("How do I install Python on Windows?", "How do I uninstall Python on Windows?", False, "en", "topic"),
    ("What is an abstract class?", "What is an interface?", False, "en", "topic"),
    ("Explain supervised learning.", "Explain unsupervised learning.", False, "en", "topic"),
    ("What is a stack data structure?", "What is a queue data structure?", False, "en", "topic"),
    ("Mujhe Python sikhna hai.", "Mujhe Java sikhna hai.", False, "hi", "topic"),
    ("What is HTTP error 404?", "What is HTTP error 500?", False, "en", "topic"),
    ("How do I push code to GitHub?", "How do I pull code from GitHub?", False, "en", "topic"),
    ("What is a function argument?", "What is a function return value?", False, "en", "topic"),
]

MODES = ("no cache", "exact cache", "semantic cache")

_embeddings = {}


def vector(text):
    """Embedding of a question, remembered so we ask Ollama only once per text."""
    if text not in _embeddings:
        _embeddings[text] = ollama.embed(text)
    return _embeddings[text]


def simple(text):
    """Lowercase, no punctuation, single spaces: what an exact cache compares."""
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def start_fresh():
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP, exist_ok=True)
    cache.DB_PATH = os.path.join(TMP, "semcache.db")


def candidates(question):
    """The saved answers near this question, with their similarity."""
    current = cache.settings()
    result = cache.answers().query(
        query_embeddings=[vector(question)], n_results=5,
        where={"$and": [{"created": {"$gt": time.time() - current["hours"] * 3600}},
                        {"version": ollama.PROMPT_VERSION}]})
    return [(1 - distance, data)
            for data, distance in zip(result["metadatas"][0], result["distances"][0])]


def hit_for(mode, question, first):
    """Did this mode reuse the first answer?"""
    if mode == "no cache":
        return False
    if mode == "exact cache":
        return simple(question) == simple(first)
    found = cache.find(vector(question), question, ollama.PROMPT_VERSION)
    return found is not None and found["question"] == first


def score(rows):
    """Precision, recall and false-hit rate from one row per pair."""
    positive = [r for r in rows if r["same"]]
    negative = [r for r in rows if not r["same"]]
    tp = sum(1 for r in positive if r["hit"])
    fn = len(positive) - tp
    fp = sum(1 for r in negative if r["hit"])
    tn = len(negative) - fp
    return {
        "positives": len(positive),
        "negatives": len(negative),
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "precision": round(tp / (tp + fp), 3) if tp + fp else 1.0,
        "recall": round(tp / (tp + fn), 3) if tp + fn else 0.0,
        "false_hit_rate": round(fp / (fp + tn), 3) if fp + tn else 0.0,
        "model_calls": len(positive) + len(negative) - tp - fp,
    }


def svg_bars(path, title, labels, series, top=100):
    """A plain bar chart, grouped by label. No extra library needed."""
    width, height, pad = 680, 340, 60
    plot_h = height - pad - 40
    group_w = (width - pad - 20) / len(labels)
    bar_w = group_w / (len(series) + 1)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
             'font-family="Segoe UI, Arial" font-size="12">' % (width, height),
             '<text x="%d" y="24" font-size="15" font-weight="600">%s</text>' % (pad, title)]
    for i in range(5):
        y = pad + plot_h - plot_h * i / 4
        parts.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#e3e6ea"/>'
                     % (pad, y, width - 20, y))
        parts.append('<text x="%d" y="%.1f" text-anchor="end" fill="#7a8290">%d%%</text>'
                     % (pad - 8, y + 4, top * i / 4))
    for g, label in enumerate(labels):
        x0 = pad + g * group_w
        parts.append('<text x="%.1f" y="%d" text-anchor="middle" fill="#333">%s</text>'
                     % (x0 + group_w / 2, height - 14, label))
        for s, (name, color, values) in enumerate(series):
            value = values[g]
            h = plot_h * value / top
            x = x0 + bar_w * (s + 0.5)
            parts.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="%s" rx="3"/>'
                         % (x, pad + plot_h - h, bar_w * 0.9, h, color))
            parts.append('<text x="%.1f" y="%.1f" text-anchor="middle" fill="#333">%.0f%%</text>'
                         % (x + bar_w * 0.45, pad + plot_h - h - 6, value))
    for s, (name, color, _) in enumerate(series):
        x = pad + 12 + s * 150
        parts.append('<rect x="%d" y="%d" width="12" height="12" fill="%s" rx="2"/>' % (x, height - 40, color))
        parts.append('<text x="%d" y="%d" fill="#333">%s</text>' % (x + 18, height - 30, name))
    parts.append("</svg>")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def main():
    start_fresh()
    print("Indexing %d question pairs..." % len(PAIRS))
    rows = {mode: [] for mode in MODES}

    # Index phase: the first question of every pair is answered and saved once.
    saved = []
    for first, _, _, _, _ in PAIRS:
        cache.save(first, vector(first), "answer for: " + first, 40, ollama.PROMPT_VERSION)
        saved.append(first)

    # Query phase: the second question arrives, all three modes are checked.
    near = {}
    for first, second, same, lang, kind in PAIRS:
        for mode in MODES:
            rows[mode].append({"question": second, "pair_with": first, "same": same,
                               "lang": lang, "kind": kind, "hit": hit_for(mode, second, first)})
        near[second] = candidates(second)
        print("  checked: %s" % second[:60])

    results = {"pairs": len(PAIRS), "prompt_version": ollama.PROMPT_VERSION, "modes": {}}
    for mode in MODES:
        results["modes"][mode] = score(rows[mode])

    # Recall of the semantic cache per language, and per pair kind.
    by_lang, by_kind = {}, {}
    for lang in ("en", "hi", "mix"):
        by_lang[lang] = score([r for r in rows["semantic cache"] if r["lang"] == lang])
    for kind in ("repeat", "paraphrase", "numbers", "opposite", "topic"):
        by_kind[kind] = score([r for r in rows["semantic cache"] if r["kind"] == kind])
    results["semantic_by_language"] = by_lang
    results["semantic_by_kind"] = by_kind

    # What a lower or higher similarity limit would do (the guards stay the same).
    thresholds = [0.75, 0.80, 0.85, 0.90, 0.95]
    sweep = {}
    for t in thresholds:
        sweep[str(t)] = {}
        for name in ("all", "en", "hi", "mix"):
            picked = []
            for first, second, same, lang, kind in PAIRS:
                if name != "all" and lang != name:
                    continue
                found = None
                for similarity, data in near[second]:
                    if similarity < t:
                        break
                    if cache.numbers(second) != cache.numbers(data["question"]):
                        continue  # same guards as cache.find()
                    if cache.are_opposite(second, data["question"]):
                        continue
                    found = data
                    break
                if same:
                    correct = found is not None and found["question"] == first
                    picked.append({"same": True, "hit": correct})
                    if found is not None and not correct:
                        picked.append({"same": False, "hit": True})  # wrong answer served
                else:
                    picked.append({"same": False, "hit": found is not None})
            sweep[str(t)][name] = score(picked)
    results["threshold_sweep"] = sweep

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Graphs
    names = [m.title() for m in MODES]
    svg_bars(os.path.join(GRAPHS, "cache_modes.svg"), "Cache modes on 102 pairs", names,
             [("Precision", "#2563eb", [results["modes"][m]["precision"] * 100 for m in MODES]),
              ("Recall", "#16a34a", [results["modes"][m]["recall"] * 100 for m in MODES]),
              ("False hits", "#dc2626", [results["modes"][m]["false_hit_rate"] * 100 for m in MODES])])
    semantic = results["semantic_by_language"]
    svg_bars(os.path.join(GRAPHS, "language.svg"), "Semantic cache by language (Hinglish study)",
             ["English", "Hinglish", "Mixed"],
             [("Recall", "#16a34a", [semantic[k]["recall"] * 100 for k in ("en", "hi", "mix")]),
              ("False hits", "#dc2626", [semantic[k]["false_hit_rate"] * 100 for k in ("en", "hi", "mix")])])
    svg_bars(os.path.join(GRAPHS, "threshold.svg"), "Recall at different similarity limits",
             [str(t) for t in thresholds],
             [("English", "#2563eb", [sweep[str(t)]["en"]["recall"] * 100 for t in thresholds]),
              ("Hinglish", "#16a34a", [sweep[str(t)]["hi"]["recall"] * 100 for t in thresholds])])
    kinds = ["repeat", "paraphrase", "numbers", "opposite", "topic"]
    svg_bars(os.path.join(GRAPHS, "kinds.svg"), "Semantic cache by pair kind",
             ["Repeat", "Paraphrase", "Numbers", "Opposite", "Topic"],
             [("Hit rate", "#2563eb", [by_kind[k]["recall"] * 100 for k in kinds])])

    lines = ["# Cache accuracy results", "",
             "Prompt version checked: `%s`" % ollama.PROMPT_VERSION, "",
             "| Mode | Precision | Recall | False hit rate | Model calls |",
             "|---|---|---|---|---|"]
    for mode in MODES:
        r = results["modes"][mode]
        lines.append("| %s | %.0f%% | %.0f%% | %.0f%% | %d |"
                     % (mode.title(), r["precision"] * 100, r["recall"] * 100,
                        r["false_hit_rate"] * 100, r["model_calls"]))
    lines += ["", "| Language | Pairs | Recall | False hit rate |", "|---|---|---|---|"]
    for lang, name in (("en", "English"), ("hi", "Hinglish"), ("mix", "Mixed")):
        r = semantic[lang]
        lines.append("| %s | %d | %.0f%% | %.0f%% |"
                     % (name, r["positives"] + r["negatives"], r["recall"] * 100,
                        r["false_hit_rate"] * 100))
    with open(os.path.join(OUT, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    shutil.rmtree(TMP, ignore_errors=True)
    print("\n" + "\n".join(lines))
    print("\nWrote docs/results.json, docs/results.md and docs/graphs/*.svg")


if __name__ == "__main__":
    main()
