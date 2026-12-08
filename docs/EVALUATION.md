# Semantic Cache — Accuracy Evaluation

Ye report batati hai ki is project ka semantic cache kitna sahi hai: 102 sawaal-jodi par
**precision, recall aur false hits** napa gaya hai, teen modes (no cache / exact cache /
semantic cache) compare kiye gaye hain, aur ek chhoti research study hai — **Hinglish
sawaalon par semantic cache kitna sahi hai?**

Sab kuch `backend/evaluate.py` se banta hai. Aap khud chala sakte ho:

```bash
python -m backend.evaluate
```

Script ek alag (throw-away) database use karta hai, aapka asli `data/semcache.db` safe rehta hai.
Output: `docs/results.json`, `docs/results.md` aur `docs/graphs/*.svg`.

---

## 1. Architecture (kaise kaam karta hai)

```mermaid
flowchart LR
    U[User ka sawaal<br/>browser] -->|POST /ask| A[FastAPI backend]
    A --> M{Cache check<br/>karna chahiye?}
    M -->|follow-up / image /<br/>time-wala sawaal| L[Ollama LLM]
    M -->|normal sawaal| E[Embedding<br/>nomic-embed-text]
    E --> V[(ChromaDB<br/>saved answers)]
    V -->|similarity >= 0.90<br/>aur rules version same<br/>aur numbers/opposite match| H[Hit: answer wapas<br/>0 model calls]
    V -->|koi match nahi| L
    L -->|stream tokens| A
    A -->|naya answer hi save| V
    A -->|answer + badge| U
```

Plain-text version (agar Mermaid render na ho):

```
User question
     |
     v
FastAPI /ask  ---> cache allowed? --no--> Ollama (qwen3.5:4b) ---> answer
     |                    |
     |                   yes
     v                    v
    embed  -----------> ChromaDB search (cosine, top 5)
                          |
              similar >= 0.90 ? AND same rules version ? AND same numbers ? AND not opposite ?
                          |                                   |
                        yes                                 no
                          |                                   |
                    cache hit (0 LLM calls)            Ollama ---> answer ---> save in cache
```

Do safety checks jo galat answer rokte hain:

1. **Numbers check** — "12 + 30" aur "12 + 40" alag hain, similarity high hone par bhi reuse nahi hota.
2. **Opposites check** — ascending/descending, increase/decrease, max/min, start/stop jaisi jodiyan kabhi reuse nahi hoti.
3. **Rules version** — `PROMPT_VERSION` (RULES ka hash) badalne par purane style ke answers reuse nahi hote.

---

## 2. Benchmark setup (102 jodiyan)

| Pair kind | Count | Matlab | Cache ko kya karna chahiye |
|---|---|---|---|
| repeat | 12 | bilkul same sawaal (case/space/punctuation alag) | reuse (hit) |
| paraphrase (English) | 25 | same matlab, alag shabd | reuse (hit) |
| paraphrase (Hinglish) | 25 | same matlab, alag Hinglish shabd | reuse (hit) |
| paraphrase (mixed) | 10 | ek English, ek Hinglish, same matlab | reuse (hit) |
| numbers | 12 | numbers alag | reuse NAHI |
| opposite | 8 | ulta matlab | reuse NAHI |
| topic | 10 | shabd milte hain, sawaal alag | reuse NAHI |

**Total:** 102 jodiyan → 72 aise jodi jahan hit hona chahiye (positives) + 30 jahan hit hona galat hai (negatives).

### Metrics (simple definition)

- **Precision** = jo bhi hit hua, usme se kitne sahi the. `TP / (TP + FP)`
- **Recall** = jin 72 par hit hona chahiye tha, unme se kitne hue. `TP / (TP + FN)`
- **False hit rate** = jin 30 par hit nahi hona chahiye tha, unme se kitne galti se hit ho gaye. `FP / (FP + TN)`
- **Model calls** = kitne sawaal LLM tak gaye (kam = zyada paisa/time bacha).

Har pair ke liye pehla sawaal cache me save kiya jaata hai, phir doosra sawaal poocha jaata hai.
Teeno modes ko **same sawaalon** par chalaya gaya, taaki comparison fair rahe.

---

## 3. Results: no cache vs exact cache vs semantic cache

![Cache modes on 102 pairs](graphs/cache_modes.svg)

| Mode | Precision | Recall | False hit rate | Model calls (out of 102) |
|---|---|---|---|---|
| No cache | 100% | 0% | 0% | 102 |
| Exact cache (text same) | 100% | 17% | 0% | 90 |
| **Semantic cache (isi project ka)** | **100%** | **50%** | **0%** | **66** |

### Iska matlab (simple shabdon me)

- **No cache** — har sawaal model ko jaata hai. 102 me se 102 model calls. Bilkul safe, par slow aur mehnga.
- **Exact cache** — sirf wahi sawaal hit karta hai jo bilkul same text ho. Yahan 12 repeat jodiyan hi hit hui → recall 17%, 90 model calls bache. Real users hamesha same text nahi likhte, isliye fayda kam.
- **Semantic cache** — matlab samajh kar hit karta hai. Recall 50% (36 hit), 66 model calls yaani **36 model calls bache (~35%)**, aur **ek bhi galat answer reuse nahi hua (false hit 0%)**.

Precision 100% hona sabse zaroori baat hai: cache kabhi bhi galat answer nahi deta.

### Pair kind ke hisaab se

![Semantic cache by pair kind](graphs/kinds.svg)

| Pair kind | Hit rate (recall) | False hit rate |
|---|---|---|
| repeat (same text) | 100% | 0% |
| paraphrase (same matlab, alag shabd) | 40% | 0% |
| numbers (alag numbers) | 0% | 0% |
| opposite (ulta matlab) | 0% | 0% |
| topic (alag sawaal) | 0% | 0% |

Neeche ki teen rows ka matlab: **guards kaam kar rahe hain** — numbers/opposite/topic wale 30 sawaalon me se ek bhi galti se cache se nahi aaya.

---

## 4. Research question: Hinglish sawaalon par semantic cache kitna sahi hai?

![Semantic cache by language](graphs/language.svg)

| Language | Pairs | Recall | False hit rate |
|---|---|---|---|
| English | 60 | 79% | 0% |
| Hinglish | 32 | 32% | 0% |
| Mixed (English ↔ Hinglish) | 10 | 0% | 0% |

### Finding

**Hinglish par semantic cache English se kam kaam karta hai — recall 79% vs 32%**, aur
English–Hinglish mix sawaalon par to 0% (matlab ek bhi cross-language hit nahi).

Reason simple hai: `nomic-embed-text` model English par train zyada hua hai. Do Hinglish
sawaal jo insaan ke liye ek hi baat hain ("Laptop slow kyun chalta hai?" / "Laptop dheere
kyun chal raha hota hai?") inka embedding itna door hota hai ki similarity 0.90 se neeche
reh jaati hai. Lekin **acchi baat ye hai ki galat hit bhi 0%** hai — model "pata nahi"
bolta hai (cache miss), galat answer nahi deta.

### Threshold ka kya role hai? (similarity limit sweep)

Same 102 jodiyon par, sirf similarity limit badal kar dekha (baaki guards same):

![Recall at different similarity limits](graphs/threshold.svg)

| Similarity limit | Overall recall | False hit rate | English recall | Hinglish recall |
|---|---|---|---|---|
| 0.75 | 79% | 54% | 100% | 82% |
| 0.80 | 74% | 49% | 100% | 68% |
| 0.85 | 68% | 24% | 100% | 54% |
| **0.90 (project default)** | **50%** | **0%** | **79%** | **32%** |
| 0.95 | 35% | 0% | 59% | 18% |

**Conclusion:** limit 0.90 theek chuna gaya hai. Hinglish ka recall badhane ke liye limit
ghataana kaam nahi karta — 0.85 par Hinglish recall 54% hota hai, par false hits 67% ho
jaate hain, yaani har 3 me se 2 baar galat answer. Isliye Hinglish ke liye sahi rasta
threshold nahi, **better multilingual embedding model** ya **query translation** hai.

### Aage kya kar sakte hain (future work)

1. Hinglish ke liye `bge-m3` ya `multilingual-e5` jaisa embedding model use karna (dono Ollama par available hain).
2. Hinglish sawaal ko pehle English me translate karke embed karna (extra step, par cross-language hits milenge).
3. Language-wise alag threshold (English 0.90, Hinglish 0.86) + false hit monitor — par upar ke data se ye risky hai, isliye pehle model change better hai.

---

## 5. Limitations (honest list)

- 102 jodiyan chhoti hai; college project ke liye kaafi hai, par research paper ke liye 500+ chahiye.
- Yahan **cache layer** napa gaya (embedding + similarity + guards), model ke answer ki quality nahi.
- "Model calls" 102 sawaalon par gine gaye; real traffic par number alag hoga (repeat rate par depend karta hai).
- Token/dollar saving simulate kiya gaya hai (har saved answer 40 tokens), real usage se thoda alag ho sakta hai.
- Benchmark ek hi embedding model (`nomic-embed-text`) par chala hai.

---

## 6. Files

| File | Kaam |
|---|---|
| `backend/evaluate.py` | 102 pair benchmark, 3 modes, threshold sweep, graphs |
| `docs/results.json` | poore numbers (machine-readable) |
| `docs/results.md` | chhoti summary table |
| `docs/graphs/cache_modes.svg` | 3 modes ka comparison |
| `docs/graphs/language.svg` | English vs Hinglish vs mixed |
| `docs/graphs/kinds.svg` | pair kind ke hisaab se hit rate |
| `docs/graphs/threshold.svg` | similarity limit sweep |
