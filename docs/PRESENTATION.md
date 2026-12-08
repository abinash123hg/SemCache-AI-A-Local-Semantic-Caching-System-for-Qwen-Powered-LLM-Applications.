# SemCache AI — Presentation content (15 slides, verified)

Every number below comes from `backend/evaluate.py` / `docs/results.json` and from
`backend/cache.py`, `backend/ollama.py`, `backend/main.py`. Every reference was
checked against ACL Anthology / arXiv / PVLDB.

Footer on each slide: `SemCache AI · Group 10 · CUML1025`

---

## 1 · Title
**SemCache AI**
A Local Semantic Caching System for Qwen-Powered LLM Applications

Group 10 · CUML1025 – Data Analytics and Machine Learning, Semester VI
Dept. of Computer Science & Engineering, School of Engineering and Technology,
CUTM, Bhubaneswar, Odisha

## 2 · Team Members
| No. | Member | Role & contribution |
|---|---|---|
| 01 | Abinash Swain | Project lead · system design & implementation |
| 02 | Member 2 | Backend (FastAPI) & cache logic |
| 03 | Member 3 | Embedding pipeline & evaluation |
| 04 | Member 4 | Frontend / UI & benchmarking |
| 05 | Member 5 | Documentation & testing |

Course: CUML1025 – Data Analytics and Machine Learning, Semester VI.

## 3 · Presentation Outline
| No. | Section | Slide |
|---|---|---|
| 01 | Problem and objectives | 04 |
| 02 | Dataset | 05 |
| 03 | Methodology | 06 |
| 04 | System architecture (diagram) | 07 |
| 05 | Cache hit or miss, in simple words | 08 |
| 06 | System workflow | 09 |
| 07 | Approach | 10 |
| 08 | Literature survey | 11 |
| 09 | Research gap | 12 |
| 10 | Results and analysis | 13 |
| 11 | Discussion and limitations | 14 |
| 12 | References | 15 |

## 4 · Problem and Objectives
**Problem.** Repeated or paraphrased questions to a local LLM cost the same
compute every time: an exact-match cache stores text, not meaning, so a reworded
question always misses. Cloud semantic caches send private questions outside the
machine, and lowering the threshold brings wrong-answer hits.

**Objectives**
1. Fully local semantic cache for Qwen served by Ollama (`qwen3.5:4b`).
2. Cosine matching on `nomic-embed-text` vectors with τ = 0.90.
3. Safety guards: different numbers, opposite words, time-dependent and
   follow-up questions never reuse an answer.
4. Measure precision, recall and false hits on a 102-pair labelled set.

## 5 · Dataset and Runtime Models
| Item | Value | Purpose |
|---|---|---|
| Labelled pairs | 102 | 72 should-hit · 30 should-not-hit |
| `qwen3.5:4b` | Ollama, local | answers on a miss |
| `nomic-embed-text` | Ollama, local | 768-d embeddings |
| `data/chroma/` | ChromaDB | saved answers + vectors |
| `data/semcache.db` | SQLite | call log, chats, settings |

Positives 72: repeat 12, paraphrase 60 (25 English, 25 Hinglish, 10 mixed).
Negatives 30: different numbers 12, opposite meaning 8, same topic 10.

## 6 · Methodology
1. **Normalise** — trim, collapse spaces, keep the numbers in the question.
2. **Embed** — `nomic-embed-text` returns one 768-d vector.
3. **Retrieve** — ChromaDB cosine search returns the 5 nearest saved questions,
   filtered by prompt version so answers written under older rules are not reused.
4. **Decide** — accept the nearest only if similarity ≥ τ (0.90) and no guard
   fires (numbers, opposites, time words, follow-up, version mismatch).
5. **Store** — on a miss Qwen answers, then question + answer + vector + version
   are saved; answers older than 24 h or beyond the newest 5000 are dropped.

## 7 · System Architecture (diagram)
Drawn as boxes and arrows on the slide (same idea as the architecture sheet):

```
Frontend (HTML + JS, one browser page)
      ⇅  question / answer
Backend — FastAPI :8000  (/chat · /stop · /chats · /answers ·
                          /settings · /stats · /wrong · /evaluation)
      ⇅  ask / reply                         ⇅ cosine search   ⇅ read / write
Local models via Ollama             ChromaDB                SQLite
qwen3.5:4b, nomic-embed-text        answers + vectors       chats, logs, settings
```

- **Hit:** similarity ≥ 0.90 and no guard fired → saved answer, no model call.
- **Miss:** `qwen3.5:4b` writes a fresh answer, then question + answer + vector
  are saved together.

There is no exact-match table in this project: every lookup is one cosine search
in ChromaDB with the τ = 0.90 setting, a 24-hour window and the current rule
version. SQLite only holds chats, the call log and the settings.

## 8 · Cache Hit or Miss — in Simple Words
**The cache answers (hit)**
- The question is cleaned and turned into one 768-number vector.
- ChromaDB returns the 5 saved questions closest in meaning.
- Reuse only if similarity ≥ 0.90 **and** no guard fires.
- Guards: numbers differ, opposite words (max/min), today/latest, follow-up
  ("it", "isliye"), old rule version.
- The answer appears at once; the badge shows the score.

**The model answers (miss)**
- `qwen3.5:4b` writes the answer; it streams to the screen and Stop works.
- Question, answer, vector and rule version are saved together.
- Answers older than 24 h or beyond the newest 5000 are dropped.
- On 102 pairs: 66 model calls instead of 102 (−35%), precision 100%, recall 50%.
- At τ = 0.80–0.85 precision is 83–86%: more hits, more wrong ones.

## 9 · System Workflow
1. **Input** — question, optional image, chat history.
2. **Normalise + embed** — one vector per question.
3. **Search** — ChromaDB top-5, cosine, current rule version only.
4. **Guards + τ** — serve the saved answer or stream a fresh one from qwen3.5:4b.
5. **Output** — answer, hit/miss badge, similarity, timings; streaming can be
   stopped; a wrong hit is removed through user feedback.

Rules in `backend/cache.py`: τ = 0.90 · expiry 24 h · newest 5000 answers ·
prompt version `082fd6db`.
Endpoints: `/chat`, `/stop`, `/chats`, `/answers`, `/settings`, `/stats`,
`/wrong`, `/clear`, `/evaluation`, `/graph/{name}`.

## 10 · Approach
- Pipeline: normalise → embed → cosine top-5 → guards + τ → serve or call Qwen → save.
- Storage split: vectors in ChromaDB (HNSW, cosine), logs/chats/settings in SQLite.
- Safety first: a miss costs one LLM call, a wrong hit answers another question.
- UI: streaming with Stop, code box with Copy, image input, chat history, and
  Analytics / Cache Explorer / Benchmark / Settings tabs.
- Evaluation: `backend/evaluate.py` replays 102 pairs in three modes and sweeps
  τ 0.75–0.95 on embeddings only, so it measures the cache, not the writing.
- Validation: `py_compile` + `node --check`, endpoint smoke tests, manual check of
  every false-hit case.

## 11 · Literature Survey
| Paper | Year | Contribution / use here |
|---|---|---|
| Bang & Feng, GPTCache (NLP-OSS, ACL) | 2023 | Open-source semantic cache; exact + semantic cascade |
| SCALM (arXiv:2406.00025) | 2024 | Cache-entry analysis; +63% hit ratio vs GPTCache |
| Gill et al., MeanCache (arXiv:2403.02694) | 2024 | +17% F-score, +20% precision in hit/miss decisions |
| Schroeder et al., vCache (arXiv:2502.03771, ICLR 2026) | 2025 | Learned per-prompt threshold; up to 12.5× more hits |
| Yan et al., ContextCache (PVLDB 18(12)) | 2025 | +10.9% precision, +14.8% recall vs GPTCache |
| Liu et al. (arXiv:2508.07675) | 2025 | Mismatch-cost framing and adaptive eviction |

## 12 · Research Gap
**Existing work** — most systems target cloud APIs and large vector services;
static thresholds give no error guarantee (the failure vCache and MeanCache
document); little published evaluation of local 4B-class models on look-alike
questions (different numbers, opposite wording, Hinglish).

**Contribution** — fully local stack (Ollama + ChromaDB + SQLite, zero external
calls); cheap rule guards on top of the cosine threshold; a public 102-pair
benchmark with a τ sweep; measured −35% LLM calls with 0 false hits at τ = 0.90.

## 13 · Results and Analysis
| Mode | Precision | Recall | False hits | LLM calls |
|---|---|---|---|---|
| No cache | 100% | 0% | 0% | 102 |
| Exact cache | 100% | 17% | 0% | 90 |
| Semantic cache | 100% | 50% | 0% | 66 |

Threshold sweep (precision / recall / false-hit rate):
0.75 → 70/79/54 · 0.80 → 83/74/49 · 0.85 → 86/68/24 · 0.90 → 100/50/0 ·
0.95 → 100/35/0.

So precision sits in the **83–86% band at τ = 0.80–0.85** (≈84% near τ ≈ 0.82),
and reaches 100% only at the default 0.90 where recall halves.

Recall by kind: repeat 100%, paraphrase 40%; numbers/opposite/topic correctly
refused. Recall by language: English 79%, Hinglish 32%, mixed 0%.

## 14 · Discussion and Limitations
**Supported** — the semantic layer reuses paraphrases an exact cache misses
(17% → 50%); guards keep false hits at 0 even with a lower τ; expiry, eviction and
the version filter keep the store fresh; fully local, no API cost.

**Limitations** — recall is sacrificed for safety (36 of 72 positives still
miss); only 102 English/Hinglish pairs, no domain shift or long multi-turn test;
`nomic-embed-text` cannot separate very close look-alikes (mixed-language recall
0%). Future work: adaptive thresholds (vCache style), stronger embeddings,
conversation-scoped caching, larger multi-domain set.

## 15 · References
1. Fu Bang, Di Feng. *GPTCache: An Open-Source Semantic Cache for LLM
   Applications.* NLP-OSS 2023, ACL, pp. 212–218. DOI 10.18653/v1/2023.nlposs-1.24
2. Xutong Liu et al. *Semantic Caching for Low-Cost LLM Serving.*
   arXiv:2508.07675, 2025.
3. Waris Gill et al. *MeanCache: User-Centric Semantic Caching for LLM Web
   Services.* arXiv:2403.02694, 2024.
4. L. G. Schroeder et al. *vCache: Verified Semantic Prompt Caching.*
   arXiv:2502.03771 (ICLR 2026).
5. Jianxin Yan et al. *ContextCache.* PVLDB 18(12):5391–5394, 2025.
   DOI 10.14778/3750601.3750679
6. *SCALM: Towards Semantic Caching for Automated Chat Services with LLMs.*
   arXiv:2406.00025, 2024.
7. Zach Nussbaum et al. *Nomic Embed.* TMLR 2025, arXiv:2402.01613.
8. Y. Malkov, D. Yashunin. *HNSW.* arXiv:1603.09320 (ChromaDB index); Ollama
   model library (`qwen3.5:4b`).
