# Semantic Cache for LLM Answers

A small API that sits in front of an LLM and reuses answers to questions that
**mean the same thing**, so repeated questions skip the slow, paid AI call.
Built with Python, FastAPI and Redis (vector search).

> "What is a linked list?" and "Explain linked lists" are different text but the
> same question. An ordinary cache misses the second one. This one catches it.

## How it works

Each request to `POST /ask` goes through four steps:

1. **Rate limit**: each user gets a few requests per minute (a counter in Redis that expires after 60 seconds).
2. **Exact-match cache**: if the same question (after lowercasing and trimming spaces) was answered recently, return the saved answer.
3. **Semantic cache**: turn the question into an embedding (a list of 384 numbers), find the closest saved question using Redis vector search, and reuse its answer if the cosine similarity is at least the threshold (0.90).
4. **LLM call**: if nothing matched, ask the LLM, then save the answer (with its embedding) for next time. Everything saved expires after an hour.

Failed LLM calls are never cached.

## Choosing the similarity threshold

The threshold decides what counts as "the same question". Too low and the cache
serves wrong answers; too high and it rarely hits. I measured it with
`evaluate.py` on 7 saved questions and 13 test questions, each labelled with the
answer it should (or should not) reuse.

| Threshold | Hit rate | Wrong hits | Missed savings |
|-----------|----------|------------|----------------|
| 0.60 | 69% | 2 | 1 |
| 0.70 | 62% | 1 | 1 |
| 0.80 | 54% | 0 | 1 |
| 0.85 | 54% | 0 | 1 |
| **0.90** | **54%** | **0** | **1** |
| 0.95 | 8% | 0 | 7 |

- **Wrong hit**: a saved answer reused for a question that needed a different one (for example "What is HTTPS?" getting the answer for "What is HTTP?").
- **Missed saving**: a question that should have reused an answer but did not.

I chose **0.90**: a wrong answer is worse than an extra LLM call, and near-misses
such as "What is a doubly linked list?" vs "What is a linked list?" score about 0.86.

## Limitations

- The test set is tiny (13 questions), so the table is a guide, not proof.
- The embedding model does not link abbreviations to full forms: "time to live in Redis" scored only 0.59 against "TTL in Redis".
- Wrong hits cannot be detected while the API is running, only in the labelled test.
- A fixed-window rate limiter allows short bursts at the edge of a window.
- Cached answers can go stale. They simply expire after `CACHE_TTL` seconds.
- `/stats` time saved is an estimate (hits x average LLM time).

## Run it

Needs a Redis database with the search capability (for example a free Redis Cloud
database) and Python 3.10+.

```bash
pip install -r requirements.txt

export REDIS_HOST="your-host.redis.io"
export REDIS_PORT="12345"
export REDIS_PASSWORD="your-password"
export GEMINI_API_KEY="optional"   # without it, the API runs in demo mode

uvicorn app:app --reload
```

Open `http://127.0.0.1:8000/docs` to try it, or:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"user": "demo", "question": "What is a linked list?"}'
```

Optional settings: `SIM_THRESHOLD` (default 0.90), `CACHE_TTL` (3600), `RATE_LIMIT` (5 per minute), `GEMINI_MODEL`.

Run the threshold experiment with `python evaluate.py`. Never commit your password: keep it in environment variables.

## Endpoints

| Endpoint | What it does |
|---|---|
| `POST /ask` | Answer a question. Says whether it came from the exact cache, the semantic cache or the LLM. |
| `GET /stats` | Hits, misses, hit rate and estimated time saved. |
| `GET /docs` | Interactive page to try the API. |

## Tech

Python, FastAPI, Redis (vector search with a FLAT index, cosine distance),
sentence-transformers (`all-MiniLM-L6-v2`), Google Gemini API.
