"""Semantic cache for LLM answers, built on Redis.

Request flow for POST /ask:
  1. Rate limit the user (fixed window counter in Redis).
  2. Exact-match cache: same question (after tidying) -> instant answer.
  3. Semantic cache: nearest saved question by meaning (vector search);
     reuse its answer if similarity >= SIM_THRESHOLD.
  4. Otherwise call the LLM, then save the answer for next time.
"""
import hashlib
import os
import time
import uuid

import numpy as np
import redis
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from redis.commands.search.query import Query
from sentence_transformers import SentenceTransformer

# ---- Configuration (set these as environment variables, never in code) ----
REDIS_HOST = os.environ["REDIS_HOST"]
REDIS_PORT = int(os.environ.get("REDIS_PORT", "6379"))
REDIS_PASSWORD = os.environ.get("REDIS_PASSWORD")
SIM_THRESHOLD = float(os.environ.get("SIM_THRESHOLD", "0.90"))
CACHE_TTL = int(os.environ.get("CACHE_TTL", "3600"))   # seconds an answer is kept
RATE_LIMIT = int(os.environ.get("RATE_LIMIT", "5"))    # requests per window
RATE_WINDOW = 60                                       # seconds
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")

INDEX = "idx:semcache"
DIM = 384  # size of the embedding the model produces

r = redis.Redis(
    host=REDIS_HOST,
    port=REDIS_PORT,
    username="default" if REDIS_PASSWORD else None,
    password=REDIS_PASSWORD,
)
model = SentenceTransformer("all-MiniLM-L6-v2")
app = FastAPI(title="Semantic cache for LLM answers")


def txt(x):
    return x.decode() if isinstance(x, bytes) else x


def ensure_index():
    """Create the vector search index if it does not exist yet."""
    try:
        r.ft(INDEX).info()
    except redis.ResponseError:
        r.execute_command(
            "FT.CREATE", INDEX, "ON", "HASH", "PREFIX", "1", "sem:",
            "SCHEMA", "embedding", "VECTOR", "FLAT", "6",
            "TYPE", "FLOAT32", "DIM", str(DIM), "DISTANCE_METRIC", "COSINE",
        )


ensure_index()


def normalize(question: str) -> str:
    return " ".join(question.lower().split())


def allowed(user: str) -> bool:
    """Fixed-window rate limit: RATE_LIMIT requests per RATE_WINDOW seconds."""
    key = "rate:" + user
    pipe = r.pipeline()
    pipe.incr(key)
    pipe.expire(key, RATE_WINDOW, nx=True)  # start the timer only once
    count, _ = pipe.execute()
    return count <= RATE_LIMIT


def nearest(vec: bytes):
    """Return the closest saved question (with similarity) or None."""
    query = (
        Query("*=>[KNN 1 @embedding $vec AS dist]")
        .sort_by("dist")
        .return_fields("question", "answer", "dist")
        .dialect(2)
    )
    res = r.ft(INDEX).search(query, query_params={"vec": vec})
    if res.total == 0 or not res.docs:
        return None
    d = res.docs[0]
    return {
        "similarity": 1 - float(txt(d.dist)),
        "question": txt(d.question),
        "answer": txt(d.answer),
    }


def call_llm(question: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:  # demo mode so the project runs without a key
        time.sleep(2)
        return f"[demo answer: no GEMINI_API_KEY set] You asked: {question}"
    from google import genai

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model=GEMINI_MODEL, contents=question)
    if not response.text:
        raise RuntimeError("LLM returned no text")
    return response.text


def bump(field: str, amount: int = 1):
    r.hincrby("stats", field, amount)


class AskRequest(BaseModel):
    user: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=500)


def reply(source, similarity, answer, matched_question, start):
    return {
        "source": source,  # exact | semantic | llm
        "similarity": round(similarity, 3),
        "matched_question": matched_question,
        "answer": answer,
        "latency_ms": round((time.time() - start) * 1000),
    }


@app.get("/")
def home():
    return {"message": "POST /ask to ask a question, GET /stats for numbers, /docs to try it."}


@app.post("/ask")
def ask(req: AskRequest):
    start = time.time()
    if not allowed(req.user):
        bump("rate_limited")
        raise HTTPException(status_code=429, detail="Too many requests. Try again in a minute.")

    norm = normalize(req.question)
    exact_key = "exact:" + hashlib.sha256(norm.encode()).hexdigest()

    cached = r.get(exact_key)
    if cached:
        bump("exact_hits")
        return reply("exact", 1.0, txt(cached), req.question, start)

    vec = model.encode(norm).astype(np.float32).tobytes()
    match = nearest(vec)
    if match and match["similarity"] >= SIM_THRESHOLD:
        bump("semantic_hits")
        return reply("semantic", match["similarity"], match["answer"], match["question"], start)

    llm_start = time.time()
    try:
        answer = call_llm(req.question)
    except Exception as exc:  # never cache a failure
        print("LLM error:", repr(exc))
        raise HTTPException(status_code=502, detail="The AI call failed. Nothing was cached.")
    llm_ms = round((time.time() - llm_start) * 1000)

    pipe = r.pipeline()
    pipe.set(exact_key, answer, ex=CACHE_TTL)
    sem_key = "sem:" + uuid.uuid4().hex
    pipe.hset(sem_key, mapping={"question": req.question, "answer": answer, "embedding": vec})
    pipe.expire(sem_key, CACHE_TTL)
    pipe.execute()

    bump("misses")
    bump("llm_calls")
    bump("llm_ms_total", llm_ms)
    return reply("llm", 0.0, answer, None, start)


@app.get("/stats")
def stats():
    raw = {txt(k): int(v) for k, v in r.hgetall("stats").items()}
    exact = raw.get("exact_hits", 0)
    semantic = raw.get("semantic_hits", 0)
    misses = raw.get("misses", 0)
    llm_calls = raw.get("llm_calls", 0)
    total = exact + semantic + misses
    hits = exact + semantic
    avg_llm_ms = raw.get("llm_ms_total", 0) / llm_calls if llm_calls else 0
    return {
        "total_questions": total,
        "exact_hits": exact,
        "semantic_hits": semantic,
        "misses": misses,
        "rate_limited": raw.get("rate_limited", 0),
        "hit_rate": round(hits / total, 3) if total else 0,
        "avg_llm_ms": round(avg_llm_ms),
        "estimated_llm_calls_saved": hits,
        "estimated_seconds_saved": round(hits * avg_llm_ms / 1000, 1),
        "note": "Savings are estimates: hits x average LLM time. Wrong hits cannot be seen live; see evaluate.py.",
    }
