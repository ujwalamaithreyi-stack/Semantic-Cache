"""Measure hit rate, wrong hits and missed savings at different thresholds.

Runs on its own (no Redis needed): it uses the same embedding model and the
same cosine similarity that Redis vector search uses.
Run:  python evaluate.py
"""
import numpy as np
from sentence_transformers import SentenceTransformer

seeds = {
    "ll": "What is a linked list?",
    "dll": "What is a doubly linked list?",
    "bst": "What is a binary search tree?",
    "redis": "What is Redis?",
    "ttl": "What is TTL in Redis?",
    "rec": "What is recursion?",
    "http": "What is HTTP?",
}

# (new question, which saved question it SHOULD match, or None if it should miss)
tests = [
    ("Explain linked lists", "ll"),
    ("Can you tell me what a linked list is?", "ll"),
    ("Define a doubly linked list", "dll"),
    ("Explain doubly linked lists", "dll"),
    ("What is a circular linked list?", None),
    ("Explain binary search trees", "bst"),
    ("What does Redis do?", "redis"),
    ("What is time to live in Redis?", "ttl"),
    ("Explain recursion simply", "rec"),
    ("What is HTTPS?", None),
    ("What is a skip list?", None),
    ("Explain hash tables", None),
    ("How do I cook rice?", None),
]

model = SentenceTransformer("all-MiniLM-L6-v2")
ids = list(seeds)
seed_vecs = model.encode([seeds[k] for k in ids], normalize_embeddings=True)

rows = []
for question, expected in tests:
    vec = model.encode(question, normalize_embeddings=True)
    sims = seed_vecs @ vec
    best = int(np.argmax(sims))
    rows.append((question, expected, ids[best], float(sims[best])))

for question, expected, got, sim in rows:
    print(f"{sim:.2f}  nearest={got:<6} should={str(expected):<6} | {question}")

print("\nthreshold  hit-rate  wrong-hits  missed-savings")
for t in [0.6, 0.7, 0.8, 0.85, 0.9, 0.95]:
    hits = [x for x in rows if x[3] >= t]
    wrong = [x for x in hits if x[1] != x[2]]
    missed = [x for x in rows if x[3] < t and x[1] is not None]
    print(f"{t:<10} {len(hits) / len(rows):>7.0%} {len(wrong):>10} {len(missed):>14}")
