"""Show WHAT each search mode returns for a query (and the vector scores)."""
import json
import sys
from pathlib import Path

import numpy as np

import rag


def chunk_table():
    """Rebuild chunk -> (code, number, text) in the same order as rag.build()."""
    entries = []
    for p in sorted(Path("data").glob("corpus_*.json")):
        entries += json.loads(p.read_text(encoding="utf-8"))
    rows = []
    for e in entries:
        for c in rag.chunk(e["text"]):
            rows.append((e["code"], e["number"], f'{e["title"]}. {c}'))
    return rows


def show(query: str, n: int = 10):
    print(f"\n=== {query!r}")
    for mode in ("bm25", "hybrid"):
        print(f"\n-- {mode}")
        for i, r in enumerate(rag.search(query, k=n, mode=mode), 1):
            print(f"{i:2d}. {r['code']} {r['number']}  | {r['title'][:50]}")
    print("\n-- vector (best chunks, with cosine score)")
    V = np.load(rag.VEC)
    rows = chunk_table()
    assert len(rows) == len(V), "corpus files changed since the last ingest.py: rebuild first"
    scores = V @ rag.embed([query])[0]
    for i, idx in enumerate(np.argsort(-scores)[:n], 1):
        code, num, text = rows[idx]
        print(f"{i:2d}. {scores[idx]:.3f}  {code} {num}  | {text[:90]!r}")


if __name__ == "__main__":
    show(" ".join(sys.argv[1:]) or "wilfully obstructs the free passage along a highway")