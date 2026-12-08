"""Retrieval over the statute database: BM25 (SQLite FTS5), vectors (numpy), or both (RRF)."""
import hashlib
import json
import pickle
import re
import sqlite3

import numpy as np

from . import config

DB = config.DB
VEC = config.VEC
VEC_META = config.VEC_META
EMBED_CACHE = config.EMBED_CACHE
EMB_MODEL = config.EMB_MODEL

STOPWORDS = set("""a an the of and or to in on at by for with from as is are was were be been it its this that
these those any all not no than then there their they he she his her who whom which what when where
into upon shall may can will would should under over about between against""".split())

_model = None
_cache: dict = {}


def _reset_cache() -> None:
    _cache.clear()


# ------------------------------------------------------------------ embeddings
def _get_model():
    global _model
    if _model is None:
        from fastembed import TextEmbedding  # downloads the model on first use
        _model = TextEmbedding(EMB_MODEL, cache_dir=str(config.CACHE_DIR / "fastembed"))
    return _model


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def embed_passages(texts: list[str], batch: int = 128) -> np.ndarray:
    """Texts -> unit vectors (dot product == cosine)."""
    m, out = _get_model(), []
    for i in range(0, len(texts), batch):
        out.append(np.array(list(m.embed(texts[i:i + batch])), dtype=np.float32))
        if len(texts) > batch:
            print(f"  embedded {min(i + batch, len(texts))}/{len(texts)}", flush=True)
    return _unit(np.concatenate(out))


def embed_query(q: str) -> np.ndarray:
    """BGE models are trained with a query instruction: fastembed's query_embed adds it."""
    return _unit(np.array(list(_get_model().query_embed([q])), dtype=np.float32))[0]


def embed_cached(texts: list[str]) -> np.ndarray:
    """Remember vectors on disk: only NEW texts are embedded."""
    cache = pickle.loads(EMBED_CACHE.read_bytes()) if EMBED_CACHE.exists() else {}
    keys = [hashlib.sha1((EMB_MODEL + t).encode()).hexdigest() for t in texts]
    todo = sorted({i for i, k in enumerate(keys) if k not in cache})
    if todo:
        print(f"Embedding {len(todo)} new chunks ({len(texts) - len(todo)} cached)...")
        for i, v in zip(todo, embed_passages([texts[i] for i in todo])):
            cache[keys[i]] = v
        EMBED_CACHE.write_bytes(pickle.dumps(cache))
    return np.stack([cache[k] for k in keys])


# ------------------------------------------------------------------ indexing
def chunk(text: str, max_words: int = 100) -> list[str]:
    """Split long provisions on sentence boundaries; short ones stay whole."""
    sentences = re.split(r"(?<=[.;:])\s+", text)
    chunks, cur, n = [], [], 0
    for s in sentences:
        w = len(s.split())
        if cur and n + w > max_words:
            chunks.append(" ".join(cur))
            cur, n = [], 0
        cur.append(s)
        n += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def in_england(extent: str) -> bool:
    """True if a provision applies in England (empty extent = whole UK)."""
    if not extent.strip():
        return True
    return "E" in set(re.split(r"[+,\s]+", extent.replace("N.I.", "NI")))


def build(entries: list[dict]) -> int:
    """(Re)build the keyword index AND the vector index."""
    DB.parent.mkdir(exist_ok=True)
    DB.unlink(missing_ok=True)
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE articles(
        id TEXT PRIMARY KEY, code TEXT, number TEXT, title TEXT, text TEXT,
        url TEXT, extent TEXT, england INTEGER)""")
    con.execute("""CREATE VIRTUAL TABLE fts USING fts5(
        id UNINDEXED, code, title, text, tokenize='porter unicode61 remove_diacritics 2')""")
    chunk_texts, chunk_ids = [], []
    for e in entries:
        extent = e.get("extent", "") or ""
        con.execute("INSERT INTO articles VALUES (?,?,?,?,?,?,?,?)",
                    (e["id"], e["code"], str(e["number"]), e["title"], e["text"],
                     e.get("url", ""), extent, int(in_england(extent))))
        con.execute("INSERT INTO fts VALUES (?,?,?,?)", (e["id"], e["code"], e["title"], e["text"]))
        for c in chunk(e["text"]):
            chunk_texts.append(f'{e["code"]} - {e["title"]}. {c}')
            chunk_ids.append(e["id"])
    con.commit()
    con.close()
    np.save(VEC, embed_cached(chunk_texts))
    VEC_META.write_text(json.dumps(chunk_ids))
    _reset_cache()
    return len(entries)


# ------------------------------------------------------------------ search
def _fts_query(q: str) -> str:
    words = re.findall(r"\w+", q)
    keep = [w for w in words if len(w) > 2 and w.lower() not in STOPWORDS] or words
    return " OR ".join(f'"{w}"' for w in keep)


def _bm25_ids(query: str, england_only: bool, n: int) -> list[str]:
    fq = _fts_query(query)
    if not fq:
        return []
    sql = f"""SELECT a.id FROM fts JOIN articles a ON a.id = fts.id
              WHERE fts MATCH ? {'AND a.england = 1' if england_only else ''}
              ORDER BY bm25(fts, 0.0, 1.0, 3.0, 1.0) LIMIT ?"""
    con = sqlite3.connect(DB)
    ids = [r[0] for r in con.execute(sql, (fq, n))]
    con.close()
    return ids


def _vectors():
    if "vec" not in _cache:
        _cache["vec"] = (np.load(VEC), json.loads(VEC_META.read_text()))
    return _cache["vec"]


def _england_map() -> dict:
    if "eng" not in _cache:
        con = sqlite3.connect(DB)
        _cache["eng"] = {i: bool(e) for i, e in con.execute("SELECT id, england FROM articles")}
        con.close()
    return _cache["eng"]


def _vector_ids(query: str, england_only: bool, n: int) -> list[str]:
    V, meta = _vectors()
    scores = V @ embed_query(query)
    best: dict[str, float] = {}
    for i, s in enumerate(scores):  # a provision scores as its best chunk
        if s > best.get(meta[i], -1.0):
            best[meta[i]] = float(s)
    ranked = sorted(best, key=best.get, reverse=True)
    if england_only:
        eng = _england_map()
        ranked = [a for a in ranked if eng.get(a)]
    return ranked[:n]


def _rrf(rankings: list[list[str]], c: int = 60) -> list[str]:
    """Reciprocal Rank Fusion: merge ranked lists without comparing raw scores."""
    score: dict[str, float] = {}
    for r in rankings:
        for pos, aid in enumerate(r):
            score[aid] = score.get(aid, 0.0) + 1.0 / (c + pos + 1)
    return sorted(score, key=score.get, reverse=True)


def search(query: str, k: int = 5, mode: str = "hybrid", england_only: bool = True) -> list[dict]:
    pool = max(k * 4, 20)
    if mode == "bm25":
        ids = _bm25_ids(query, england_only, pool)
    elif mode == "vector":
        ids = _vector_ids(query, england_only, pool)
    else:
        ids = _rrf([_bm25_ids(query, england_only, pool), _vector_ids(query, england_only, pool)])
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    out = []
    for aid in ids[:k]:
        r = con.execute("""SELECT id, code, number, title, extent, substr(text, 1, 200) AS preview
                           FROM articles WHERE id=?""", (aid,)).fetchone()
        out.append(dict(r))
    con.close()
    return out


def get_by_id(aid: str) -> dict | None:
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    row = con.execute("SELECT * FROM articles WHERE id=?", (str(aid).strip(),)).fetchone()
    con.close()
    return dict(row) if row else None
