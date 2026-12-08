"""End-to-end build + search with a fake embedder (no model download)."""
import re
import zlib

import numpy as np
import pytest

from devils_advocate import corpus, rag, verify

ENTRIES = [
    {"id": "a", "code": "Highways Act 1980", "number": "137", "title": "Penalty for wilful obstruction",
     "text": "If a person without lawful authority or excuse in any way wilfully obstructs the free passage along a highway he is guilty of an offence.",
     "extent": "E+W"},
    {"id": "b", "code": "Theft Act 1968", "number": "1", "title": "Basic definition of theft",
     "text": "A person is guilty of theft if he dishonestly appropriates property belonging to another.",
     "extent": ""},
    {"id": "c", "code": "Test Act 2000", "number": "5 [E+W]", "title": "Territory",
     "text": "This version applies in England and Wales only and concerns highway lighting.", "extent": "E+W"},
    {"id": "d", "code": "Test Act 2000", "number": "5 [S]", "title": "Territory",
     "text": "This version applies in Scotland only and concerns highway lighting.", "extent": "S"},
]


def fake_embed(texts):
    out = np.full((len(texts), 64), 1e-3, dtype=np.float32)
    for i, t in enumerate(texts):
        for w in re.findall(r"\w+", t.lower()):
            out[i, zlib.crc32(w.encode()) % 64] += 1
    return out / np.linalg.norm(out, axis=1, keepdims=True)


@pytest.fixture
def db(tmp_path, monkeypatch):
    for name, f in (("DB", "law.db"), ("VEC", "v.npy"), ("VEC_META", "m.json"), ("EMBED_CACHE", "c.pkl")):
        monkeypatch.setattr(rag, name, tmp_path / f)
    monkeypatch.setattr(rag, "embed_passages", fake_embed)
    monkeypatch.setattr(rag, "embed_query", lambda q: fake_embed([q])[0])
    rag._reset_cache()
    verify.reset()
    rag.build(ENTRIES)
    return tmp_path


def test_bm25_uses_stemming(db):
    ids = [r["id"] for r in rag.search("someone obstructs a highway", mode="bm25")]
    assert ids[0] == "a"           # 'obstructs' must match 'obstructs'/'obstruct' via porter


def test_england_filter(db):
    ids = [r["id"] for r in rag.search("highway lighting", mode="bm25")]
    assert "d" not in ids and "c" in ids
    all_ids = [r["id"] for r in rag.search("highway lighting", mode="bm25", england_only=False)]
    assert "d" in all_ids


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
def test_all_modes_find_theft(db, mode):
    assert rag.search("dishonestly appropriates property", mode=mode)[0]["id"] == "b"


def test_get_by_id_and_verify_roundtrip(db):
    assert rag.get_by_id("a")["number"] == "137"
    assert rag.get_by_id("nope") is None
    plea = "«wilfully obstructs the free passage along a highway» and «dishonestly appropriates property belonging to another»"
    r = verify.check(plea, ["a"])
    assert [x["verdict"] for x in r] == ["VERIFIED", "UNREAD"]


def test_validate_catches_duplicates():
    dup = ENTRIES[:1] + [dict(ENTRIES[0], id="z")]
    problems, _ = corpus.validate(dup)
    assert any("same code+number" in p for p in problems)
    assert corpus.validate(ENTRIES)[0] == []
