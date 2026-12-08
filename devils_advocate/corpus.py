"""Validate data/corpus_*.json, then (re)build the search indexes.

    python -m devils_advocate.corpus
"""
import json
import re
import sys
from pathlib import Path

from . import config, rag

REQUIRED = ["id", "code", "number", "title", "text"]


def load_entries(corpus_dir: Path = config.DATA) -> list[dict]:
    entries = []
    for p in sorted(Path(corpus_dir).glob("corpus_*.json")):
        entries += json.loads(p.read_text(encoding="utf-8"))
    return entries


def validate(entries: list[dict]) -> tuple[list[str], list[str]]:
    """Return (problems, warnings). Problems block the build."""
    problems, warnings = [], []
    if not entries:
        return ["No entries: run `python -m devils_advocate.fetch_uk` first"], []
    ids, keys = set(), {}
    leaks = 0
    for e in entries:
        where = f"{e.get('id', '?')}"
        for f in REQUIRED:
            if not str(e.get(f, "")).strip():
                problems.append(f"{where}: missing '{f}'")
        if e.get("id") in ids:
            problems.append(f"{where}: duplicate id")
        ids.add(e.get("id"))
        key = (str(e.get("code", "")).lower(), str(e.get("number", "")))
        if key in keys:  # (code, number) must identify one provision, humans quote it that way
            problems.append(f"{where}: same code+number as {keys[key]}")
        keys[key] = where
        if re.search(r"\bF\d{1,3}\b", e.get("text", "")):
            leaks += 1
    if leaks:
        warnings.append(f"{leaks} entries contain something like 'F12' (footnote marker leak?)")
    return problems, warnings


def main():
    entries = load_entries()
    problems, warnings = validate(entries)
    for w in warnings:
        print("warning:", w)
    if problems:
        print("Fix these before indexing:")
        print("\n".join(f" - {p}" for p in problems[:50]))
        sys.exit(1)
    print(f"{rag.build(entries)} provisions indexed.")


if __name__ == "__main__":
    main()
