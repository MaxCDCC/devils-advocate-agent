"""Inspection tools in one place.

    python -m devils_advocate.diagnostics stats            what is inside law.db
    python -m devils_advocate.diagnostics query "text"     what each search mode returns
    python -m devils_advocate.diagnostics log [file]       per-call token/tool breakdown
"""
import json
import re
import sqlite3
import sys
from pathlib import Path

from . import config, rag


def stats():
    con = sqlite3.connect(config.DB)
    print(f"{'provisions':>10}  {'england':>7}  code")
    for code, n, eng in con.execute(
            "SELECT code, COUNT(*), SUM(england) FROM articles GROUP BY code ORDER BY 2 DESC"):
        print(f"{n:10d}  {eng:7d}  {code}")
    rows = con.execute("SELECT code, number, text, extent FROM articles").fetchall()
    lengths = [len(r[2]) for r in rows]
    print(f"\ntotal: {len(rows)} | shortest: {min(lengths)} chars | longest: {max(lengths)} | "
          f"average: {sum(lengths) // len(lengths)}")
    sched = sum(1 for r in rows if r[1].startswith("Sch"))
    print(f"schedule entries: {sched} | extents: "
          f"{dict(sorted({e: sum(1 for r in rows if r[3] == e) for e in {r[3] for r in rows}}.items()))}")
    leaks = [(c, n) for c, n, t, _ in rows if re.search(r"\bF\d{1,3}\b", t)]
    print(f"possible footnote-marker leaks (F12...): {len(leaks)} {leaks[:3]}")
    print("\n5 shortest (suspicious if empty or odd):")
    for c, n, t, _ in sorted(rows, key=lambda r: len(r[2]))[:5]:
        print(f"  {c} {n}: {t[:80]!r}")
    print("\n5 longest (they get cut into several chunks):")
    for c, n, t, _ in sorted(rows, key=lambda r: -len(r[2]))[:5]:
        print(f"  {c} {n}: {len(t)} chars")


def query(q: str, n: int = 10):
    print(f"\n=== {q!r}")
    for mode in ("bm25", "vector", "hybrid"):
        print(f"\n-- {mode}")
        for i, r in enumerate(rag.search(q, k=n, mode=mode), 1):
            print(f"{i:2d}. {r['code']} {r['number']} | {r['title'][:50]}")


def log(path: str = str(config.LOGS / "run.jsonl")):
    events = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    runs, cur = [], None
    for e in events:
        if e["event"] == "run_start" or cur is None:
            cur = {"thesis": e.get("thesis", "(started before run_start logging)"), "events": []}
            runs.append(cur)
        if e["event"] != "run_start":
            cur["events"].append(e)
    for i, run in enumerate(runs, 1):
        calls = [e for e in run["events"] if e["event"] == "model_call"]
        tools = [e for e in run["events"] if e["event"] == "tool_call"]
        print(f"\n=== RUN {i}: {run['thesis'][:70]}")
        n = 0
        for e in run["events"]:
            if e["event"] == "model_call":
                n += 1
                cache = f" cache r/w={e.get('cache_read', 0)}/{e.get('cache_write', 0)}"
                think = f" thinking={e['thinking_tokens']}" if e.get("thinking_tokens") else ""
                print(f"  call {n:2d}: {e['input_tokens']:6d} in / {e['output_tokens']:5d} out "
                      f"({e['stop_reason']}){cache}{think}")
            elif e["event"] == "tool_call":
                inp = json.dumps(e["input"], ensure_ascii=False)
                print(f"     -> {e['tool']:12s} {inp[:80]}{'  ERROR' if e['error'] else ''}")
        print(f"  TOTAL: {len(calls)} model calls, {len(tools)} tool calls, "
              f"{sum(c['input_tokens'] for c in calls)} in / {sum(c['output_tokens'] for c in calls)} out")


if __name__ == "__main__":
    cmd, rest = (sys.argv[1] if len(sys.argv) > 1 else "stats"), sys.argv[2:]
    if cmd == "stats":
        stats()
    elif cmd == "query":
        query(" ".join(rest) or "wilfully obstructs the free passage along a highway")
    elif cmd == "log":
        log(*rest)
    else:
        sys.exit(__doc__)
