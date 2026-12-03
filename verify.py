"""Check every verbatim quote in a plea against the statute database."""
import re
import sqlite3

import rag

MIN_QUOTE_WORDS = 4      # shorter quotes ("Highway", "wilfully") are usually just terms
MIN_FRAGMENT_WORDS = 3   # pieces of a quote cut by an ellipsis

QUOTE_PATTERNS = [r'"([^"]+)"', r"“([^”]+)”", r"«\s*([^»]+?)\s*»"]
_ALL = None


def norm(s: str) -> str:
    """Lowercase, drop punctuation/spacing differences (the XML adds odd spaces)."""
    return re.sub(r"[^\w]+", " ", s.lower()).strip()


def _all_articles():
    global _ALL
    if _ALL is None:
        con = sqlite3.connect(rag.DB)
        _ALL = [(c, n, " " + norm(t) + " ")
                for c, n, t in con.execute("SELECT code, number, text FROM articles")]
        con.close()
    return _ALL


def extract_quotes(text: str) -> list[str]:
    """Quotes in the order they appear in the text."""
    found = []
    for pat in QUOTE_PATTERNS:
        found += [(m.start(), m.group(1)) for m in re.finditer(pat, text)]
    return [q for _, q in sorted(found) if len(norm(q).split()) >= MIN_QUOTE_WORDS]


def fragments(quote: str) -> list[str]:
    """Split on ellipses and [brackets]; keep pieces long enough to be meaningful."""
    parts = re.split(r"…|\.\.\.|\[[^\]]*\]", quote)
    return [norm(p) for p in parts if len(norm(p).split()) >= MIN_FRAGMENT_WORDS]


def check(plea: str, sources: list[tuple]) -> list[dict]:
    read = []
    for code, number in dict.fromkeys(sources):
        a = rag.get_article(code, number)
        if a:
            read.append((f"{code} {number}", " " + norm(a["text"]) + " "))
    report = []
    for q in extract_quotes(plea):
        frs = fragments(q)
        if not frs:
            continue
        verdict, where = "VERIFIED", []
        for fr in frs:
            needle = f" {fr} "
            hit = next((name for name, t in read if needle in t), None)
            if hit:
                where.append(hit)
                continue
            elsewhere = next((f"{c} {n}" for c, n, t in _all_articles() if needle in t), None)
            if elsewhere:
                verdict, where = "UNREAD", [elsewhere]  # real text, but never opened
            else:
                verdict, where = "NOT_FOUND", []        # exists nowhere in the database
            break
        report.append({"quote": q, "verdict": verdict, "where": sorted(set(where))})
    return report


def format_report(report: list[dict]) -> str:
    icon = {"VERIFIED": "OK ", "UNREAD": "?? ", "NOT_FOUND": "XX "}
    lines = ["--- Citation check ---"]
    for r in report:
        extra = f"  [{', '.join(r['where'])}]" if r["where"] else ""
        lines.append(f"{icon[r['verdict']]}{r['verdict']:9s} \"{r['quote'][:70]}\"{extra}")
    ok = sum(1 for r in report if r["verdict"] == "VERIFIED")
    lines.append(f"{ok}/{len(report)} quotes verified in articles the agent actually read")
    if any(r["verdict"] == "UNREAD" for r in report):
        lines.append("?? = real text from the database, but the agent never opened that article")
    if any(r["verdict"] == "NOT_FOUND" for r in report):
        lines.append("XX = found nowhere in the database (invented, altered, or not a statute quote)")
    return "\n".join(lines)