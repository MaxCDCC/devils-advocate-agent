"""Check every verbatim quote of a plea against the statute database.

The agent must put statute text between « and » (and nowhere else). Only those quotes are
checked strictly. Long quotes in plain "quotation marks" are only counted as a warning.
"""
import re
import sqlite3

from . import rag

MIN_QUOTE_WORDS = 4      # shorter quotes ("Highway", "wilfully") are usually just terms
MIN_FRAGMENT_WORDS = 3   # pieces of a quote cut by an ellipsis
MIN_UNMARKED_WORDS = 6   # plain-quote text this long is probably meant as a statute quote

MARKED = re.compile(r"«\s*([^»]+?)\s*»")
UNMARKED = [re.compile(r'"([^"]+)"'), re.compile(r"“([^”]+)”")]
_ALL = None


def norm(s: str) -> str:
    """Lowercase, drop punctuation/spacing differences."""
    return re.sub(r"[^\w]+", " ", s.lower()).strip()


def _long_enough(q: str) -> bool:
    n = len(norm(q).split())
    # short quotes are skipped, except those with digits (amounts, dates, levels: easy to fake)
    return n >= MIN_QUOTE_WORDS or (bool(re.search(r"\d", q)) and n >= 2)


def extract_quotes(text: str) -> list[str]:
    """Quotes marked with « », in the order they appear."""
    return [m.group(1) for m in MARKED.finditer(text) if _long_enough(m.group(1))]


def extract_unmarked(text: str) -> list[str]:
    """Long quotes in plain quotation marks (should have used « »)."""
    text = MARKED.sub(" ", text)
    return [m.group(1) for pat in UNMARKED for m in pat.finditer(text)
            if len(norm(m.group(1)).split()) >= MIN_UNMARKED_WORDS]


def fragments(quote: str) -> list[str]:
    """Split on ellipses and [brackets]; keep pieces long enough to be meaningful."""
    parts = re.split(r"…|\.\.\.|\[[^\]]*\]", quote)
    return [norm(p) for p in parts
            if len(norm(p).split()) >= MIN_FRAGMENT_WORDS
            or (re.search(r"\d", p) and len(norm(p).split()) >= 2)]


def verify_quotes(plea: str, read: list[tuple[str, str]], universe) -> list[dict]:
    """Pure function. read/universe: (name, " normalised text ") pairs. universe is any iterable."""
    universe = list(universe)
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
            elsewhere = next((name for name, t in universe if needle in t), None)
            if elsewhere:
                verdict, where = "UNREAD", [elsewhere]  # real text, but never opened
            else:
                verdict, where = "NOT_FOUND", []        # exists nowhere in the database
            break
        report.append({"quote": q, "verdict": verdict, "where": sorted(set(where))})
    return report


def _all_articles():
    global _ALL
    if _ALL is None:
        con = sqlite3.connect(rag.DB)
        _ALL = [(f"{c} {n}", " " + norm(t) + " ")
                for c, n, t in con.execute("SELECT code, number, text FROM articles")]
        con.close()
    return _ALL


def reset() -> None:
    global _ALL
    _ALL = None


def check(plea: str, source_ids: list[str]) -> list[dict]:
    read = []
    for aid in dict.fromkeys(source_ids):
        a = rag.get_by_id(aid)
        if a:
            read.append((f"{a['code']} {a['number']}", " " + norm(a["text"]) + " "))
    return verify_quotes(plea, read, _all_articles())


def format_report(report: list[dict], unmarked: int = 0) -> str:
    icon = {"VERIFIED": "OK ", "UNREAD": "?? ", "NOT_FOUND": "XX "}
    lines = ["--- Citation check ---"]
    for r in report:
        extra = f"  [{', '.join(r['where'])}]" if r["where"] else ""
        lines.append(f"{icon[r['verdict']]}{r['verdict']:9s} «{r['quote'][:70]}»{extra}")
    ok = sum(1 for r in report if r["verdict"] == "VERIFIED")
    lines.append(f"{ok}/{len(report)} quotes verified in provisions the agent actually read")
    if any(r["verdict"] == "UNREAD" for r in report):
        lines.append("?? = real text from the database, but the agent never opened that provision")
    if any(r["verdict"] == "NOT_FOUND" for r in report):
        lines.append("XX = found nowhere in the database (invented or altered)")
    if unmarked:
        lines.append(f"!! {unmarked} long quotation(s) in plain quotation marks were NOT checked "
                     "(the agent should have used « »)")
    return "\n".join(lines)
