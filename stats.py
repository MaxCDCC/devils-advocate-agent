"""Sanity check of the index: what is actually inside law.db?"""
import sqlite3

con = sqlite3.connect("data/law.db")
print(f"{'jur':4} {'lang':4} {'articles':>8}  code")
for jur, lang, code, n in con.execute(
        "SELECT jurisdiction, lang, code, COUNT(*) FROM articles GROUP BY 1,2,3 ORDER BY 1, 4 DESC"):
    print(f"{jur:4} {lang:4} {n:8d}  {code}")

lengths = [r[0] for r in con.execute("SELECT length(text) FROM articles")]
print(f"\ntotal: {len(lengths)} articles | shortest text: {min(lengths)} chars | "
      f"longest: {max(lengths)} chars | average: {sum(lengths) // len(lengths)}")
print("\n5 shortest articles (suspicious if empty or odd):")
for code, num, text in con.execute("SELECT code, number, text FROM articles ORDER BY length(text) LIMIT 5"):
    print(f"  {code} {num}: {text[:80]!r}")
print("\n5 longest articles (they get cut into several chunks):")
for code, num, n in con.execute("SELECT code, number, length(text) FROM articles ORDER BY length(text) DESC LIMIT 5"):
    print(f"  {code} {num}: {n} chars")