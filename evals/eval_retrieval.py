"""BM25 vs vector vs hybrid on hand-written queries.   python -m evals.eval_retrieval

(query, code contains..., provision number). Written from memory: CHECK each expected
provision by reading it (python -m devils_advocate.diagnostics query ...) before trusting a failure.
"""
from devils_advocate import rag

CASES = [
    # --- exact wording in the statute
    ("wilfully obstructs the free passage along a highway", "Highways Act", "137"),
    ("harassment, alarm or distress", "Public Order Act", "5"),
    ("destroys or damages property belonging to another", "Criminal Damage", "1"),
    ("assault occasioning actual bodily harm", "Offences against the Person", "47"),
    ("dishonestly appropriates property belonging to another with the intention of permanently depriving", "Theft Act", "1"),
    ("drives a motor vehicle on a road without a licence", "Road Traffic Act 1988", "87"),
    # --- paraphrase, few shared words
    ("is it a crime to block the pavement by lying down", "Highways Act", "137"),
    ("driving without due care and attention", "Road Traffic Act 1988", "3"),
    ("courts must read laws in line with human rights", "Human Rights Act", "3"),
    ("taking something that is not yours to keep it forever", "Theft Act", "1"),
    ("lawful excuse for damaging someone's property", "Criminal Damage", "5"),
    ("must a motorist have insurance", "Road Traffic Act 1988", "143"),
    ("singular words include the plural", "Interpretation Act", "6"),
    ("what counts as a motor vehicle", "Road Traffic Act 1988", "185"),
    ("deliberately causing alarm to someone with threatening words", "Public Order Act", "4A"),
    ("who is an employee", "Employment Rights Act", "230"),
]


def rank_of(results, code_part, number):
    for i, r in enumerate(results):
        if code_part.lower() in r["code"].lower() and r["number"].split(" ")[0] == number:
            return i + 1
    return None


def run(cases=CASES, modes=("bm25", "vector", "hybrid")):
    ranks = {m: [] for m in modes}
    print(f"{'bm25':>5} {'vect':>5} {'hybr':>5}  query")
    for q, code, num in cases:
        row = []
        for m in modes:
            rk = rank_of(rag.search(q, k=10, mode=m), code, num)
            ranks[m].append(rk)
            row.append(f"{rk if rk else '-':>5}")
        print(" ".join(row), f" {q[:70]}")
    print("\nrank = position of the expected provision among the top 10 ('-' = not found)")
    for m in modes:
        r3 = sum(1 for x in ranks[m] if x and x <= 3)
        r10 = sum(1 for x in ranks[m] if x)
        print(f"{m:7s} recall@3 = {r3}/{len(cases)}   recall@10 = {r10}/{len(cases)}")


if __name__ == "__main__":
    run()
