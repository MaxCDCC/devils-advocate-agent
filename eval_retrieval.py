import rag

# (query, code contains..., article number). Written from memory: CHECK each expected
# article by reading it with rag.get_article() before trusting a failure.
CASES = [
    # --- exact wording in the statute
    ("wilfully obstructs the free passage along a highway", "Highways Act", "137"),
    ("harassment, alarm or distress", "Public Order Act", "5"),
    ("destroys or damages property belonging to another", "Criminal Damage", "1"),
    ("assault occasioning actual bodily harm", "Offences against the Person", "47"),
    ("nul ne peut être puni pour un délit dont les éléments ne sont pas définis par la loi", "Code pénal", "111-3"),
    ("la loi pénale est d'interprétation stricte", "Code pénal", "111-4"),
    # --- paraphrase, no shared words
    ("is it a crime to block the pavement by lying down", "Highways Act", "137"),
    ("driving without due care and attention", "Road Traffic Act", "3"),
    ("courts must read laws in line with human rights", "Human Rights Act", "3"),
    ("taking something that is not yours to keep it forever", "Theft Act", "1"),
    ("responsabilité de celui qui cause un dommage par sa faute", "Code civil", "1240"),
    ("danger imminent justifiant une infraction pour sauver une personne", "Code pénal", "122-7"),
    # --- cross-language (the case BM25 cannot solve)
    ("criminal law must be interpreted strictly", "Code pénal", "111-4"),
    ("defence of necessity when facing imminent danger", "Code pénal", "122-7"),
    ("vol : soustraction frauduleuse de la chose d'autrui", "Theft Act", "1"),
    ("liability for damage caused by one's fault", "Code civil", "1240"),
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
    print("\nrank = position of the expected article among the top 10 ('-' = not found)")
    for m in modes:
        r3 = sum(1 for x in ranks[m] if x and x <= 3)
        r10 = sum(1 for x in ranks[m] if x)
        print(f"{m:7s} recall@3 = {r3}/{len(cases)}   recall@10 = {r10}/{len(cases)}")


if __name__ == "__main__":
    run()