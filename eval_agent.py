"""Run the agent on several theses and record the numbers that matter."""
import argparse
import csv
import time
from pathlib import Path

import agent
import verify

THESES = [
    "Prove to me that lying on the floor in public is legal.",
    "Prove that pigeons are legally my employees.",
    "Prove that I can refuse to pay a parking fine because my car is a sofa.",
    "Prove that taking a shopping trolley home is not theft because I intend to bring it back.",
    "Prove that I can legally drive a lawnmower on the road without a licence.",
    "Prove that it is legal to walk on a motorway as long as I am very polite.",
    "Prouve-moi qu'il est légal de dormir sur un banc public.",
    "Prove that gravity is illegal.",
]


def one(thesis: str, idx: int, outdir: Path, length: str, budget, rounds) -> dict:
    before = dict(agent.TOTALS)
    t0 = time.time()
    error, answer, sources, report = "", "", [], []
    info = {"forced": False, "over_budget": False}
    try:
        answer, sources, info = agent.run(thesis, length, budget, rounds)
        report = verify.check(answer, sources)
    except Exception as e:  # one failing thesis must not stop the whole evaluation
        error = f"{type(e).__name__}: {e}"
    (outdir / f"answer_{idx:02d}.md").write_text(
        f"# {thesis}\n\n{answer}\n\n{verify.format_report(report)}\n", encoding="utf-8")
    count = lambda v: sum(1 for r in report if r["verdict"] == v)
    return {
        "thesis": thesis,
        "length": length,
        "model_calls": agent.TOTALS["calls"] - before["calls"],
        "tokens_in": agent.TOTALS["input"] - before["input"],
        "tokens_out": agent.TOTALS["output"] - before["output"],
        "seconds": round(time.time() - t0),
        "articles_read": len(set(sources)),
        "quotes": len(report),
        "verified": count("VERIFIED"),
        "unread": count("UNREAD"),
        "not_found": count("NOT_FOUND"),
        "words": len(answer.split()),
        "closed_early": int(info["forced"]),
        "over_budget": int(info["over_budget"]),
        "incomplete": int(answer.startswith("[stopped") or "[answer cut off" in answer),
        "error": error,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=len(THESES), help="how many theses to run")
    ap.add_argument("-l", "--length", choices=list(agent.PRESETS), default="long")
    ap.add_argument("--budget", type=int, default=None, help="target for total tokens per thesis")
    ap.add_argument("--rounds", type=int, default=None)
    a = ap.parse_args()
    n = a.n
    outdir = Path("results") / time.strftime("%Y%m%d_%H%M")
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, thesis in enumerate(THESES[:n], 1):
        print(f"[{i}/{n}] {thesis}", flush=True)
        row = one(thesis, i, outdir, a.length, a.budget, a.rounds)
        rows.append(row)
        print(f"      {row['model_calls']} calls | words {row['words']} | {row['tokens_in']} in / "
              f"{row['tokens_out']} out | quotes {row['verified']}/{row['quotes']} verified, "
              f"{row['unread']} unread, {row['not_found']} not found"
              + (f" | ERROR {row['error']}" if row["error"] else ""), flush=True)
    with (outdir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    q = sum(r["quotes"] for r in rows)
    print(f"\nTOTAL: {sum(r['verified'] for r in rows)}/{q} quotes verified | "
          f"{sum(r['unread'] for r in rows)} unread | {sum(r['not_found'] for r in rows)} not found | "
          f"{sum(r['tokens_in'] for r in rows)} in / {sum(r['tokens_out'] for r in rows)} out tokens")
    print(f"Saved in {outdir}/ (results.csv + one answer_NN.md per thesis: READ THEM)")