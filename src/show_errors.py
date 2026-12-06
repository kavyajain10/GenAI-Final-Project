"""Print the extraction mistakes for one or more clause types, to see what to fix.

    python src/show_errors.py results/extract_dev50.jsonl "Post-Termination Services" --k 3
    python src/show_errors.py results/extract_dev50.jsonl          # summary for all types

Three kinds of mistake:
  FALSE ALARM   said found, but CUAD says the clause isn't in the contract
  WRONG PASSAGE said found and CUAD has the clause, but the quote is a different passage
  MISS          CUAD has the clause, the model said not found (or its quote was made up)
"""
import argparse
import json
import os
from collections import Counter


def short(t, n=300):
    t = " ".join(t.split())
    return t if len(t) <= n else t[:n] + " ..."


ap = argparse.ArgumentParser()
ap.add_argument("results")
ap.add_argument("clauses", nargs="*", help="clause types to show (default: summary only)")
ap.add_argument("--k", type=int, default=3, help="examples per mistake kind")
ap.add_argument("--data", default="data")
args = ap.parse_args()

rows = [json.loads(l) for l in open(args.results)]
for r in rows:
    if r["found"] and not r["gold_present"]:
        r["kind"] = "FALSE ALARM"
    elif r["found"] and not r["correct"]:
        r["kind"] = "WRONG PASSAGE"
    elif r["gold_present"] and not r["found"]:
        r["kind"] = "MISS"
    else:
        r["kind"] = None

counts = Counter((r["clause"], r["kind"]) for r in rows if r["kind"])
print(f"{'clause':36} {'false alarm':>12} {'wrong passage':>14} {'miss':>6}")
for c in sorted({r["clause"] for r in rows}):
    print(f"{c:36} {counts[(c, 'FALSE ALARM')]:>12} {counts[(c, 'WRONG PASSAGE')]:>14} {counts[(c, 'MISS')]:>6}")

if args.clauses:
    d = json.load(open(os.path.join(args.data, "CUADv1.json")))["data"]
    gold = {}
    for doc in d:
        for qa in doc["paragraphs"][0]["qas"]:
            gold[(doc["title"], qa["id"].split("__")[-1])] = [a["text"] for a in qa["answers"]]
    for c in args.clauses:
        print(f"\n################ {c}")
        for kind in ["FALSE ALARM", "WRONG PASSAGE", "MISS"]:
            ex = [r for r in rows if r["clause"] == c and r["kind"] == kind][: args.k]
            for r in ex:
                print(f"\n[{kind}] {r['contract'][:70]}")
                for q in (r.get("quotes") or ([r["quote"]] if r["quote"] else [])):
                    print("  MODEL:", short(q))
                if r.get("made_up"):
                    print("  MODEL:", short(r["quote"]), "  (made up)")
                for g in gold.get((r["contract"], c), [])[:2]:
                    print("  CUAD: ", short(g))
