"""Step 10 baseline: the whole contract in one LLM prompt, no retrieval.

Everything except retrieval is the pipeline's own code: the prompt, the JSON schema,
the quote check and the scoring all come from src/extract.py. A stand-in retriever
hands extract.analyze_contract() the whole contract as a single excerpt. So when the
extraction prompt changes, this baseline picks it up with no code change; re-run it
after the prompt is final so both systems are compared on the same prompt.

Run from the repo root (each contract = 1 LLM request, but with the full text):
    python src/baseline_fullcontract.py --n 3                  # smoke test
    python src/baseline_fullcontract.py --n 50 --out results/baseline_full_dev50.jsonl
Scores on the first n dev contracts, the same ones the pipeline is scored on.
Never run it on the test split while the prompt is still being tuned.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm
from extract import CLAUSE_TYPES, analyze_contract, overlaps, score


# Retrieval only shortens the prompt for long contracts: under ~3,000 words the merged
# top chunks are almost the whole contract anyway. So compare systems per length group.
LENGTH_GROUPS = [(0, 3000, "<3k words"), (3000, 6000, "3k-6k"), (6000, 12000, "6k-12k"),
                 (12000, float("inf"), ">12k")]


def by_length(rows, words):
    """Overall scores per contract-length group. words: {contract: word count}."""
    import pandas as pd
    out = []
    for lo, hi, name in LENGTH_GROUPS:
        sub = [r for r in rows if lo <= words.get(r["contract"], -1) < hi]
        if not sub:
            continue
        _, overall = score(sub)
        out.append({"length": name, "contracts": len({r["contract"] for r in sub}), **overall})
    return pd.DataFrame(out).set_index("length")


class WholeContract:
    """Stand-in for retrieval.Retriever: returns the whole contract as one excerpt."""

    def retrieve(self, text):
        return {CLAUSE_TYPES[0]: [{"text": text, "start": 0, "end": len(text)}]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--n", type=int, default=3, help="number of dev contracts (first n, sorted)")
    ap.add_argument("--out", default=None, help="save every answer as JSONL")
    ap.add_argument("--compare", default=None,
                    help="a saved pipeline JSONL (e.g. results/extract_dev50_v3_newret.jsonl): "
                         "print its by-length scores on the same contracts, side by side")
    args = ap.parse_args()

    d = json.load(open(os.path.join(args.data, "CUADv1.json")))["data"]
    dev = set(json.load(open(os.path.join(args.data, "split.json")))["dev"])
    docs = {x["title"]: x for x in d if x["title"] in dev}          # dev only
    titles = sorted(docs)[: args.n]

    print(f"LLM: {llm.BACKEND} / {llm.model_name()}  (whole contract, no retrieval)")
    rows, per_contract, t0 = [], [], time.time()
    for i, title in enumerate(titles):
        p = docs[title]["paragraphs"][0]
        text = p["context"]
        gold = {qa["id"].split("__")[-1]:
                [(a["answer_start"], a["answer_start"] + len(a["text"])) for a in qa["answers"]]
                for qa in p["qas"] if not qa["is_impossible"]}
        tokens_before, t1 = llm.STATS["input_tokens"], time.time()
        for clause, r in analyze_contract(text, WholeContract()).items():
            r["contract"] = title
            r["gold_present"] = clause in gold
            r["correct"] = bool(r["found"] and clause in gold and overlaps(r["span"], gold[clause]))
            rows.append(r)
        per_contract.append((llm.STATS["input_tokens"] - tokens_before, time.time() - t1))
        print(f"{i + 1}/{len(titles)} {title[:60]}  ({len(text.split()):,} words, "
              f"{per_contract[-1][0]:,} input tokens)", flush=True)

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    table, overall = score(rows)
    print(table.to_string())
    print("\nOverall:", overall)

    words = {t: len(docs[t]["paragraphs"][0]["context"].split()) for t in titles}
    print("\nBy contract length (whole contract):")
    print(by_length(rows, words).to_string())
    if args.compare:
        other = [json.loads(line) for line in open(args.compare)]
        other = [r for r in other if r["contract"] in words]
        missing = set(titles) - {r["contract"] for r in other}
        print(f"\nBy contract length ({os.path.basename(args.compare)}, same contracts):")
        if missing:
            print(f"  note: {len(missing)} of these contracts are not in that file")
        print(by_length(other, words).to_string())

    s = llm.STATS
    fresh = [tok for tok, _ in per_contract if tok]
    print(f"\n{len(titles)} contracts in {time.time() - t0:.0f}s | LLM calls {s['calls']} (+{s['cached']} from cache) | "
          f"{s['input_tokens']:,} in / {s['output_tokens']:,} out tokens"
          + (f" | {sum(fresh) / len(fresh):,.0f} input tokens per contract" if fresh else ""))
