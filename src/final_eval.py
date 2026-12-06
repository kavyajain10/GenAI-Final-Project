"""Step 11: final evaluation of all three systems on the 100 held-out TEST contracts.

Run this ONCE, after the extraction prompt is frozen. Nothing here tunes anything.

Systems (all scored with extract.score(), so the numbers are directly comparable):
    pipeline  retrieval (src/retrieval.py) + LLM extraction + quote check (src/extract.py)
    full      the same prompt on the whole contract, no retrieval (src/baseline_fullcontract.py)
    tfidf     TF-IDF + logistic regression trained on all 410 dev contracts (src/baseline_tfidf.py)

Run from the repo root:
    python src/baseline_tfidf.py --final                    # once: train tfidf on all dev, save model
    python src/final_eval.py --systems tfidf --n 3          # smoke test (no LLM calls)
    python src/final_eval.py --systems pipeline --n 3       # smoke test (3 LLM calls)
    python src/final_eval.py --systems tfidf pipeline full  # the real run: ~200 LLM calls
    python src/final_eval.py --summary-only                 # re-print the table from saved files

Writes results/final_test_<system>.jsonl per system (every answer + seconds and tokens per
contract) and results/final_test_summary.csv (one row per system) plus
results/final_test_by_clause.csv (one row per system and clause type).
Saved systems are skipped on a re-run unless you pass --redo, so a crash or a 429 halfway
through costs nothing: run the same command again (LLM answers are also cached).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm
from extract import analyze_contract, is_correct, score

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
SYSTEMS = ["pipeline", "full", "tfidf"]


def load_test(data_dir):
    d = json.load(open(os.path.join(data_dir, "CUADv1.json")))["data"]
    test = set(json.load(open(os.path.join(data_dir, "split.json")))["test"])
    docs = {}
    for x in d:
        if x["title"] not in test:
            continue
        p = x["paragraphs"][0]
        gold = {qa["id"].split("__")[-1]:
                [(a["answer_start"], a["answer_start"] + len(a["text"])) for a in qa["answers"]]
                for qa in p["qas"] if not qa["is_impossible"]}
        docs[x["title"]] = (p["context"], gold)
    return docs


def make_system(name):
    """Return a function text -> {clause_type: result dict}."""
    if name == "pipeline":
        from retrieval import Retriever
        retriever = Retriever()
        return lambda text: analyze_contract(text, retriever)
    if name == "full":
        from baseline_fullcontract import WholeContract
        whole = WholeContract()
        return lambda text: analyze_contract(text, whole)
    if name == "tfidf":
        import joblib
        import __main__
        import baseline_tfidf
        # The model was pickled from baseline_tfidf.py run as a script, so pickle looks
        # for the class in __main__. Point it at the real class.
        __main__.TfidfBaseline = baseline_tfidf.TfidfBaseline
        if not os.path.exists(baseline_tfidf.MODEL_PATH):
            sys.exit("No saved TF-IDF model. Run first:  python src/baseline_tfidf.py --final")
        model = joblib.load(baseline_tfidf.MODEL_PATH)
        return model.analyze_contract
    raise ValueError(name)


def run_system(name, titles, docs):
    analyze = make_system(name)
    uses_llm = name != "tfidf"
    print(f"\n=== {name} on {len(titles)} test contracts"
          + (f"  (LLM: {llm.BACKEND} / {llm.model_name()})" if uses_llm else ""), flush=True)
    rows = []
    for i, title in enumerate(titles):
        text, gold = docs[title]
        before = dict(llm.STATS)
        t0 = time.time()
        answers = analyze(text)
        secs = time.time() - t0
        in_tok = llm.STATS["input_tokens"] - before["input_tokens"]
        out_tok = llm.STATS["output_tokens"] - before["output_tokens"]
        cached = llm.STATS["cached"] > before["cached"]
        for clause, r in answers.items():
            r.update(contract=title, system=name, gold_present=clause in gold,
                     correct=is_correct(r, gold),
                     seconds=round(secs, 2), input_tokens=in_tok, output_tokens=out_tok,
                     cached=cached, words=len(text.split()))
            rows.append(r)
        print(f"{i + 1}/{len(titles)} {title[:60]}  {secs:.1f}s"
              + (f"  {in_tok:,} in tokens" + ("  (cached)" if cached else "") if uses_llm else ""),
              flush=True)
    return rows


def summarize(name, rows):
    """One summary row per system: the step-11 table."""
    table, overall = score(rows)
    per_contract = {}
    for r in rows:
        per_contract[r["contract"]] = r
    pcs = list(per_contract.values())
    fresh = [r for r in pcs if not r.get("cached")]          # cached answers have no real time/tokens
    n = len(fresh) or 1
    return table, {
        "system": name,
        "contracts": len(pcs),
        **overall,
        "sec_per_contract": round(sum(r["seconds"] for r in fresh) / n, 1) if fresh else None,
        "in_tokens_per_contract": round(sum(r["input_tokens"] for r in fresh) / n) if fresh else None,
        "out_tokens_per_contract": round(sum(r["output_tokens"] for r in fresh) / n) if fresh else None,
        "llm_calls_per_contract": 0 if name == "tfidf" else 1,
        "timed_on": f"{len(fresh)} uncached",
    }


if __name__ == "__main__":
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    ap.add_argument("--n", type=int, default=None, help="first n test contracts (default all 100)")
    ap.add_argument("--redo", action="store_true", help="re-run systems that already have results")
    ap.add_argument("--summary-only", action="store_true", help="only print tables from saved files")
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    docs = load_test(args.data)
    titles = sorted(docs)[: args.n]
    suffix = "" if args.n is None else f"_n{args.n}"

    summaries, by_clause = [], []
    for name in args.systems:
        path = os.path.join(RESULTS, f"final_test_{name}{suffix}.jsonl")
        if os.path.exists(path) and not args.redo:
            rows = [json.loads(line) for line in open(path)]
            print(f"\n=== {name}: using saved {os.path.relpath(path)} (pass --redo to re-run)")
        elif args.summary_only:
            print(f"\n=== {name}: no saved results, skipped")
            continue
        else:
            rows = run_system(name, titles, docs)
            with open(path, "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        table, summary = summarize(name, rows)
        print(table.to_string())
        summaries.append(summary)
        by_clause.append(table.reset_index().assign(system=name))

    if summaries:
        summary_df = pd.DataFrame(summaries).set_index("system")
        print("\n=== Step 11 table (100 test contracts)" if args.n is None else f"\n=== Summary (first {args.n} test contracts)")
        print(summary_df.to_string())
        summary_df.to_csv(os.path.join(RESULTS, f"final_test_summary{suffix}.csv"))
        clause_df = pd.concat(by_clause)
        clause_df = clause_df[["system"] + [c for c in clause_df.columns if c != "system"]]
        clause_df.to_csv(os.path.join(RESULTS, f"final_test_by_clause{suffix}.csv"), index=False)
        print(f"\nSaved results/final_test_summary{suffix}.csv and results/final_test_by_clause{suffix}.csv")
        print("Cost: the free Gemini tier costs $0; report tokens per contract so readers can price a paid model.")
