"""Step 11: final evaluation of all three systems on contracts that were never used for tuning.

Run this only after the extraction prompt is frozen. Nothing here tunes anything.
See notes/data_split.md for which contracts were used for what.

Evaluation sets (--set):
    test        the 100 held-out test contracts (data/split.json "test"). HEADLINE numbers:
                nothing in the project ever looked at them.
    unseen_dev  dev contracts 100-409 in sorted order (310 contracts). No LLM prompt was ever
                run or tuned on them (tuning used dev 50-99, prompt checks dev 0-49). SUPPLEMENTARY:
                retrieval queries were checked on all 410 dev contracts, and the v5 clause notes
                for 5 weak types were written after reading CUAD's answers in these contracts.

Systems (all scored with extract.score(), so the numbers are directly comparable):
    pipeline  retrieval (src/retrieval.py) + LLM extraction + quote check (src/extract.py)
    full      the same prompt on the whole contract, no retrieval (src/baseline_fullcontract.py)
    tfidf     TF-IDF + logistic regression (src/baseline_tfidf.py). On test: trained on all 410 dev
              contracts. On unseen_dev: out-of-fold, 5 folds; each fold is scored by a model trained
              on dev 0-99 plus the other 4 folds, so no contract is scored by a model that saw it.

Run from the repo root:
    python src/baseline_tfidf.py --final                           # once: tfidf model for --set test
    python src/final_eval.py --systems tfidf pipeline --n 3        # smoke test (3 LLM calls)
    python src/final_eval.py --set test --systems tfidf pipeline   # 100 LLM calls
    MIN_SECONDS_BETWEEN_CALLS=20 python src/final_eval.py --set test --systems full   # 100 long calls
    python src/final_eval.py --set unseen_dev --systems tfidf pipeline   # 310 LLM calls
    python src/final_eval.py --set test --summary-only             # re-print a table from saved files

Writes results/final_<set>_<system>.jsonl per system (every answer + seconds and tokens per
contract), results/final_<set>_summary.csv and results/final_<set>_by_clause.csv.
Saved systems are skipped on a re-run unless you pass --redo. If the run stops (crash, or the
free daily quota runs out), run the same command again: every LLM answer is cached, so answers
already received cost nothing.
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
SETS = ["test", "unseen_dev"]
TUNING_DEV = 100          # dev contracts 0-99 (sorted) were used for prompt tuning and checks
TFIDF_FOLDS = 5


def load_titles(data_dir, which):
    split = json.load(open(os.path.join(data_dir, "split.json")))
    if which == "test":
        return sorted(split["test"])
    if which == "unseen_dev":
        return sorted(split["dev"])[TUNING_DEV:]
    if which == "tuning_dev":
        return sorted(split["dev"])[:TUNING_DEV]
    raise ValueError(which)


def load_docs(data_dir, titles):
    titles = set(titles)
    d = json.load(open(os.path.join(data_dir, "CUADv1.json")))["data"]
    docs = {}
    for x in d:
        if x["title"] not in titles:
            continue
        p = x["paragraphs"][0]
        gold = {qa["id"].split("__")[-1]:
                [(a["answer_start"], a["answer_start"] + len(a["text"])) for a in qa["answers"]]
                for qa in p["qas"] if not qa["is_impossible"]}
        docs[x["title"]] = (p["context"], gold)
    return docs


class OutOfFoldTfidf:
    """TF-IDF for --set unseen_dev: each contract is scored by a model that never saw it."""

    def __init__(self, data_dir, eval_titles):
        from baseline_tfidf import TfidfBaseline
        tuning = load_titles(data_dir, "tuning_dev")
        docs = load_docs(data_dir, list(eval_titles) + tuning)
        self.model_for = {}
        for k in range(TFIDF_FOLDS):
            fold = eval_titles[k::TFIDF_FOLDS]
            train = tuning + [t for t in eval_titles if t not in set(fold)]
            print(f"  tfidf fold {k + 1}/{TFIDF_FOLDS}: training on {len(train)} dev contracts", flush=True)
            model = TfidfBaseline().fit(sorted(train), docs)
            for t in fold:
                self.model_for[t] = model


def make_system(name, eval_set, data_dir, titles):
    """Return a function (title, text) -> {clause_type: result dict}."""
    if name == "pipeline":
        from retrieval import Retriever
        retriever = Retriever()
        return lambda title, text: analyze_contract(text, retriever)
    if name == "full":
        from baseline_fullcontract import WholeContract
        whole = WholeContract()
        return lambda title, text: analyze_contract(text, whole)
    if name == "tfidf" and eval_set == "unseen_dev":
        oof = OutOfFoldTfidf(data_dir, titles)
        return lambda title, text: oof.model_for[title].analyze_contract(text)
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
        return lambda title, text: model.analyze_contract(text)
    raise ValueError(name)


def run_system(name, eval_set, data_dir, titles, docs):
    analyze = make_system(name, eval_set, data_dir, titles)
    uses_llm = name != "tfidf"
    print(f"\n=== {name} on {len(titles)} {eval_set} contracts"
          + (f"  (LLM: {llm.BACKEND} / {llm.model_name()})" if uses_llm else ""), flush=True)
    rows = []
    for i, title in enumerate(titles):
        text, gold = docs[title]
        before = dict(llm.STATS)
        t0 = time.time()
        answers = analyze(title, text)
        secs = time.time() - t0
        in_tok = llm.STATS["input_tokens"] - before["input_tokens"]
        out_tok = llm.STATS["output_tokens"] - before["output_tokens"]
        cached = llm.STATS["cached"] > before["cached"]
        for clause, r in answers.items():
            r.update(contract=title, system=name, eval_set=eval_set, gold_present=clause in gold,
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
    ap.add_argument("--set", dest="eval_set", choices=SETS, default="test",
                    help="test = 100 held-out contracts (headline); unseen_dev = dev 100-409 (supplementary)")
    ap.add_argument("--systems", nargs="+", choices=SYSTEMS, default=None,
                    help="default: all three on test; tfidf + pipeline on unseen_dev")
    ap.add_argument("--n", type=int, default=None, help="first n contracts of the set (default all)")
    ap.add_argument("--redo", action="store_true", help="re-run systems that already have results")
    ap.add_argument("--summary-only", action="store_true", help="only print tables from saved files")
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    systems = args.systems or (SYSTEMS if args.eval_set == "test" else ["tfidf", "pipeline"])
    titles = load_titles(args.data, args.eval_set)[: args.n]
    docs = load_docs(args.data, titles)
    stem = f"final_{args.eval_set}"
    suffix = "" if args.n is None else f"_n{args.n}"

    summaries, by_clause = [], []
    for name in systems:
        path = os.path.join(RESULTS, f"{stem}_{name}{suffix}.jsonl")
        if os.path.exists(path) and not args.redo:
            rows = [json.loads(line) for line in open(path)]
            print(f"\n=== {name}: using saved {os.path.relpath(path)} (pass --redo to re-run)")
        elif args.summary_only:
            print(f"\n=== {name}: no saved results, skipped")
            continue
        else:
            rows = run_system(name, args.eval_set, args.data, titles, docs)
            with open(path, "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        table, summary = summarize(name, rows)
        print(table.to_string())
        summaries.append(summary)
        by_clause.append(table.reset_index().assign(system=name))

    if summaries:
        summary_df = pd.DataFrame(summaries).set_index("system")
        label = {"test": "HEADLINE: 100 held-out test contracts",
                 "unseen_dev": "SUPPLEMENTARY: dev contracts 100-409, never used for prompt tuning"}[args.eval_set]
        print(f"\n=== {label}" + (f" (first {args.n} only)" if args.n else ""))
        print(summary_df.to_string())
        summary_df.to_csv(os.path.join(RESULTS, f"{stem}_summary{suffix}.csv"))
        clause_df = pd.concat(by_clause)
        clause_df = clause_df[["system"] + [c for c in clause_df.columns if c != "system"]]
        clause_df.to_csv(os.path.join(RESULTS, f"{stem}_by_clause{suffix}.csv"), index=False)
        print(f"\nSaved results/{stem}_summary{suffix}.csv and results/{stem}_by_clause{suffix}.csv")
        print("Cost: the free Gemini tier costs $0; report tokens per contract so readers can price a paid model.")
