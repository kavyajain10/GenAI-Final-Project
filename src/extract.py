"""Steps 4, 5 and 6: LLM clause extraction, quote check, and scoring on dev.

ONE LLM call per contract (to fit the free tier): retrieve the top chunks for
each of the 15 clause types (src/retrieval.py), merge them, and ask the LLM to
quote each clause type or say it isn't there. Every quote is then checked with
quote_check.find_quote(); quotes not found word for word are thrown out and
counted as made up.

Setup:
    pip install google-genai ollama python-dotenv pydantic
    put GEMINI_API_KEY=... in .env (see src/llm.py)

Run on dev contracts (from the repo root):
    python src/extract.py --n 1                     # smoke test, 1 contract
    python src/extract.py --n 20                    # step 4 "done when"
    python src/extract.py --n 50 --out results/extract_dev50.jsonl

Prints precision, recall, absent accuracy and made-up quote rate per clause
type (step 6). Never run it on the test split while you are tuning the prompt.
"""
import argparse
import json
import os
import sys
import time

from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm
from quote_check import find_quote

# Plain-English definitions (adapted from CUAD's category descriptions).
DEFINITIONS = {
    "Termination For Convenience": "A party can terminate the contract without cause (solely by giving notice and/or waiting a period).",
    "Post-Termination Services": "A party has obligations after termination or expiration, e.g. transition services, wind-down, final payments, return of materials, sell-off rights.",
    "Exclusivity": "An exclusive dealing commitment: a party must deal only with the other party, or the other party is the exclusive provider, distributor or customer in some area, product or channel.",
    "Renewal Term": "The contract renews (automatically or by option) for a further term after the initial term.",
    "Insurance": "A party must maintain insurance for the benefit of the other party.",
    "Minimum Commitment": "A minimum order size, minimum purchase amount or minimum payment that must be met in a period.",
    "Ip Ownership Assignment": "Intellectual property created by one party becomes the property of the other party (assignment, work made for hire, or ownership vests in the counterparty).",
    "Change Of Control": "A party can terminate, or consent/notice is required, if the counterparty undergoes a change of control (merger, sale of stock or assets).",
    "Non-Compete": "A party is restricted from competing with the counterparty, or from operating in a certain geography, business or technology area.",
    "Uncapped Liability": "A party's liability is uncapped for certain breaches, e.g. the limitation of liability does not apply to confidentiality, indemnity, gross negligence or wilful misconduct.",
    "Notice Period To Terminate Renewal": "The notice period required to stop the contract from renewing (e.g. 90 days before the end of the term).",
    "Governing Law": "Which state's or country's law governs the contract.",
    "Cap On Liability": "A cap on liability, a limit on the time to bring a claim, or an exclusion of certain damages (e.g. consequential damages).",
    "Anti-Assignment": "Consent or notice is required for a party to assign the contract to a third party.",
    "Liquidated Damages": "A party must pay liquidated damages, a termination fee or a set penalty for breach or early termination.",
}
CLAUSE_TYPES = list(DEFINITIONS)


class ClauseAnswer(BaseModel):
    clause_type: str
    found: bool
    quote: str            # exact text from the excerpts, "" if not found


class ContractAnswer(BaseModel):
    clauses: list[ClauseAnswer]


PROMPT = """You are reviewing excerpts from a commercial contract. For EACH clause type below, decide whether the excerpts contain that clause.

Clause types:
{definitions}

Excerpts (the most relevant parts of the contract):
{excerpts}

Return one entry per clause type, all {n} of them, using the clause type names exactly as written above.
- If the clause is there: found=true, and quote = the sentence or sentences that make up the clause, copied EXACTLY from the excerpt (same words, same order, no paraphrasing, no added words, do not include the [Excerpt N] label). Quote one passage, not the whole excerpt.
- If it is not there: found=false and quote="".
Only report a clause that is actually in the excerpts. Do not guess."""


def build_prompt(top_chunks):
    """top_chunks: {clause_type: [chunk, ...]} from Retriever.retrieve()."""
    seen, chunks = set(), []
    for clause in CLAUSE_TYPES:
        for c in top_chunks.get(clause, []):
            if c["start"] not in seen:
                seen.add(c["start"])
                chunks.append(c)
    chunks.sort(key=lambda c: c["start"])                     # contract order
    excerpts = "\n\n".join(f"[Excerpt {i + 1}]\n{c['text']}" for i, c in enumerate(chunks))
    definitions = "\n".join(f"- {k}: {v}" for k, v in DEFINITIONS.items())
    return PROMPT.format(definitions=definitions, excerpts=excerpts, n=len(CLAUSE_TYPES))


def analyze_contract(text, retriever):
    """Extraction for one contract: {clause_type: result dict}."""
    answer = llm.ask_json(build_prompt(retriever.retrieve(text)), ContractAnswer)
    by_type = {a.clause_type.strip().lower(): a for a in answer.clauses}

    results = {}
    for clause in CLAUSE_TYPES:
        a = by_type.get(clause.lower())
        r = {"clause": clause, "found": False, "quote": "", "span": None,
             "made_up": False, "missing_from_answer": a is None}
        if a and a.found and a.quote.strip():
            r["quote"] = a.quote
            span = find_quote(a.quote, text)                # step 5: quote check
            if span:
                r.update(found=True, span=list(span))
            else:
                r["made_up"] = True                         # thrown out, counted
        results[clause] = r
    return results


# ---------------------------------------------------------------- step 6 scoring
def overlaps(span, gold):
    s, e = span
    return any(s < ge and gs < e for gs, ge in gold)


def score(rows):
    import pandas as pd
    df = pd.DataFrame(rows)
    out = []
    for clause, g in df.groupby("clause"):
        present, absent = g[g.gold_present], g[~g.gold_present]
        said = g[g.found]
        out.append({
            "clause": clause,
            "precision": round(said.correct.mean(), 2) if len(said) else None,
            "recall": round(present.correct.mean(), 2) if len(present) else None,
            "absent_acc": round((~absent.found).mean(), 2) if len(absent) else None,
            "made_up_rate": round(g.made_up.sum() / max(1, (g.found | g.made_up).sum()), 2),
            "n_present": len(present), "n_absent": len(absent),
        })
    table = pd.DataFrame(out).set_index("clause").sort_values("recall")
    overall = {
        "precision": float(round(df[df.found].correct.mean(), 2)),
        "recall": float(round(df[df.gold_present].correct.mean(), 2)),
        "absent_acc": float(round((~df[~df.gold_present].found).mean(), 2)),
        "made_up_rate": float(round(df.made_up.sum() / max(1, (df.found | df.made_up).sum()), 2)),
    }
    return table, overall


if __name__ == "__main__":
    from retrieval import Retriever

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--n", type=int, default=20, help="number of dev contracts")
    ap.add_argument("--out", default=None, help="save every answer as JSONL")
    args = ap.parse_args()

    d = json.load(open(os.path.join(args.data, "CUADv1.json")))["data"]
    dev = set(json.load(open(os.path.join(args.data, "split.json")))["dev"])
    docs = {x["title"]: x for x in d if x["title"] in dev}     # dev only
    titles = sorted(docs)[: args.n]

    print(f"LLM: {llm.BACKEND} / {llm.model_name()}")
    retriever = Retriever()
    rows, t0 = [], time.time()
    for i, title in enumerate(titles):
        p = docs[title]["paragraphs"][0]
        text = p["context"]
        gold = {qa["id"].split("__")[-1]:
                [(a["answer_start"], a["answer_start"] + len(a["text"])) for a in qa["answers"]]
                for qa in p["qas"] if not qa["is_impossible"]}
        for clause, r in analyze_contract(text, retriever).items():
            r["contract"] = title
            r["gold_present"] = clause in gold
            r["correct"] = bool(r["found"] and clause in gold and overlaps(r["span"], gold[clause]))
            rows.append(r)
        print(f"{i + 1}/{len(titles)} {title[:70]}", flush=True)

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    table, overall = score(rows)
    print(table.to_string())
    print("\nOverall:", overall)
    s = llm.STATS
    print(f"\n{len(titles)} contracts in {time.time() - t0:.0f}s | LLM calls {s['calls']} "
          f"(+{s['cached']} from cache) | {s['input_tokens']:,} in / {s['output_tokens']:,} out tokens | "
          f"{sum(r['missing_from_answer'] for r in rows)} clause types missing from answers")
