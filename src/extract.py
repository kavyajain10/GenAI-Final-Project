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

# Labeling guide per clause type: (CUAD's question, what counts, what does not).
# Definitions follow CUAD's category descriptions; the include/exclude notes come
# from reading the dev-set gold answers (e.g. CUAD almost never labels generic
# "Sections X, Y survive termination" lists as Post-Termination Services).
GUIDE = {
    "Termination For Convenience": (
        "Can a party terminate the contract without cause, solely by giving notice and/or waiting a period?",
        "termination 'for any reason', 'without cause', 'for convenience', or 'at any time upon N days notice', where no event or condition has to happen first.",
        "termination that depends on a specific event or condition, even if 'in its sole discretion': breach, insolvency, change of control, non-payment, failure to agree on a statement of work or price, a regulatory action, a third party's decision, a missed milestone or target; non-renewal at the end of a term."),
    "Post-Termination Services": (
        "Is a party subject to obligations after termination or expiration, such as transition, payment, transfer of IP, wind-down, last-buy or similar commitments?",
        "a continuing business relationship or commercial right after the contract ends: transition or changeover assistance, sell-off of remaining inventory, payments or commissions still owed on orders after termination, licences that continue after expiration, purchase options exercised after termination (including options to buy inventory or supplies), keeping and allowing audit of records for N years after, keeping insurance for N years after, continuing to provide services or allow use of facilities for a period after expiry, completing open orders, assigning or winding down customer contracts, assigning third-party agreements or regulatory filings back.",
        "simple clean-up duties: returning or destroying documents, materials, work product or confidential information; ceasing to use the other party's name, marks or likeness; paying debts, liquidating or winding up, or distributing assets when a joint venture or partnership dissolves; who owns or may dispose of property after the contract ends (unless one party must transfer it to the other, or may keep selling it); payments or rights that accrued BEFORE termination surviving; a generic list of sections that 'survive termination' (survival lists are almost never labelled); confidentiality, indemnity or other obligations simply continuing; ceasing to use names, marks or logos; the right to terminate itself. When in doubt, found=false."),
    "Exclusivity": (
        "Is there an exclusive dealing commitment with the counterparty?",
        "appointing an exclusive (or 'sole and exclusive') distributor, agent, supplier, sponsor or licensee; granting an EXCLUSIVE licence or exclusive right; buying all requirements from one party, or promising to buy or procure the products only from the other party ('shall not purchase from any other source'); a party promising not to sell, license or provide the same goods/services/rights to any third party; being the exclusive sponsor or advertiser in a category; rules on keeping or losing exclusivity (e.g. if targets are missed).",
        "statements that the relationship is NON-exclusive or that a party MAY deal with others (that is the opposite of exclusivity); 'exclusive' or 'exclusively' describing something else: the purpose of a venture, who has authority to act or sign, exclusive jurisdiction or venue, an exclusive remedy, a party's exclusive property or ownership; 'preferred' supplier or partner status with no promise to avoid others; 'sole responsibility' for a task; a party agreeing not to develop or sell competing products itself (that is Non-Compete)."),
    "Renewal Term": (
        "What is the renewal term after the initial term expires, including automatic extensions and extensions at one party's option?",
        "'shall automatically renew for successive one-year terms', 'continue from year to year', 'Distributor has the option to renew for 3 years', extension periods.",
        "the initial term alone with no renewal or extension; renewal only by signing a new agreement."),
    "Insurance": (
        "Must one party maintain insurance for the benefit of the counterparty?",
        "required coverage types or limits, naming the other party as additional insured, certificates of insurance.",
        "a party's own optional insurance; insurance mentioned only inside an indemnity clause without a requirement to carry it."),
    "Minimum Commitment": (
        "Is there a minimum order size, minimum amount or minimum units per period that one party must buy, pay or achieve?",
        "minimum purchase or order quantities, annual minimum payments or royalties, minimum fees or charges, sales targets or quotas the party must meet (often with termination if missed); guaranteed minimum deliveries ('a guaranteed minimum of 3,000,000 impressions per month', 'not less than ten programs at all times'); 'no less than' / 'at least' amounts a party must buy, pay, spend or supply; minimum payment schedules or tables; paying a fee for a minimum number of months. The word 'minimum' is often absent.",
        "forecasts that are not binding; maximum quantities; prices alone."),
    "Ip Ownership Assignment": (
        "Does intellectual property created by one party become the property of the counterparty, under the contract or upon certain events?",
        "something one party creates or holds (inventions, improvements, work product, web pages, data, copyrights, regulatory filings) becomes owned by, or must be assigned to, the OTHER party: 'hereby assigns all right, title and interest', work made for hire, 'shall be owned exclusively by Company', 'will assign the IND to'.",
        "a licence (use rights) without ownership transfer; a party keeping or confirming ownership of its OWN IP, names or trademarks, including goodwill in a party's marks 'inuring to' or 'vesting in' that same party; employee invention-assignment policies inside one party; assignment of the contract itself (Anti-Assignment); records, data or materials simply being 'the property of' a party; WHEREAS recitals; each party keeping its own improvements or developments."),
    "Change Of Control": (
        "Can a party terminate, or is consent or notice required, if the counterparty undergoes a change of control (merger, stock sale, sale of all or substantially all assets)?",
        "termination rights or consent/notice duties triggered by merger, acquisition, change of ownership or control.",
        "ordinary assignment consent with no mention of merger/control (that is Anti-Assignment)."),
    "Non-Compete": (
        "Is a party restricted from competing with the counterparty, or from operating in a certain geography, business or technology sector?",
        "any restriction on a party's own competitive activity, even narrow ones: not selling competing products, not researching/developing/commercializing products in a field or directed to a target (even independently), not running ads for or promoting the other party's competitors, not being associated with or endorsing a competitor's product, not selling to the other party's customers in a territory after termination, not dealing with or selling data to the other party's named competitors, not entering a competing transaction in a field. These are often short and specific: flag them.",
        "the exclusive appointment itself (Exclusivity); non-solicitation of employees; confidentiality. A clause can be both Exclusivity and Non-Compete."),
    "Uncapped Liability": (
        "Is a party's liability uncapped for a breach, including uncapped liability for a particular type of breach such as IP infringement or breach of confidentiality?",
        "carve-outs from a limitation of liability: 'the foregoing limitation shall not apply to indemnification, confidentiality, gross negligence or wilful misconduct'.",
        "a contract that simply has no liability cap; the cap itself (that is Cap On Liability). The same sentence can count for both types."),
    "Notice Period To Terminate Renewal": (
        "What notice period is required to stop the contract from renewing?",
        "'unless either party gives written notice of non-renewal at least 90 days before the end of the then-current term'.",
        "notice periods for termination for convenience or breach."),
    "Governing Law": (
        "Which state's or country's law governs the interpretation of the contract?",
        "'governed by and construed in accordance with the laws of ...'.",
        "venue/jurisdiction or arbitration-location clauses that do not name the governing law."),
    "Cap On Liability": (
        "Does the contract cap liability for breach, including a maximum amount of recovery, a time limit to bring claims, or an exclusion of damage types?",
        "'in no event shall liability exceed the fees paid'; 'neither party shall be liable for indirect, incidental, special or consequential damages or lost profits' (THIS COUNTS); deadlines to bring claims.",
        "indemnity obligations themselves; warranty disclaimers that do not limit damages."),
    "Anti-Assignment": (
        "Is consent or notice required if a party assigns the contract to a third party?",
        "'may not assign or transfer this Agreement without the prior written consent of the other party', notice-of-assignment duties.",
        "assignment of IP ownership (Ip Ownership Assignment)."),
    "Liquidated Damages": (
        "Does the contract award liquidated damages for breach, or a fee upon termination?",
        "'liquidated damages', termination or early-cancellation fees ('agrees to pay a cancellation fee of $5,000 per month remaining'), fixed amounts or percentages payable on breach or 'as a penalty', service credits for missing deadlines or service levels, how a termination fee is calculated, and caps on these amounts.",
        "ordinary payment obligations or refunds; general damages."),
}
DEFINITIONS = {k: v[0] for k, v in GUIDE.items()}
CLAUSE_TYPES = list(DEFINITIONS)


class ClauseAnswer(BaseModel):
    clause_type: str
    found: bool
    quotes: list[str]     # 1-3 exact passages from the excerpts, [] if not found


MAX_QUOTES = 3


class ContractAnswer(BaseModel):
    clauses: list[ClauseAnswer]


PROMPT = """You are a careful contract analyst labeling clauses the way the CUAD dataset does. For EACH clause type below, decide whether the excerpts contain that clause.

Clause types:
{definitions}

Excerpts (the most relevant parts of one contract, in contract order):
{excerpts}

Rules:
1. Return one entry for each of the {n} clause types, using the names exactly as written above.
2. found=true only if an excerpt clearly contains the clause as defined, using the Counts / Does not count notes. If unsure, found=false.
3. One passage can count for more than one clause type (e.g. a liability clause can be both Cap On Liability and Uncapped Liability). Quote it for each.
4. A clause type is often spread over several places (e.g. a termination fee and how it is calculated, or several post-termination duties). Give up to 3 quotes per clause type, the strongest first: one quote per separate passage. Do not pad with weak matches.
5. Each quote must be copied character for character from ONE excerpt: same words, same order, same capitalization, no paraphrase, no "...", no words added or dropped, no [Excerpt N] label. Quote the 1 to 3 sentences that make up the clause, not the whole excerpt, and do not join text from different excerpts.
6. If the clause is not there: found=false and quotes=[].
7. Before marking found=true, check that the passage actually answers that clause type's question. A passage that only shares a word with it ('exclusive', 'terminate', 'minimum', 'compete', 'survive') is not enough."""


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
    definitions = "\n".join(
        f"- {k}: {q}\n    Counts: {inc}\n    Does not count: {exc}"
        for k, (q, inc, exc) in GUIDE.items())
    return PROMPT.format(definitions=definitions, excerpts=excerpts, n=len(CLAUSE_TYPES))


def analyze_contract(text, retriever):
    """Extraction for one contract: {clause_type: result dict}."""
    answer = llm.ask_json(build_prompt(retriever.retrieve(text)), ContractAnswer)
    by_type = {a.clause_type.strip().lower(): a for a in answer.clauses}

    results = {}
    for clause in CLAUSE_TYPES:
        a = by_type.get(clause.lower())
        r = {"clause": clause, "found": False, "quote": "", "span": None,
             "quotes": [], "spans": [], "quotes_given": 0, "quotes_fake": 0,
             "made_up": False, "missing_from_answer": a is None}
        given = [q for q in (a.quotes if a and a.found else []) if q.strip()][:MAX_QUOTES]
        for q in given:
            span = find_quote(q, text)                      # step 4: quote check
            if span:
                r["quotes"].append(q)
                r["spans"].append(list(span))
            else:
                r["quotes_fake"] += 1                       # thrown out, counted
        r["quotes_given"] = len(given)
        if r["quotes"]:
            r.update(found=True, quote=r["quotes"][0], span=r["spans"][0])
        elif given:
            r.update(made_up=True, quote=given[0])          # every quote was made up
        results[clause] = r
    return results


# ---------------------------------------------------------------- step 6 scoring
def overlaps(span, gold):
    s, e = span
    return any(s < ge and gs < e for gs, ge in gold)


def is_correct(r, gold):
    """found, CUAD has the clause, and ANY returned quote overlaps CUAD's text.
    gold: {clause_type: [(start, end), ...]}."""
    spans = r.get("spans") or ([r["span"]] if r.get("span") else [])
    return bool(r["found"] and r["clause"] in gold and any(overlaps(s, gold[r["clause"]]) for s in spans))


def made_up_rate(g):
    """Share of quotes that failed the quote check (per quote when several are given)."""
    if "quotes_given" in g and g.quotes_given.notna().any():
        return round(g.quotes_fake.fillna(0).sum() / max(1, g.quotes_given.fillna(0).sum()), 2)
    return round(g.made_up.sum() / max(1, (g.found | g.made_up).sum()), 2)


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
            "made_up_rate": made_up_rate(g),
            "n_present": len(present), "n_absent": len(absent),
        })
    table = pd.DataFrame(out).set_index("clause").sort_values("recall")
    overall = {
        "precision": float(round(df[df.found].correct.mean(), 2)),
        "recall": float(round(df[df.gold_present].correct.mean(), 2)),
        "absent_acc": float(round((~df[~df.gold_present].found).mean(), 2)),
        "made_up_rate": float(made_up_rate(df)),
    }
    return table, overall


if __name__ == "__main__":
    from retrieval import Retriever

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--n", type=int, default=20, help="number of dev contracts")
    ap.add_argument("--start", type=int, default=0, help="skip the first START dev contracts (tune on 50-99, report on 0-49)")
    ap.add_argument("--out", default=None, help="save every answer as JSONL")
    args = ap.parse_args()

    d = json.load(open(os.path.join(args.data, "CUADv1.json")))["data"]
    dev = set(json.load(open(os.path.join(args.data, "split.json")))["dev"])
    docs = {x["title"]: x for x in d if x["title"] in dev}     # dev only
    titles = sorted(docs)[args.start: args.start + args.n]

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
            r["correct"] = is_correct(r, gold)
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
