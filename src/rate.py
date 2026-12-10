"""Steps 7-8: AI #2 (rating) + rules-based risk score.

Takes the clauses found by AI #1 (src/extract.py) and asks the SAME model, in ONE
extra call per contract, to answer short multiple-choice questions about each clause
(the questions come from src/risk_rubric.json). The AI only picks answers; the score
is computed by src/risk_score.py, from both parties' sides.

    contract -> retrieval -> AI #1 extract (quotes) -> quote check
             -> AI #2 rate (this file: picks answers) -> risk_score.py (maths) -> report

Run from the repo root (needs GEMINI_API_KEY in .env, see src/llm.py):

  # 1. Re-use extraction results you already have (no new extraction calls):
  python src/rate.py --extract results/extract_dev50_v3_newret.jsonl --n 5 --out results/rate_dev5.jsonl

  # 2. FINAL run on the 100 test contracts (only once the rubric and bands are frozen):
  python src/rate.py --extract results/final_test_pipeline.jsonl --final-test --n 100 --quiet --out results/rate_test.jsonl

  # 3. Any contract as a .txt file (runs retrieval + extraction + rating):
  python src/rate.py --file path/to/contract.txt

Each contract costs 1 call here (2 in total with extraction). Answers are cached by
llm.py, so re-running is free. Never run on the test split while tuning.
"""
import argparse
import json
import os
import re
import sys

from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm
import risk_score as rs


class Answer(BaseModel):
    parameter: str
    value: str


class ClauseFacts(BaseModel):
    clause_type: str
    answers: list[Answer]


class RateAnswer(BaseModel):
    party_a_name: str
    party_b_name: str
    contract_type: str
    clauses: list[ClauseFacts]


PROMPT = """You are a careful contract analyst. Below are the opening of one contract and some clauses taken from it.

Party A is the FIRST party named in the opening of the contract, Party B is the SECOND.

Do three things:
1. party_a_name and party_b_name: the two parties' names as written in the opening.
2. contract_type: pick one of: {contract_types}
3. For EVERY clause below, answer EVERY question by copying exactly one option from its list.
   - In options, party_a means Party A, party_b means Party B, both means both parties.
   - Answer only from the clause text. If the text does not say, answer "unclear". Do not guess.
   - If a clause has several passages, answer for the passage that matters most.

Opening of the contract:
{opening}

Clauses and questions:
{clauses}"""


def guess_contract_type(title):
    """CUAD titles name the contract type; use it as a fallback."""
    t = title.upper()
    hits = [(t.find(w), name) for name, ct in rs.rubric()["contract_types"].items()
            for w in ct["title_words"] if w in t]
    return min(hits)[1] if hits else "other"          # first contract word in the title wins


CONTEXT_CHARS = 1200      # most surrounding text shown per clause
# Added to the rules only when surrounding text is shown (app and API), so the prompt the
# saved evaluation runs used is unchanged.
CONTEXT_RULES = """   - When a clause has "Surrounding text", use it for details of that SAME clause that the quote leaves out
     (amounts, yearly increases, what happens on a shortfall, the court or venue, notice periods).
   - A minimum such as "at least 90 days" or "not less than 90 days" counts as exactly that number when you
     pick a range (90 days -> the range that includes 90, not "more than 90").
"""
# Clearer wording for a few options, also used only with surrounding text (app and API):
# "at least 90 days" used to land in "over 90 days". The rubric file itself is unchanged.
CONTEXT_MEANS = {
    ("Notice Period To Terminate Renewal", "notice_length"): {
        "30_days_or_less": '30 days or less (including "at least 30 days")',
        "31_to_60_days": '31 to 60 days (including "at least 60 days")',
        "61_to_90_days": '61 to 90 days (including exactly or "at least" 90 days)',
        "more_than_90_days": "more than 90 days (e.g. 120, 180 days, 6 months)",
    },
}


def _paragraphs(text):
    """(start, end) of each blank-line separated paragraph."""
    return [(m.start(), m.end()) for m in re.finditer(r"\S(?:.*?\S)?(?=\n\s*\n|\Z)", text, flags=re.S)]


def surrounding_text(text, spans, limit=CONTEXT_CHARS):
    """The paragraph(s) holding the quotes plus the next paragraph, at most `limit` characters.

    A quote is often one sentence of a longer clause: "Distributor shall buy $4.5M in year 1"
    without the next sentence ("+15% every year") or the next section ("if the minimum is
    missed, Supplier may terminate"). The rater sees this text next to the quote.
    """
    paras = _paragraphs(text)
    picked = []
    for s, e in sorted(spans):
        for i, (ps, pe) in enumerate(paras):
            if ps <= s < pe or (s < ps < e):
                picked += [i, i + 1]
                break
    out, used = [], 0
    for i in sorted(set(picked)):
        if i >= len(paras):
            continue
        ps, pe = paras[i]
        piece = " ".join(text[ps:pe].split())
        if used + len(piece) > limit:
            piece = piece[: max(0, limit - used)]
        if piece:
            out.append(piece)
            used += len(piece)
        if used >= limit:
            break
    return " [...] ".join(out)


def build_prompt(text, quotes_by_type, context_by_type=None):
    R = rs.rubric()
    blocks = []
    for ct, quotes in quotes_by_type.items():
        c = R["clause_types"][ct]
        qs = []
        for pn, p in c["parameters"].items():
            opts = rs.ai_options(ct, pn)
            if p["party_relative"]:
                shown = ", ".join(opts)
            else:
                means = {v: p["values"][v]["means"] for v in opts[:-1]}
                if context_by_type:
                    means.update(CONTEXT_MEANS.get((ct, pn), {}))
                shown = ", ".join(f"{v} ({means[v]})" for v in opts[:-1]) + ", unclear"
            qs.append(f"  - {pn}: {p['question']} Options: {shown}")
        passages = "\n".join(f'  "{q.strip()}"' for q in quotes)
        ctx = (context_by_type or {}).get(ct)
        extra = f"\nSurrounding text:\n  {ctx}" if ctx else ""
        blocks.append(f"### {ct}\nClause text:\n{passages}{extra}\nQuestions:\n" + "\n".join(qs))
    types = ", ".join(f"{k} ({v['means']})" for k, v in R["contract_types"].items())
    prompt = PROMPT
    if context_by_type:
        prompt = prompt.replace("   - If a clause has several passages, answer for the passage that matters most.\n",
                                "   - If a clause has several passages, answer for the passage that matters most.\n"
                                + CONTEXT_RULES)
    return prompt.format(contract_types=types, opening=" ".join(text.split()[:250]),
                         clauses="\n\n".join(blocks))


def rate_contract(text, extraction, title="", context=True):
    """extraction: {clause_type: {"found": bool, "quote": str (or "quotes": [str])}}.

    context=True (the default, used by the app and API) also shows the rater the paragraph
    around each quote and the next paragraph (needs "spans" from extract.analyze_contract).
    rate.py (the evaluation script) uses context=False unless you pass --context, so the
    saved evaluation numbers are reproduced exactly.

    Returns a dict with the AI's raw answers, invalid answers, and the two-sided report.
    """
    quotes_by_type = {}
    for ct, r in extraction.items():
        if ct in rs.rubric()["clause_types"] and r.get("found"):
            qs = r.get("quotes") or [r.get("quote", "")]
            qs = [q for q in qs if q and q.strip()]
            if qs:
                quotes_by_type[ct] = qs
    found = set(quotes_by_type)
    context_by_type = {}
    if context:
        for ct in quotes_by_type:
            spans = [sp for sp in (extraction[ct].get("spans") or []) if sp]
            if spans:
                context_by_type[ct] = surrounding_text(text, spans)

    ai_answers, invalid = {}, []
    names = {"party_a": "Party A", "party_b": "Party B"}
    contract_type = guess_contract_type(title) if title else "other"
    if quotes_by_type:
        ans = llm.ask_json(build_prompt(text, quotes_by_type, context_by_type), RateAnswer)
        names = {"party_a": ans.party_a_name or "Party A", "party_b": ans.party_b_name or "Party B"}
        if (not title or contract_type == "other") and ans.contract_type in rs.rubric()["contract_types"]:
            contract_type = ans.contract_type          # a clear CUAD title wins over the AI
        by_type = {c.clause_type.strip().lower(): c for c in ans.clauses}
        for ct in quotes_by_type:
            c = by_type.get(ct.lower())
            facts = {}
            for pn in rs.rubric()["clause_types"][ct]["parameters"]:
                facts[pn] = "unclear"
            for a in (c.answers if c else []):
                pn, v = a.parameter.strip(), a.value.strip()
                if pn in facts:
                    if v in rs.ai_options(ct, pn):
                        facts[pn] = v
                    else:
                        invalid.append(f"{ct}.{pn}={v}")
            ai_answers[ct] = facts

    report = rs.score_contract(ai_answers, found, contract_type)
    return {"contract": title, "party_names": names, "contract_type": contract_type,
            "ai_answers": ai_answers, "invalid_answers": invalid, "report": report}


def print_report(res):
    for side in ("party_a", "party_b"):
        rep = res["report"][side]
        print(f"\n=== From {res['party_names'][side]}'s side ({side}) | contract type: {rep['contract_type']} | "
              f"overall {rep['overall_level']} ({rep['overall_score']}) | "
              f"High {rep['counts']['High']}, Medium {rep['counts']['Medium']}, Low {rep['counts']['Low']}")
        for ct, r in sorted(rep["clauses"].items(), key=lambda kv: -kv[1]["score"]):
            print(f"  {r['level']:<6} {r['score']:>4}  {ct}: {r['explanation']}")
        for m in rep["missing"]:
            print(f"  [{m['flag']}] {m['clause_type']}: {m['message']}")
    if res["invalid_answers"]:
        print(f"\n  ({len(res['invalid_answers'])} answers not in the option list, scored as unclear)")


def load_extraction_jsonl(path):
    """results/extract_*.jsonl -> {contract: {clause_type: row}}."""
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out.setdefault(r["contract"], {})[r["clause"]] = r
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", help="extraction JSONL from src/extract.py (dev contracts)")
    ap.add_argument("--file", help="a contract as a .txt file")
    ap.add_argument("--data", default="data")
    ap.add_argument("--n", type=int, default=5, help="number of contracts from --extract")
    ap.add_argument("--out", default=None, help="save results as JSONL")
    ap.add_argument("--quiet", action="store_true", help="do not print each report")
    ap.add_argument("--context", action="store_true",
                    help="also show the rater the paragraph around each quote, as the app and API do "
                         "(off by default so the saved evaluation runs are reproduced exactly)")
    ap.add_argument("--final-test", action="store_true",
                    help="rate ONLY the 100 test contracts (final evaluation; rubric and bands must be frozen)")
    args = ap.parse_args()

    results = []
    if args.file:
        from extract import analyze_contract
        from retrieval import Retriever
        text = open(args.file, encoding="utf-8", errors="ignore").read()
        extraction = analyze_contract(text, Retriever())
        res = rate_contract(text, extraction, title="", context=args.context)
        print_report(res)
        results.append(res)
    elif args.extract:
        d = json.load(open(os.path.join(args.data, "CUADv1.json")))["data"]
        texts = {x["title"]: x["paragraphs"][0]["context"] for x in d}
        test = set(json.load(open(os.path.join(args.data, "split.json")))["test"])
        ext = load_extraction_jsonl(args.extract)
        keep = (lambda t: t in test) if args.final_test else (lambda t: t not in test)
        titles = [t for t in sorted(ext) if keep(t)][: args.n]
        if not titles:
            sys.exit("No contracts to rate. Test-set extraction files need --final-test.")
        print(f"LLM: {llm.BACKEND} / {llm.model_name()} | {len(titles)} contracts")
        for i, t in enumerate(titles):
            res = rate_contract(texts[t], ext[t], title=t, context=args.context)
            results.append(res)
            print(f"\n{i + 1}/{len(titles)} {t[:80]}")
            if not args.quiet:
                print_report(res)
    else:
        ap.error("give --extract results/....jsonl or --file contract.txt")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
    s = llm.STATS
    print(f"\nLLM calls {s['calls']} (+{s['cached']} from cache) | {s['input_tokens']:,} in / {s['output_tokens']:,} out tokens")
