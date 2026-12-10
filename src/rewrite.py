"""Step 8b: plain-English explanation + fairer wording for risky clauses.

Runs after the risk score (src/rate.py + src/risk_score.py). For every clause that
is Medium or High for EITHER party, the LLM gets the clause text and the rubric
drivers (the answers that added the most points), and writes:
    why_risky          2-3 plain-English sentences for that party
    suggested_wording  a fairer replacement clause, ready to paste
    what_changed       one line on what was changed

ONE LLM call per contract (all risky clauses, both parties, in one prompt), and it
is cached by llm.py like every other call.

    from rewrite import rewrite_contract
    rewrites = rewrite_contract(rated, extraction)
    rewrites["party_b"]["Non-Compete"]["suggested_wording"]
"""
import os
import re
import sys

from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm
import risk_score as rs

RISKY = ("Medium", "High")
MAX_DRIVERS = 3


class ClauseRewrite(BaseModel):
    item: int                  # the item number from the prompt (used to match answers)
    clause_type: str
    party: str                 # "party_a" or "party_b"
    why_risky: str
    suggested_wording: str
    what_changed: str


class RewriteAnswer(BaseModel):
    rewrites: list[ClauseRewrite]


PROMPT = """You are a contract lawyer helping a business person who is not a lawyer.
A rules-based risk rubric scored the clauses below from one party's side and flagged them as Medium or High risk for that party.
The "risk drivers" are the rubric answers that added the most risk points; they are WHY the clause was flagged.

Party A is {party_a}. Party B is {party_b}. Contract type: {contract_type}.

For EACH item below, write:
1. why_risky: 2 to 3 short plain-English sentences that speak to the flagged party as "you". Explain what the clause makes them do or give up and why that is risky, based on the risk drivers and the clause text. No legal jargon. Do not state facts the clause text does not support.
2. suggested_wording: replacement wording that the flagged party could realistically propose in a negotiation, written as contract text the parties could paste in, using the parties' names.
   - It must LOWER the risk for the flagged party and must never move risk onto them or give the other party more than the original does. Rewrite from the flagged party's side, even when they are the stronger party.
   - Fix the risk drivers (for example: make a one-sided duty mutual, add a cap, time limit, territory limit or notice period, add a reasonableness standard or a way out).
   - Be moderate, not extreme: aim for a middle ground the other side could accept. Shorten or soften numbers part of the way, not to zero. For example, a 10-year term becomes about [6-7] years (not 1), a 3-year non-compete becomes about [1-2] years (not removed), a 180-day notice period becomes about [90] days, a cap of 3 months of fees becomes about [12] months. Keep the other party's legitimate interests where they are reasonable.
   - Keep everything that is not a problem. Keep it about as long as the original, at most 120 words. Put any new number or amount you propose in [square brackets], e.g. [12] months, so the reader knows it is a suggestion.
3. what_changed: one short sentence naming the main changes.

Return exactly one entry per item, in order. Set item to the item number, and copy clause_type and party
(party_a or party_b, nothing else) exactly as written in the item header.

{items}"""


def _value_text(param, value, side, names):
    """Readable answer for one rubric parameter, from `side`'s point of view."""
    if value == "unclear":
        return "unclear (the clause does not say)"
    other_side = "party_b" if side == "party_a" else "party_a"
    if param.get("party_relative"):
        swap = {"you": f"{names[side]} (you)", "other": names[other_side], "both": "both parties"}
        return " ".join(swap.get(w, w) for w in value.split("_"))
    means = param["values"].get(value, {}).get("means", "")
    return f"{value.replace('_', ' ')} ({means})" if means else value.replace("_", " ")


def drivers(clause_type, result, side, names):
    """The rubric answers that pushed a clause's score up, biggest first, as text lines."""
    if result.get("override"):
        return [result["override"]]
    params = rs.rubric()["clause_types"][clause_type]["parameters"]
    out = []
    for b in result.get("breakdown", []):
        if b["points"] <= 0:
            continue
        p = params[b["parameter"]]
        out.append(f"{p['question']} {_value_text(p, b['value'], side, names)} "
                   f"(+{b['points']:.2f} points)")
    return out[:MAX_DRIVERS]


def targets(rated):
    """[(side, clause_type)] for every clause that is Medium or High for that side."""
    return [(side, ct)
            for side in ("party_a", "party_b")
            for ct, r in rated["report"][side]["clauses"].items()
            if r["level"] in RISKY]


def build_prompt(rated, extraction, wanted=None):
    names = rated["party_names"]
    items = []
    for i, (side, ct) in enumerate(wanted if wanted is not None else targets(rated), 1):
        r = rated["report"][side]["clauses"][ct]
        e = extraction.get(ct, {})
        quotes = e.get("quotes") or [e.get("quote", "")]
        passages = "\n".join(f'  "{" ".join(q.split())}"' for q in quotes if q.strip())
        lines = "\n".join(f"  - {d}" for d in drivers(ct, r, side, names)) or "  - (none listed)"
        items.append(
            f"### Item {i}: clause_type: {ct} | party: {side} | party name: {names[side]} | "
            f"risk for this party: {r['level']}, {r['score']} of 3\n"
            f"What this clause type does: {rs.rubric()['clause_types'][ct]['plain']}\n"
            f"Clause text:\n{passages}\nRisk drivers:\n{lines}")
    return PROMPT.format(party_a=names["party_a"], party_b=names["party_b"],
                         contract_type=rated.get("contract_type", "other"),
                         items="\n\n".join(items))


def _side(text):
    m = re.search(r"party_?([ab])\b", text.strip().lower())
    return f"party_{m.group(1)}" if m else None


def _match(ans, wanted):
    """Map the LLM's entries back to (side, clause_type): by item number first, then by
    party + clause type. Models sometimes echo the party's name instead of party_a/party_b."""
    got = {}
    by_key = {}
    for a in ans.rewrites:
        if 1 <= a.item <= len(wanted) and wanted[a.item - 1] not in got:
            got[wanted[a.item - 1]] = a
        else:
            by_key[(_side(a.party), a.clause_type.strip().lower())] = a
    for side, ct in wanted:
        if (side, ct) not in got and (side, ct.lower()) in by_key:
            got[(side, ct)] = by_key[(side, ct.lower())]
    return got


def rewrite_contract(rated, extraction):
    """rated: output of rate.rate_contract(); extraction: output of extract.analyze_contract().

    Returns {"party_a": {clause_type: {...}}, "party_b": {...}}. No LLM call if nothing is
    risky. If the answer skips some clauses, ONE more call asks for just those. Clauses
    still missing after that are simply absent (the app says so on the card).
    """
    out = {"party_a": {}, "party_b": {}}
    wanted = targets(rated)
    got = {}
    for _ in range(2):                                 # first call + at most one retry
        todo = [w for w in wanted if w not in got]
        if not todo:
            break
        ans = llm.ask_json(build_prompt(rated, extraction, todo), RewriteAnswer)
        got.update(_match(ans, todo))
    for (side, ct), a in got.items():
        out[side][ct] = {"why_risky": a.why_risky.strip(),
                         "suggested_wording": a.suggested_wording.strip(),
                         "what_changed": a.what_changed.strip()}
    return out
