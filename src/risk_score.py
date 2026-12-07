"""Step 8: rules-based risk scoring. No AI in this file: it only does the maths.

The rules live in src/risk_rubric.json (documented in notes/risk_rubric.md).
For each clause type the AI (src/rate.py) picks one value per parameter. This file
turns those picks into a score:

    clause score = sum(parameter weight x value score)        range 0 to 3
    Low < 1.3 <= Medium < 2.0 <= High                          (bands in the JSON)

Party-relative answers ("party_a", "party_b_home", ...) are scored twice: once from
Party A's side and once from Party B's side, so nobody has to decide whose side we
are on. A value the AI could not decide is "unclear" and scores 1.5 (the middle).

Quick check (no API key needed):  python src/risk_score.py
"""
import json
import os
import re

RUBRIC_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "risk_rubric.json")
_RUBRIC = None


def rubric():
    global _RUBRIC
    if _RUBRIC is None:
        with open(RUBRIC_PATH) as f:
            _RUBRIC = json.load(f)
    return _RUBRIC


# ------------------------------------------------------------ party conversion
def to_ai(value):
    """Rubric value -> what the AI sees: you -> party_a, other -> party_b."""
    v = re.sub(r"(?<![a-z])you(?![a-z])", "party_a", value)
    return re.sub(r"(?<![a-z])other(?![a-z])", "party_b", v)


def from_ai(value, side):
    """AI value -> rubric value for one side ('party_a' or 'party_b')."""
    me, them = ("party_a", "party_b") if side == "party_a" else ("party_b", "party_a")
    v = re.sub(rf"(?<![a-z]){me}(?![a-z])", "you", value)
    return re.sub(rf"(?<![a-z]){them}(?![a-z])", "other", v)


def ai_options(clause_type, param):
    """Allowed answers for one question, as the AI must write them."""
    p = rubric()["clause_types"][clause_type]["parameters"][param]
    names = list(p["values"])
    opts = [to_ai(n) for n in names] if p["party_relative"] else names
    return list(dict.fromkeys(opts)) + ["unclear"]


def facts_for_side(clause_type, ai_facts, side):
    """Convert one clause's AI answers {param: value} to one side's point of view."""
    params = rubric()["clause_types"][clause_type]["parameters"]
    out = {}
    for k, v in ai_facts.items():
        if k in params:
            out[k] = from_ai(v, side) if params[k]["party_relative"] else v
    return out


# ------------------------------------------------------------ scoring
def level_for(score):
    b = rubric()["bands"]
    return "Low" if score < b["low_below"] else ("High" if score >= b["high_from"] else "Medium")


def score_clause(clause_type, facts, contract_type="other"):
    """facts: {param: value} from ONE side's point of view (values use you/other).

    Returns score, level, which override fired (if any), unclear params, and a
    breakdown of points per parameter (largest first) to explain the result.
    """
    R = rubric()
    c = R["clause_types"][clause_type]
    unclear_score = R["unclear_score"]

    for o in c["overrides"]:
        if all(facts.get(k) == v for k, v in o["if"].items()):
            return {"clause_type": clause_type, "score": 0.0, "level": o["level"],
                    "override": o["reason"], "unclear": [], "breakdown": []}

    total, unclear, breakdown = 0.0, [], []
    for name, p in c["parameters"].items():
        value = facts.get(name, "unclear")
        scores = {k: v["score"] for k, v in p["values"].items()}
        scores.update(p.get("by_contract_type", {}).get(contract_type, {}))
        if value not in scores:
            value, s = "unclear", unclear_score
            unclear.append(name)
        else:
            s = scores[value]
        points = round(p["weight"] * s, 3)
        total += points
        breakdown.append({"parameter": name, "value": value, "value_score": s,
                          "weight": p["weight"], "points": points})
    breakdown.sort(key=lambda b: -b["points"])
    total = round(total, 2)
    return {"clause_type": clause_type, "score": total, "level": level_for(total),
            "override": None, "unclear": unclear, "breakdown": breakdown}


def explain(result):
    """One short line for people."""
    if result["override"]:
        return result["override"]
    top = [b for b in result["breakdown"] if b["points"] > 0][:2]
    why = ", ".join(f"{b['parameter']} = {b['value']}" for b in top)
    return f"Main drivers: {why}." if why else "No risky answers."


def score_contract(ai_answers, found_types, contract_type="other"):
    """Score one contract from BOTH sides.

    ai_answers:  {clause_type: {param: AI value}}  for clause types that were found
    found_types: set of clause types the extraction step found in the contract
    Returns {"party_a": report, "party_b": report}.
    """
    R = rubric()
    if contract_type not in R["contract_types"]:
        contract_type = "other"
    reports = {}
    for side in ("party_a", "party_b"):
        clauses = {}
        for ct in R["clause_types"]:
            if ct in found_types:
                facts = facts_for_side(ct, ai_answers.get(ct, {}), side)
                clauses[ct] = score_clause(ct, facts, contract_type)

        # cross-clause rule: notice period only matters if the contract auto-renews
        renewal = ai_answers.get("Renewal Term", {}).get("renewal_type")
        auto = "Renewal Term" in found_types and renewal == "automatic"
        n = "Notice Period To Terminate Renewal"
        if n in clauses and "Renewal Term" in found_types and renewal not in ("automatic", "unclear", None):
            clauses[n].update(score=0.0, level="Low", breakdown=[],
                              override="The contract does not renew automatically, so this notice period carries little risk.")
        for r in clauses.values():
            r["explanation"] = explain(r)

        # missing-clause messages
        missing = []
        for ct, c in R["clause_types"].items():
            if ct in found_types:
                continue
            flag, msg = c["if_missing"]["flag"], c["if_missing"]["message"]
            if flag == "warn_if_auto_renews":
                if auto:
                    missing.append({"clause_type": ct, "flag": "warn", "message": msg})
            elif flag != "none":
                missing.append({"clause_type": ct, "flag": flag, "message": msg})

        # contract summary: average of the three highest clause scores
        scores = sorted((r["score"] for r in clauses.values()), reverse=True)[:3]
        overall = round(sum(scores) / len(scores), 2) if scores else 0.0
        counts = {lv: sum(r["level"] == lv for r in clauses.values()) for lv in ("High", "Medium", "Low")}
        reports[side] = {"contract_type": contract_type, "overall_score": overall,
                         "overall_level": level_for(overall), "counts": counts,
                         "clauses": clauses, "missing": missing}
    return reports


# ------------------------------------------------------------ self-check
if __name__ == "__main__":
    R = rubric()
    for name, c in R["clause_types"].items():
        w = sum(p["weight"] for p in c["parameters"].values())
        assert abs(w - 1) < 1e-9, f"{name} weights sum to {w}"
        for pn, p in c["parameters"].items():
            if p["party_relative"]:          # every you/other value needs its mirror
                for v in p["values"]:
                    mirror = from_ai(to_ai(v), "party_b")
                    assert mirror in p["values"], f"{name}.{pn}: {v} has no mirror {mirror}"

    # 1. Notice: 120 days, either party can stop  -> 0.6*3 + 0 + 0 = 1.80 Medium
    r = score_clause("Notice Period To Terminate Renewal",
                     {"notice_length": "more_than_90_days", "who_can_stop": "both", "narrow_window": "no"})
    assert (r["score"], r["level"]) == (1.8, "Medium"), r
    # 2. Same non-compete, two sides: Party B restricted 2 yrs worldwide
    ai = {"Non-Compete": {"restricted_party": "party_b", "duration": "more_than_one_year_after",
                          "geography": "worldwide_or_unstated", "activity_scope": "entire_business"}}
    rep = score_contract(ai, {"Non-Compete"})
    assert rep["party_b"]["clauses"]["Non-Compete"]["level"] == "High"
    assert rep["party_a"]["clauses"]["Non-Compete"]["level"] == "Low"
    # 3. Unclear counts as 1.5
    r = score_clause("Governing Law", {"law": "unclear", "forum": "unclear"})
    assert r["score"] == 1.5 and r["unclear"] == ["law", "forum"], r
    # 4. Contract type changes a value score (supply: 60 days' notice to you is riskier)
    f = {"who_can_terminate": "other", "notice_to_you": "31_to_90_days", "exit_payment": "no_payment"}
    a = score_clause("Termination For Convenience", f, "services")["score"]
    b = score_clause("Termination For Convenience", f, "supply_distribution")["score"]
    assert (a, b) == (2.1, 2.4), (a, b)
    # 5. Notice period ignored when renewal is not automatic
    ai = {"Renewal Term": {"renewal_type": "mutual_agreement"},
          "Notice Period To Terminate Renewal": {"notice_length": "more_than_90_days"}}
    rep = score_contract(ai, {"Renewal Term", "Notice Period To Terminate Renewal"})
    assert rep["party_a"]["clauses"]["Notice Period To Terminate Renewal"]["level"] == "Low"
    # 6. Governing law is party-relative: Party A's home law is good for A, bad for B
    ai = {"Governing Law": {"law": "party_a_home", "forum": "party_a_home"}}
    rep = score_contract(ai, {"Governing Law"})
    assert rep["party_a"]["clauses"]["Governing Law"]["level"] == "Low"
    assert rep["party_b"]["clauses"]["Governing Law"]["level"] == "High"
    # 7. Missing cap -> warning; missing non-compete -> good news
    flags = {m["clause_type"]: m["flag"] for m in score_contract({}, set())["party_a"]["missing"]}
    assert flags["Cap On Liability"] == "warn" and flags["Non-Compete"] == "good"
    print("risk_score.py: all checks passed")
