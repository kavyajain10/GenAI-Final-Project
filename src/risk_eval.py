"""Step 9: check AI #2's risk levels against our own hand labels (no LLM calls).

Three commands, run from the repo root:

  # 1. Numbers for the report: how many Low / Medium / High per clause type
  python src/risk_eval.py summary --rated results/rate_test.jsonl

  # 2. Make a BLIND labelling sheet (the AI's levels are NOT in it)
  python src/risk_eval.py sheet --rated results/rate_test.jsonl \
      --extract results/final_test_pipeline.jsonl --per-type 3 --out results/risk_hand_labels.csv
  #    Open the CSV in Excel / Google Sheets. Each person fills their own column
  #    (label_kavya, label_arnav, label_sophia) with Low, Medium or High, using
  #    notes/risk_rubric.md, judging risk for the party named in "judge_for".
  #    Save it again as CSV with the same name.

  # One row per contract: score + level for each party and the top 3 risky clauses
  python src/risk_eval.py contracts --rated results/rate_test.jsonl --out results/contract_risk_test.csv

  # ALL 510 contracts in two CSVs (every found clause scored + one overall score per contract)
  python src/risk_eval.py all
  #  -> results/risk_all_clauses.csv   one row per found clause per party
  #  -> results/risk_all_contracts.csv one row per contract (both parties)

  # 3. Agreement between us and the AI
  python src/risk_eval.py score --rated results/rate_test.jsonl --labels results/risk_hand_labels.csv
"""
import argparse
import collections
import csv
import json
import os
import random

LEVELS = ["Low", "Medium", "High"]
LABELLERS = ["label_kavya", "label_arnav", "label_sophia"]


def load_rated(path):
    return {r["contract"]: r for r in map(json.loads, open(path))}


# ------------------------------------------------------------------ summary
def cmd_summary(args):
    rated = load_rated(args.rated)
    per_type = collections.defaultdict(collections.Counter)
    overall = collections.Counter()
    unclear = total = all_unclear = 0
    invalid = sum(len(r["invalid_answers"]) for r in rated.values())
    for r in rated.values():
        for side in ("party_a", "party_b"):
            rep = r["report"][side]
            overall[rep["overall_level"]] += 1
            for ct, c in rep["clauses"].items():
                per_type[ct][c["level"]] += 1
        for facts in r["ai_answers"].values():
            vals = list(facts.values())
            total += len(vals)
            unclear += sum(v == "unclear" for v in vals)
            all_unclear += bool(vals) and all(v == "unclear" for v in vals)

    out = os.path.splitext(args.rated)[0] + "_summary.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clause_type", "scored_clauses_both_sides"] + [f"{lv}_%" for lv in LEVELS])
        print(f"{'clause type':40s} {'n':>4}  " + "  ".join(f"{lv:>6}" for lv in LEVELS))
        for ct in sorted(per_type):
            c = per_type[ct]
            n = sum(c.values())
            pct = [round(100 * c[lv] / n) for lv in LEVELS]
            w.writerow([ct, n] + pct)
            print(f"{ct:40s} {n:>4}  " + "  ".join(f"{p:>5}%" for p in pct))
        n = sum(overall.values())
        w.writerow(["WHOLE CONTRACT (overall level)", n] + [round(100 * overall[lv] / n) for lv in LEVELS])
    print(f"\nWhole-contract level ({n} = contracts x 2 sides): "
          + ", ".join(f"{lv} {100 * overall[lv] / n:.0f}%" for lv in LEVELS))
    print(f"Answers 'unclear': {100 * unclear / max(total, 1):.1f}% | clauses with every answer unclear: "
          f"{all_unclear} | answers not in the option list: {invalid}")
    print(f"Saved {out}")


# ------------------------------------------------------------------ contracts
def cmd_contracts(args):
    rated = load_rated(args.rated)
    cols = ["contract", "contract_type"]
    for side in ("party_a", "party_b"):
        cols += [f"{side}_name", f"{side}_score", f"{side}_level", f"{side}_high", f"{side}_medium",
                 f"{side}_low", f"{side}_top_clauses", f"{side}_missing_warnings"]
    rows = []
    for t, r in sorted(rated.items()):
        row = {"contract": t, "contract_type": r["contract_type"]}
        for side in ("party_a", "party_b"):
            rep = r["report"][side]
            top = sorted(rep["clauses"].items(), key=lambda kv: -kv[1]["score"])[:3]
            row.update({
                f"{side}_name": r["party_names"][side],
                f"{side}_score": rep["overall_score"],
                f"{side}_level": rep["overall_level"],
                f"{side}_high": rep["counts"]["High"],
                f"{side}_medium": rep["counts"]["Medium"],
                f"{side}_low": rep["counts"]["Low"],
                f"{side}_top_clauses": " | ".join(f"{ct} {c['level']} {c['score']} ({c['explanation']})"
                                                  for ct, c in top),
                f"{side}_missing_warnings": "; ".join(m["clause_type"] for m in rep["missing"]
                                                      if m["flag"].startswith("warn")),
            })
        rows.append(row)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    lv = collections.Counter(r[f"{s}_level"] for r in rows for s in ("party_a", "party_b"))
    print(f"Saved {len(rows)} contracts to {args.out} | party levels: "
          + ", ".join(f"{k} {lv[k]}" for k in LEVELS))


# ------------------------------------------------------------------ all contracts
ALL_SETS = [  # rated file, extraction file (AI #1, prompt v6), which contracts
    ("results/rate_dev0_49.jsonl", "results/extract_dev50_v6.jsonl", "dev 0-49 (prompt checks)"),
    ("results/rate_dev50_99.jsonl", "results/extract_tune_v6.jsonl", "dev 50-99 (prompt tuning)"),
    ("results/rate_unseen_dev.jsonl", "results/final_unseen_dev_pipeline.jsonl", "dev 100-409 (unseen)"),
    ("results/rate_test.jsonl", "results/final_test_pipeline.jsonl", "test"),
]


def cmd_all(args):
    clause_rows, contract_rows, problems = [], [], []
    for rated_path, ext_path, set_name in ALL_SETS:
        if not os.path.exists(rated_path):
            raise SystemExit(f"Missing {rated_path}: run rate.py for {set_name} first.")
        rated = load_rated(rated_path)
        found = collections.defaultdict(dict)
        for row in map(json.loads, open(ext_path)):
            if row.get("found"):
                found[row["contract"]][row["clause"]] = [q for q in (row.get("quotes") or [row.get("quote", "")]) if q.strip()]
        n_found = sum(len(v) for t, v in found.items() if t in rated)
        n_scored = 0
        for t, r in sorted(rated.items()):
            row = {"contract": t, "set": set_name, "contract_type": r["contract_type"],
                   "clauses_found": len(found[t])}
            for side in ("party_a", "party_b"):
                rep = r["report"][side]
                scores = [c["score"] for c in rep["clauses"].values()]
                if side == "party_a":
                    n_scored += len(rep["clauses"])
                    lost = set(found[t]) - set(rep["clauses"])
                    problems += [f"{t}: {ct} found but not scored" for ct in lost]
                for ct, c in sorted(rep["clauses"].items(), key=lambda kv: -kv[1]["score"]):
                    clause_rows.append({
                        "contract": t, "set": set_name, "contract_type": r["contract_type"], "side": side,
                        "party": r["party_names"][side], "clause_type": ct, "score": c["score"],
                        "level": c["level"], "why": c["explanation"],
                        "unclear_answers": ", ".join(c["unclear"]),
                        "ai_answers": json.dumps(r["ai_answers"].get(ct, {})),
                        "clause_text": " ... ".join(found[t].get(ct, []))})
                top = sorted(rep["clauses"].items(), key=lambda kv: -kv[1]["score"])[:3]
                row.update({
                    f"{side}_name": r["party_names"][side],
                    f"{side}_score": rep["overall_score"],
                    f"{side}_level": rep["overall_level"],
                    f"{side}_mean_all_clauses": round(sum(scores) / len(scores), 2) if scores else 0.0,
                    f"{side}_high": rep["counts"]["High"],
                    f"{side}_medium": rep["counts"]["Medium"],
                    f"{side}_low": rep["counts"]["Low"],
                    f"{side}_top_clauses": " | ".join(f"{ct} {c['level']} {c['score']}" for ct, c in top),
                    f"{side}_missing_warnings": "; ".join(m["clause_type"] for m in rep["missing"]
                                                          if m["flag"].startswith("warn"))})
            contract_rows.append(row)
        print(f"{set_name:28s} {len(rated):>4} contracts | {n_found:>5} clauses found | {n_scored:>5} scored")
    for path, rows in (("results/risk_all_clauses.csv", clause_rows), ("results/risk_all_contracts.csv", contract_rows)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"Saved {len(rows)} rows to {path}")
    print("Every found clause has a score." if not problems else "NOT SCORED:\n  " + "\n  ".join(problems))
    lv = collections.Counter(r[f"{s}_level"] for r in contract_rows for s in ("party_a", "party_b"))
    print("Contract levels (both parties): " + ", ".join(f"{k} {lv[k]}" for k in LEVELS))


# ------------------------------------------------------------------ sheet
def cmd_sheet(args):
    rated = load_rated(args.rated)
    quotes = collections.defaultdict(dict)
    for row in map(json.loads, open(args.extract)):
        if row.get("found"):
            qs = row.get("quotes") or [row.get("quote", "")]
            quotes[row["contract"]][row["clause"]] = [q for q in qs if q and q.strip()]

    rng = random.Random(args.seed)
    by_type = collections.defaultdict(list)
    for t, r in sorted(rated.items()):
        for ct in r["ai_answers"]:
            if quotes[t].get(ct):
                by_type[ct].append(t)

    rows = []
    for ct in sorted(by_type):
        picks = rng.sample(by_type[ct], min(args.per_type, len(by_type[ct])))
        for t in picks:
            side = rng.choice(["party_a", "party_b"])
            r = rated[t]
            rows.append({"id": len(rows) + 1, "contract": t, "clause_type": ct,
                         "contract_type": r["contract_type"], "side": side,
                         "judge_for": r["party_names"][side],
                         "other_party": r["party_names"]["party_b" if side == "party_a" else "party_a"],
                         "clause_text": "\n---\n".join(quotes[t][ct]),
                         **{k: "" for k in LABELLERS}, "reason": ""})
    rng.shuffle(rows)                      # so the same clause type is not all in a row
    for i, r in enumerate(rows, 1):
        r["id"] = i
    if os.path.exists(args.out) and not args.force:
        raise SystemExit(f"{args.out} already exists (it may hold labels). Use --force to overwrite.")
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} clauses to {args.out} ({len(by_type)} clause types). "
          "The AI's levels are not in the sheet: label before looking at them.")


# ------------------------------------------------------------------ score
def norm(v):
    v = (v or "").strip().lower()
    return {"l": "Low", "low": "Low", "m": "Medium", "med": "Medium", "medium": "Medium",
            "h": "High", "high": "High"}.get(v)


def cmd_score(args):
    rated = load_rated(args.rated)
    rows = list(csv.DictReader(open(args.labels, encoding="utf-8-sig")))
    idx = {lv: i for i, lv in enumerate(LEVELS)}
    stats = collections.defaultdict(lambda: [0, 0, 0])       # who -> [exact, within one, n]
    per_type = collections.defaultdict(lambda: [0, 0])        # clause type -> [majority == AI, n]
    confusion = collections.Counter()
    pair = collections.Counter()
    lines = []

    for row in rows:
        ai = rated[row["contract"]]["report"][row["side"]]["clauses"][row["clause_type"]]["level"]
        labels = {k: norm(row.get(k)) for k in LABELLERS if norm(row.get(k))}
        for k, lv in labels.items():
            s = stats[k]
            s[0] += lv == ai
            s[1] += abs(idx[lv] - idx[ai]) <= 1
            s[2] += 1
        names = sorted(labels)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                pair["agree"] += labels[names[i]] == labels[names[j]]
                pair["n"] += 1
        if not labels:
            continue
        votes = collections.Counter(labels.values()).most_common()
        human = votes[0][0] if len(votes) == 1 or votes[0][1] > votes[1][1] else \
            sorted(labels.values(), key=idx.get)[len(labels) // 2]          # tie -> middle label
        stats["team (majority)"][0] += human == ai
        stats["team (majority)"][1] += abs(idx[human] - idx[ai]) <= 1
        stats["team (majority)"][2] += 1
        per_type[row["clause_type"]][0] += human == ai
        per_type[row["clause_type"]][1] += 1
        confusion[(human, ai)] += 1
        if human != ai:
            lines.append(f"  #{row['id']} {row['clause_type']} | {row['judge_for'][:40]} | "
                         f"team {human}, AI {ai} | {row.get('reason', '')[:120]}")

    out = []
    out.append("Agreement with AI #2's risk level")
    for k, (e, w1, n) in stats.items():
        if n:
            out.append(f"  {k:18s} exact {100 * e / n:5.1f}%  within one level {100 * w1 / n:5.1f}%  (n={n})")
    if pair["n"]:
        out.append(f"\nPeople agreeing with each other (same clause): {100 * pair['agree'] / pair['n']:.1f}% "
                   f"of {pair['n']} pairs")
    out.append("\nConfusion (rows = team, columns = AI)")
    out.append("           " + "".join(f"{lv:>8}" for lv in LEVELS))
    for h in LEVELS:
        out.append(f"  {h:8s} " + "".join(f"{confusion[(h, a)]:>8}" for a in LEVELS))
    out.append("\nPer clause type (team majority = AI)")
    for ct in sorted(per_type):
        a, n = per_type[ct]
        out.append(f"  {ct:40s} {a}/{n}")
    out.append(f"\nDisagreements ({len(lines)})")
    out += lines
    text = "\n".join(out)
    print(text)
    path = os.path.splitext(args.labels)[0] + "_agreement.txt"
    open(path, "w").write(text + "\n")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary")
    s.add_argument("--rated", required=True)
    s = sub.add_parser("contracts")
    s.add_argument("--rated", required=True)
    s.add_argument("--out", required=True)
    sub.add_parser("all")
    s = sub.add_parser("sheet")
    s.add_argument("--rated", required=True)
    s.add_argument("--extract", required=True)
    s.add_argument("--per-type", type=int, default=3)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--out", default="results/risk_hand_labels.csv")
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--rated", required=True)
    s.add_argument("--labels", required=True)
    args = ap.parse_args()
    {"summary": cmd_summary, "all": cmd_all, "contracts": cmd_contracts, "sheet": cmd_sheet, "score": cmd_score}[args.cmd](args)
