"""Step 1: find the chunks most likely to hold each clause type.

Changes from notebooks/02_retrieval.ipynb:
  * Several queries per clause type, written to sound like real CUAD clauses.
    A chunk's score is its best match over that type's queries.
  * Keyword boost is on: a chunk that contains the type's key words gets +BOOST.
  * TOP_K can be set per clause type (weak types get more chunks).

Use from other code:
    from retrieval import Retriever
    r = Retriever()
    chunks = r.retrieve(contract_text)          # {clause_type: [chunk, ...]}

Score on dev contracts (run from the repo root):
    python src/retrieval.py                     # all 410 dev contracts
    python src/retrieval.py --n 50              # first 50, quicker
    python src/retrieval.py --no-keywords       # embeddings only, for comparison
"""
import argparse
import json
import os
import re
import sys

import faiss
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chunking import chunk_contract

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Several phrasings per type. The first is the original query from 02_retrieval.ipynb.
QUERIES = {
    "Termination For Convenience": [
        "Either party may terminate this agreement at any time without cause upon written notice.",
        "This Agreement may be terminated by Company for convenience upon thirty days prior written notice.",
    ],
    "Post-Termination Services": [
        "Obligations that continue after termination or expiration, such as transition services, final payments, return of materials.",
        "Upon termination or expiration of this Agreement, the parties shall continue to perform, sell off remaining inventory, and the following sections shall survive.",
        "For a period of six months following the effective date of termination, Licensee shall have the right to sell off its existing inventory and fulfill outstanding orders.",
        "Upon termination of this Agreement, the provisions of Sections 5, 6 and 9 shall remain in force, and books and records shall be maintained for two years following expiration or termination.",
    ],
    "Exclusivity": [
        "Exclusive dealing: a party must buy or sell only through the other party, or is the exclusive distributor or supplier.",
        "Company appoints Distributor as its sole and exclusive distributor of the Products in the Territory.",
        "During the Term, Company shall not sell the Products to any other distributor or enter into a similar agreement with any third party.",
        "Customer shall purchase all of its requirements for the products exclusively from Supplier.",
        # ~35% of CUAD Exclusivity answers are exclusive licence grants (common in pharma deals).
        "Licensor hereby grants to Licensee an exclusive (even as to Licensor), royalty-bearing license, with the right to sublicense, under the Licensed Patents and Know-How to develop, manufacture and commercialize the Product in the Territory.",
    ],
    "Renewal Term": [
        "This agreement shall automatically renew for successive renewal terms unless either party gives notice of non-renewal.",
        "Thereafter, this Agreement shall be renewed automatically for additional one year periods.",
    ],
    "Insurance": [
        "A party shall maintain insurance coverage, such as general liability insurance, with minimum limits and name the other party as additional insured.",
    ],
    "Minimum Commitment": [
        "Minimum purchase or order quantity, minimum amount or units that must be bought each year or period.",
        "Distributor shall purchase the Annual Minimum Volume of Products in each contract year; failure to meet the minimum purchase requirement allows termination.",
        "Licensee shall pay a minimum annual royalty or minimum guaranteed payment regardless of actual sales.",
        "Reseller must purchase no less than $25,000 worth of Products per quarter, and an annual minimum payment of $250,000 in Year 3.",
        "Distributor agrees to satisfy the annual and quarterly sales targets set forth in the Appendix; if Distributor fails to meet the minimum, Company may terminate.",
        # Only ~60% of CUAD answers say "minimum"; these cover the other common wordings.
        "If Distributor's annual net sales do not meet the revenue forecast or performance target for the year, Company may terminate this Agreement or convert the appointment to non-exclusive.",
        "Licensee shall spend at least $500,000 per year on marketing and promotion of the Products, and shall use at least the following minimum level of resources.",
        "Each Station shall broadcast an average of at least ten promotional announcements per day and shall provide not less than 2.0 mbps of capacity.",
        "At least fifty percent of all transactions processed shall be settled through the Bank, and Customer shall order not less than a specified percentage of its requirements.",
    ],
    "Ip Ownership Assignment": [
        "Intellectual property, work product and inventions created shall be owned by and assigned to the other party.",
        "Contractor hereby irrevocably assigns to Company all right, title and interest in and to all work product, including all copyrights, patents and inventions.",
        "All deliverables shall be considered works made for hire and shall be the sole and exclusive property of Company.",
        "Any invention, discovery, improvement or other intellectual property made, conceived or reduced to practice by Supplier in connection with this Agreement shall be owned by Customer.",
        "Assignor hereby assigns, transfers and conveys to Assignee all of Assignor's right, title and interest in, to and under the intellectual property, and shall execute any documents necessary to effect the assignment.",
    ],
    "Change Of Control": [
        "If a party undergoes a change of control, merger, or sale of its assets, the other party may terminate or must consent.",
    ],
    "Non-Compete": [
        "A party shall not compete with the other party or engage in a competing business in a territory or field.",
        "During the term and for two years thereafter, neither party shall directly or indirectly engage in, own, manage or have any interest in any business that competes with the business of the other party.",
        "Company shall not manufacture, market or sell any product that competes with the Products, and shall not promote or endorse a competitor.",
        "You shall not divert any business or customer to a competitor or solicit customers in the Restricted Territory.",
    ],
    "Uncapped Liability": [
        "Limitations of liability shall not apply to breaches of confidentiality, indemnification, gross negligence or willful misconduct.",
        "The foregoing limitation of liability does not apply to a party's indemnification obligations or breach of confidentiality.",
    ],
    "Notice Period To Terminate Renewal": [
        "Either party may prevent renewal by giving written notice of non-renewal at least ninety days before the end of the then-current term.",
    ],
    "Governing Law": [
        "This agreement shall be governed by and construed in accordance with the laws of the State of New York.",
        "This Agreement is governed by the laws of England, without regard to its conflict of laws rules, and the parties submit to the jurisdiction of its courts.",
    ],
    "Cap On Liability": [
        "In no event shall either party's aggregate liability under this agreement exceed the total fees paid in the twelve months preceding the claim.",
        "In no event shall either party be liable for any indirect, incidental, special or consequential damages, including lost profits.",
    ],
    "Anti-Assignment": [
        "Neither party may assign or transfer this agreement or its rights without the prior written consent of the other party.",
    ],
    "Liquidated Damages": [
        "A party shall pay liquidated damages or a termination fee as a reasonable estimate of loss and not as a penalty.",
        "If Supplier fails to meet the service level or delivery date, a penalty or credit of a percentage of the monthly fees shall be applied.",
        "Upon early termination, Customer shall pay a termination fee equal to the remaining payments due for the term.",
    ],
}

KEYWORDS = {
    "Non-Compete": r"\bcompet(e|es|ing|ition|itive|itor|itors)\b",
    # Skip "non-exclusive", "exclusive remedy/jurisdiction", "exclusive of taxes" and
    # "sole discretion/cost/expense": they appear in most contracts and drown out real hits.
    # Dev (410): r@5 0.77 -> 0.88 together with the exclusive-licence query (held-out half 0.76 -> 0.86).
    "Exclusivity": r"(?<!non-)(?<!non)(?<!non­)(?<!non )\bexclusiv(e|ely|ity)\b(?!\s+(remedy|remedies|jurisdiction|of\b|venue|forum))"
                   r"|\bsole (and exclusive|distributor|supplier|source|agent|licensee|provider|reseller|right|purchaser|customer)",
    # "minimum" but not "a minimum of 30 days prior written notice".
    "Minimum Commitment": r"\bminimum\b(?![^.]{0,40}\bnotice)|not less than|no less than|at least .{0,40}(units|orders?|purchase|\$)|shall (purchase|order|buy)|\btargets?\b|\bquota",
    # Ownership/assignment wording only. Generic words like "intellectual property" or
    # "invention" also hit licence grants, confidentiality and indemnity chunks.
    # Full dev (410): r@5 0.83 -> 0.86, r@10 0.88 -> 0.90 vs the broader pattern.
    "Ip Ownership Assignment": r"hereby assigns?|agrees? to assign|right,? title and interest|works? (made )?for hire|sole (and exclusive )?property|shall (own|remain the (sole |exclusive )?property)",
    "Post-Termination Services": r"termination or expiration|expiration or termination|upon (any )?(termination|expiration)|(after|following) (the )?(termination|expiration)|surviv|sell[- ]off|wind[- ]down|transition|\breturn",
    "Notice Period To Terminate Renewal": r"non-?renewal|prior to the (end|expiration)",
    "Governing Law": r"governed by|laws of the|governing law",
    "Cap On Liability": r"aggregate liability|in no event|shall not exceed|consequential",
    "Anti-Assignment": r"\bassign",
    "Liquidated Damages": r"liquidated damages|termination fee|penalt|service credit",
    "Termination For Convenience": r"for convenience|without cause|for any reason",
    "Renewal Term": r"\brenew",
    "Uncapped Liability": r"shall not apply|does not apply|except (for|with respect to)",
}
BOOST = 0.15
# Per-type overrides. Minimum Commitment answers are worded in many ways, so its
# (fairly specific) keyword needs more weight. Tuned on half of dev (0.25-0.35 all
# gave the same result), checked on the other half: r@5 0.81 -> 0.87.
BOOST_BY_TYPE = {
    "Minimum Commitment": 0.30,
}

DEFAULT_K = 5
# Types that get more chunks. Every type now has r@5 >= 0.85 on all 410 dev contracts
# (Dec 1); the 10s below were set when some were still below and lift recall further.
# Exclusivity went back to 5 once its r@5 reached 0.88 (fewer distractors in the prompt).
TOP_K = {
    "Non-Compete": 10,
    "Ip Ownership Assignment": 10,
    "Minimum Commitment": 10,
    "Post-Termination Services": 10,
}


class Retriever:
    def __init__(self, model_name=MODEL_NAME, use_keywords=True):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.use_keywords = use_keywords
        self.patterns = {k: re.compile(v, re.I) for k, v in KEYWORDS.items()}
        self.q_emb = {c: self.model.encode(qs, normalize_embeddings=True)
                      for c, qs in QUERIES.items()}

    def rank(self, chunks, chunk_emb):
        """Return {clause_type: chunk indices, best first} over ALL chunks."""
        out = {}
        for clause, q in self.q_emb.items():
            scores = (chunk_emb @ q.T).max(axis=1)       # best query per chunk
            if self.use_keywords and clause in self.patterns:
                hit = np.array([bool(self.patterns[clause].search(c["text"])) for c in chunks])
                scores = scores + BOOST_BY_TYPE.get(clause, BOOST) * hit
            out[clause] = np.argsort(-scores)
        return out

    def retrieve(self, text, k=None):
        """Return {clause_type: [top-k chunks]} for one contract."""
        chunks = chunk_contract(text)
        emb = self.model.encode([c["text"] for c in chunks],
                                normalize_embeddings=True, batch_size=64)
        ranked = self.rank(chunks, emb)
        return {c: [chunks[i] for i in idx[: k or TOP_K.get(c, DEFAULT_K)]]
                for c, idx in ranked.items()}


# ---------------------------------------------------------------- evaluation
def overlaps(c, spans):
    return any(c["start"] < e and s < c["end"] for s, e in spans)


def evaluate(data_dir, n=None, use_keywords=True, k_values=(1, 3, 5, 10)):
    import pandas as pd

    d = json.load(open(os.path.join(data_dir, "CUADv1.json")))["data"]
    split = json.load(open(os.path.join(data_dir, "split.json")))
    dev = set(split["dev"])                     # never the test set
    docs = {x["title"]: x for x in d if x["title"] in dev}
    titles = sorted(docs)[:n] if n else sorted(docs)

    r = Retriever(use_keywords=use_keywords)
    rows = []
    for i, title in enumerate(titles):
        p = docs[title]["paragraphs"][0]
        text = p["context"]
        chunks = chunk_contract(text)
        emb = r.model.encode([c["text"] for c in chunks],
                             normalize_embeddings=True, batch_size=64)
        ranked = r.rank(chunks, emb)
        for qa in p["qas"]:
            clause = qa["id"].split("__")[-1]
            if clause not in QUERIES or qa["is_impossible"]:
                continue
            spans = [(a["answer_start"], a["answer_start"] + len(a["text"])) for a in qa["answers"]]
            order = [chunks[j] for j in ranked[clause]]
            row = {"contract": title, "clause": clause}
            for k in k_values:
                row[f"r@{k}"] = any(overlaps(c, spans) for c in order[:k])
            used_k = TOP_K.get(clause, DEFAULT_K)
            row["r@used_k"] = any(overlaps(c, spans) for c in order[:used_k])
            rows.append(row)
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(titles)} contracts", file=sys.stderr)

    res = pd.DataFrame(rows)
    cols = [f"r@{k}" for k in k_values] + ["r@used_k"]
    table = res.groupby("clause")[cols].mean().round(2)
    table["used_k"] = [TOP_K.get(c, DEFAULT_K) for c in table.index]
    table["n"] = res.groupby("clause").size()
    table = table.sort_values("r@5")
    return table, res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--n", type=int, default=None, help="number of dev contracts (default all 410)")
    ap.add_argument("--no-keywords", action="store_true")
    ap.add_argument("--out", default=None, help="save the per-type table as CSV")
    args = ap.parse_args()

    table, res = evaluate(args.data, args.n, use_keywords=not args.no_keywords)
    print(table.to_string())
    print("\nAverage over all examples:")
    print(res[[c for c in res.columns if c.startswith("r@")]].mean().round(2).to_string())
    if args.out:
        table.to_csv(args.out)
