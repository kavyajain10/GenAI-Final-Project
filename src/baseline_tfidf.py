"""Step 10 baseline: a model trained on CUAD's labels (TF-IDF + logistic regression).

For each clause type, a classifier labels every chunk "contains this clause or not".
Per contract and clause type:
  * the highest-scoring chunk is the candidate;
  * found = its probability clears a per-type threshold (tuned by cross-validation
    on the training contracts only);
  * quote = the highest-scoring run of 1-3 sentences inside that chunk, the same length
    limit the LLM prompt uses (a whole 250-word chunk would overlap the gold text too easily).
Output per clause matches src/extract.py: {"clause", "found", "quote", "span", "made_up"},
and scoring reuses extract.score(), so the numbers are directly comparable.

Run from the repo root:
    python src/baseline_tfidf.py                 # train on dev minus first 50, score on the first 50
                                                 #   (the same 50 contracts the pipeline is scored on)
    python src/baseline_tfidf.py --final         # train on all 410 dev contracts, save the model
                                                 #   for step 11 (test set); prints no scores
Never train or tune on the test split.
"""
import argparse
import json
import os
import re
import sys

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chunking import chunk_contract
from extract import CLAUSE_TYPES, overlaps, score

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "models", "baseline_tfidf.joblib")
# Sentence ends only: CUAD text often has line breaks in the middle of a sentence.
_SENT_END = re.compile(r"(?<=[.;:!?])\s+(?=[A-Z(\"'“])|\n\s*\n")
MAX_QUOTE_SENTENCES = 3          # same limit the LLM prompt gives ("1 to 3 sentences")


def sentence_spans(text):
    spans, start = [], 0
    for m in _SENT_END.finditer(text):
        if text[start:m.start()].strip():
            spans.append((start, m.start()))
        start = m.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans or [(0, len(text))]


def load_dev(data_dir):
    d = json.load(open(os.path.join(data_dir, "CUADv1.json")))["data"]
    dev = set(json.load(open(os.path.join(data_dir, "split.json")))["dev"])
    docs = {}
    for x in d:
        if x["title"] not in dev:
            continue
        p = x["paragraphs"][0]
        gold = {qa["id"].split("__")[-1]:
                [(a["answer_start"], a["answer_start"] + len(a["text"])) for a in qa["answers"]]
                for qa in p["qas"] if not qa["is_impossible"]}
        docs[x["title"]] = (p["context"], gold)
    return docs


def chunk_table(titles, docs):
    """Every chunk of the given contracts, with a 0/1 label per clause type."""
    texts, groups, spans, Y = [], [], [], []
    for t in titles:
        text, gold = docs[t]
        for c in chunk_contract(text):
            texts.append(c["text"])
            groups.append(t)
            spans.append((c["start"], c["end"]))
            Y.append([int(cl in gold and overlaps((c["start"], c["end"]), gold[cl])) for cl in CLAUSE_TYPES])
    return texts, np.array(groups), spans, np.array(Y)


def new_vectorizer():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000,
                           sublinear_tf=True, lowercase=True)


def new_classifier():
    return LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000)


def best_threshold(max_prob, correct, present):
    """Contract-level threshold that maximises F1 of 'found and correct'."""
    best_t, best_f1 = 1.01, -1.0
    for t in np.unique(np.round(max_prob, 3)):
        said = max_prob >= t
        tp = np.sum(said & correct)
        fp = np.sum(said & ~correct)
        fn = np.sum(present & ~(said & correct))
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


class TfidfBaseline:
    def fit(self, titles, docs, folds=3):
        texts, groups, spans, Y = chunk_table(titles, docs)
        # Thresholds: out-of-fold probabilities, grouped by contract, so no contract
        # is scored by a model that saw it.
        oof = np.zeros(Y.shape, dtype=float)
        for tr, va in GroupKFold(n_splits=folds).split(texts, Y, groups):
            vec = new_vectorizer()
            Xtr, Xva = vec.fit_transform([texts[i] for i in tr]), vec.transform([texts[i] for i in va])
            for j in range(len(CLAUSE_TYPES)):
                if Y[tr, j].sum() == 0:
                    continue
                oof[va, j] = new_classifier().fit(Xtr, Y[tr, j]).predict_proba(Xva)[:, 1]
        self.thresholds = {}
        for j, clause in enumerate(CLAUSE_TYPES):
            mp, cor, pres = [], [], []
            for t in titles:
                idx = np.where(groups == t)[0]
                k = idx[np.argmax(oof[idx, j])]
                mp.append(oof[k, j])
                cor.append(bool(Y[k, j]))
                pres.append(clause in docs[t][1])
            self.thresholds[clause] = best_threshold(np.array(mp), np.array(cor), np.array(pres))
        # Final models on all training contracts.
        self.vec = new_vectorizer()
        X = self.vec.fit_transform(texts)
        self.models = {clause: new_classifier().fit(X, Y[:, j])
                       for j, clause in enumerate(CLAUSE_TYPES) if Y[:, j].sum() > 0}
        return self

    def analyze_contract(self, text):
        """Same output shape as extract.analyze_contract: {clause_type: result dict}."""
        chunks = chunk_contract(text)
        X = self.vec.transform([c["text"] for c in chunks])
        out = {}
        for clause in CLAUSE_TYPES:
            r = {"clause": clause, "found": False, "quote": "", "span": None,
                 "made_up": False, "missing_from_answer": False, "prob": 0.0}
            m = self.models.get(clause)
            if m is not None:
                p = m.predict_proba(X)[:, 1]
                k = int(np.argmax(p))
                r["prob"] = float(p[k])
                if p[k] >= self.thresholds[clause]:
                    c = chunks[k]
                    sents = sentence_spans(c["text"])
                    # Candidate quotes: every run of 1-3 consecutive sentences; keep the best-scoring.
                    wins = [(sents[i][0], sents[j][1]) for i in range(len(sents))
                            for j in range(i, min(i + MAX_QUOTE_SENTENCES, len(sents)))]
                    wp = m.predict_proba(self.vec.transform([c["text"][a:b] for a, b in wins]))[:, 1]
                    a, b = wins[int(np.argmax(wp))]
                    s, e = c["start"] + a, c["start"] + b
                    r.update(found=True, quote=text[s:e].strip(), span=[s, e])
            out[clause] = r
        return out


def evaluate(model, titles, docs):
    rows = []
    for t in titles:
        text, gold = docs[t]
        for clause, r in model.analyze_contract(text).items():
            r["contract"] = t
            r["gold_present"] = clause in gold
            r["correct"] = bool(r["found"] and clause in gold and overlaps(r["span"], gold[clause]))
            rows.append(r)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--n", type=int, default=50, help="score on the first n dev contracts, train on the rest")
    ap.add_argument("--final", action="store_true", help="train on all dev contracts and save the model")
    ap.add_argument("--out", default=None, help="save every answer as JSONL")
    args = ap.parse_args()

    docs = load_dev(args.data)
    titles = sorted(docs)
    if args.final:
        model = TfidfBaseline().fit(titles, docs)
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        print(f"Trained on {len(titles)} dev contracts; saved to {os.path.normpath(MODEL_PATH)}")
        sys.exit()

    eval_titles, train_titles = titles[: args.n], titles[args.n:]
    print(f"Training on {len(train_titles)} dev contracts, scoring on the first {len(eval_titles)}")
    model = TfidfBaseline().fit(train_titles, docs)
    rows = evaluate(model, eval_titles, docs)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    table, overall = score(rows)
    print(table.to_string())
    print("\nOverall:", overall)
    print("Thresholds:", {k: round(v, 2) for k, v in model.thresholds.items()})
