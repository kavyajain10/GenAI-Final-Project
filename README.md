# GenAI-Final-Project
Contract Risk Red-Flagger

Upload a business contract and get a risk report: the tool finds 15 high-stakes clause types (auto-renewals, non-competes, liability caps, minimum purchase commitments and more), quotes them word for word, rates each one Low / Medium / High **for both parties**, and suggests fairer wording for risky clauses.

Applied Generative AI (Columbia, Fall 2026) final project by Arnav Goenka, Kavya Jain and Sophia Lin.

**How it works**

1. **Search**: a small embedding model (all-MiniLM-L6-v2 + FAISS) picks the passages most likely to hold each clause type
2. **LLM extraction**: Gemini 3.5 Flash-Lite quotes each clause, or says it is absent
3. **Quote check**: every quote must appear word for word in the contract; invented quotes are dropped
4. **LLM rating**: Gemini answers short multiple-choice questions about each clause
5. **Score**: a points-based rubric turns the answers into Low / Medium / High for each party ([rubric](notes/risk_rubric.md))
6. **LLM rewrite**: risky clauses get a plain-English explanation and fairer wording

The three LLM steps use the same Gemini model for three different jobs. In the code comments, LLM extraction and LLM rating are called AI #1 and AI #2.

**Results** on 100 held-out test contracts from [CUAD](https://github.com/TheAtticusProject/cuad) (lawyer-labelled answers):

| System | Precision | Recall | Input tokens per contract |
| --- | --- | --- | --- |
| Our pipeline | 0.78 | 0.86 | 8,950 |
| Gemini reading the whole contract | 0.80 | 0.84 | about 13,300 |
| TF-IDF + logistic regression (no LLM) | 0.64 | 0.73 | none |

On 310 further unseen contracts our pipeline scores 0.78 / 0.87. All result files: [results/README.md](results/README.md).

Which contracts were used for training, tuning and evaluation: see [notes/data_split.md](notes/data_split.md).

## Setup (once)

Needs Python 3.12 or newer and a free Gemini API key.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a file named `.env` in the project folder (get a key at https://aistudio.google.com, "Get API key"):

    GEMINI_API_KEY=your-key-here
    LLM_BACKEND=gemini

## Get the data

The contracts are not stored in this repo. Download CUAD v1 and recreate our dev/test split (fixed seed, so everyone gets the same 410 dev / 100 test contracts):

```bash
curl -L -o data/cuad.zip https://github.com/TheAtticusProject/cuad/raw/main/data.zip
unzip -o data/cuad.zip -d data
python -c "import json,random; d=json.load(open('data/CUADv1.json'))['data']; t=sorted(x['title'] for x in d); random.seed(42); test=random.sample(t,100); json.dump({'dev':[x for x in t if x not in set(test)],'test':test}, open('data/split.json','w'))"
```

The app and API do not need this data: they work on any contract you upload.

## Reproduce the results

Needs the data above. Answers are cached in `data/llm_cache/`, so re-runs are free.

```bash
python src/baseline_tfidf.py --final                                   # train the TF-IDF baseline (no LLM)
python src/final_eval.py --set test --systems tfidf pipeline           # 100 test contracts (100 LLM calls)
python src/final_eval.py --set unseen_dev --systems tfidf pipeline     # 310 unseen contracts (310 LLM calls)
python src/final_eval.py --set test --summary-only                     # print the tables again
python src/rate.py --extract results/final_test_pipeline.jsonl --final-test --n 100 --quiet --out results/rate_test.jsonl   # risk ratings
python src/risk_eval.py all                                            # risk summary tables for all contracts
```

## Run the app

```bash
source .venv/bin/activate
pip install streamlit==1.68.0 pypdf==7.3.0     # once
streamlit run app.py                            # opens http://localhost:8501
```

Upload a contract PDF (or paste text, or pick a CUAD test contract). The app runs search
(`src/retrieval.py`), extraction + quote check (`src/extract.py`, `src/quote_check.py`),
risk scoring (`src/rate.py`, `src/risk_score.py`) and rewrites (`src/rewrite.py`): at most
3 LLM calls per contract, all cached in `data/llm_cache/`. The LLM comes from `LLM_BACKEND` in `.env`.

## API Usage

`api.py` is a REST API (FastAPI) for the same pipeline as the app: search → extract →
score → rewrite. The Docker image runs both parts:

| What | URL | For |
|------|-----|-----|
| REST API + interactive docs | http://localhost:8000/docs | programs, curl, and trying the API in the browser |
| Streamlit web app (`app.py`) | http://localhost:8501 | people: upload a contract, read a visual risk report |

### Build and run with Docker

**Before running:** get a free Gemini API key at https://aistudio.google.com (Get API key → Create API key). Then create a file named `.env` in the project folder containing:

    GEMINI_API_KEY=your-key-here
    LLM_BACKEND=gemini

```bash
docker build -t contract-redflagger .

# The API key is not baked into the image. Pass it at run time:
docker run -p 8000:8000 -p 8501:8501 --env-file .env contract-redflagger
# or: docker run -p 8000:8000 -p 8501:8501 -e GEMINI_API_KEY=your-key contract-redflagger

# Optional: keep the LLM answer cache between runs
docker run -p 8000:8000 -p 8501:8501 --env-file .env \
  -v "$(pwd)/data/llm_cache:/app/data/llm_cache" contract-redflagger
```

Open http://localhost:8000 (it redirects to `/docs`): pick `POST /analyze`, choose a file and press
**Execute** to try the API in the browser. Stop the container with Ctrl+C, or `docker stop <container id>`.
The image downloads the search model (all-MiniLM-L6-v2) at build time and uses CPU-only PyTorch.

### Run without Docker

```bash
source .venv/bin/activate
pip install fastapi==0.165.2 "uvicorn[standard]==0.56.0" python-multipart==0.0.34   # once
uvicorn api:app --host 0.0.0.0 --port 8000
```

(`requirements-api.txt` is for the Docker image: it pins `numpy` to a Python 3.11 build.)

### Endpoints

| Method | Path            | Input                                                        |
|--------|-----------------|--------------------------------------------------------------|
| GET    | `/health`       | none. Returns status, LLM backend/model, whether the key is set |
| POST   | `/analyze`      | multipart form: `file` (.pdf with a text layer, or .txt); optional `rewrite` (default `true`), `include_text` (default `false`) |
| POST   | `/analyze/text` | JSON: `text` (required); optional `name`, `rewrite`, `include_text` |

Both analyze endpoints return JSON with:

- `summary`: contract type, party names, clause types found, overall Low/Medium/High risk and score for each party
- `extraction`: for each of the 15 clause types, whether it was found and the quotes (checked word for word against the contract)
- `rated`: the full rubric report for `party_a` and `party_b` (per-clause level and score, missing-clause flags)
- `rewrites`: for each party's Medium/High clauses, `why_risky`, `suggested_wording`, `what_changed`
- `seconds`, `llm`: time per step, and how many LLM calls were new vs. from the cache

Errors: `415` wrong file type, `422` fewer than 150 words of text (for example a scanned PDF),
`503` `GEMINI_API_KEY` not set, `502` the LLM call failed (for example the daily quota is used up).
One contract takes at most 3 LLM calls. The API runs one contract at a time to stay under the
free Gemini rate limit.

### curl examples

```bash
curl http://localhost:8000/health

# Upload a PDF or TXT contract
curl -X POST http://localhost:8000/analyze -F "file=@my_contract.pdf"

# Scores only, no rewrites (2 LLM calls instead of 3)
curl -X POST http://localhost:8000/analyze -F "file=@my_contract.txt" -F "rewrite=false"

# Send the text as JSON
curl -X POST http://localhost:8000/analyze/text \
  -H "Content-Type: application/json" \
  -d '{"text": "THIS AGREEMENT is made between ...", "name": "Supply Agreement"}'

# Just the overall risk for each party (needs jq)
curl -s -X POST http://localhost:8000/analyze -F "file=@my_contract.pdf" | jq .summary.overall
```
