# GenAI-Final-Project
Contract Risk Analyser

Which contracts were used for training, tuning and evaluation: see [notes/data_split.md](notes/data_split.md).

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

```bash
docker build -t contract-redflagger .

# The API key is not baked into the image. Pass it at run time:
docker run -p 8000:8000 -p 8501:8501 --env-file .env contract-redflagger
# or: docker run -p 8000:8000 -p 8501:8501 -e GEMINI_API_KEY=your-key contract-redflagger

# Optional: keep the LLM answer cache between runs
docker run -p 8000:8000 -p 8501:8501 --env-file .env \
  -v "$(pwd)/data/llm_cache:/app/data/llm_cache" contract-redflagger

# Optional: mount all of data/ instead (cache + CUADv1.json + split.json) to enable the
# app's "Try a CUAD test contract" tab
docker run -p 8000:8000 -p 8501:8501 --env-file .env -v "$(pwd)/data:/app/data" contract-redflagger

# Only the API, without the web app
docker run -p 8000:8000 --env-file .env contract-redflagger uvicorn api:app --host 0.0.0.0 --port 8000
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
