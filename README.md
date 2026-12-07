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
