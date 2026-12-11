# Contract Red-Flagger: REST API (port 8000) + Streamlit web app (port 8501) in one image
#   docker build -t contract-redflagger .
#   docker run -p 8000:8000 -p 8501:8501 --env-file .env contract-redflagger
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf_cache

WORKDIR /app

# CPU-only PyTorch: the GPU build is several GB larger and the search model is tiny.
COPY requirements-api.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-api.txt

# Download the search model at build time so the first request does not wait for it,
# then stop the container from checking Hugging Face for updates on every start.
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
ENV HF_HUB_OFFLINE=1

COPY src/ src/
COPY .streamlit/ .streamlit/
COPY api.py app.py start.sh ./
COPY data/CUADv1.json data/split.json data/
RUN chmod +x start.sh && mkdir -p data/llm_cache

# GEMINI_API_KEY is NOT baked in: pass it at run time with -e or --env-file.
ENV LLM_BACKEND=gemini

EXPOSE 8000 8501
# Starts both the API and the web app. To run only the API instead:
#   docker run -p 8000:8000 --env-file .env contract-redflagger uvicorn api:app --host 0.0.0.0 --port 8000
CMD ["./start.sh"]
