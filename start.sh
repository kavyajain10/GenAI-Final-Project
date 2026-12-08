#!/bin/bash
# Starts both parts of the container:
#   REST API (FastAPI)  -> http://localhost:8000   (docs at /docs)
#   Web app (Streamlit) -> http://localhost:8501
# If either one stops, the container stops too.
set -m

uvicorn api:app --host 0.0.0.0 --port 8000 &
streamlit run app.py --server.address 0.0.0.0 --server.port 8501 \
    --server.headless true --browser.gatherUsageStats false &

trap 'kill $(jobs -p) 2>/dev/null' TERM INT
wait -n
status=$?
kill $(jobs -p) 2>/dev/null
exit $status
