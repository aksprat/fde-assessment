# Runnable container for the doctl model-evaluation harness + Streamlit UI.
# The same image serves the UI (reads persisted run artifacts in data/runs) and can
# execute fresh eval runs (python -m harness.run / harness.screen) given an SI key.
FROM python:3.11-slim

WORKDIR /app

# System certs for HTTPS to the SI + GitHub APIs; no build toolchain needed.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code + the frozen corpus, gold set, and persisted run artifacts so the
# deployed UI works with zero credits and zero network calls out of the box.
COPY harness/ ./harness/
COPY ingest/ ./ingest/
COPY app/ ./app/
COPY data/ ./data/
COPY labeling_rubric.md README.md ./

# Concurrency (and other run params) are read from the environment at runtime, so
# they can be changed WITHOUT rebuilding the container -- a requirement of the brief.
ENV CONCURRENCY=8 \
    MAX_RETRIES=4 \
    REQUEST_TIMEOUT=60 \
    PORT=8080

EXPOSE 8080

# App Platform (and most PaaS) inject $PORT; default to 8080 locally.
CMD ["sh", "-c", "streamlit run app/streamlit_app.py --server.port=${PORT:-8080} --server.address=0.0.0.0 --server.headless=true"]
