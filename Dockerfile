# Lekki obraz produkcyjny pod Google Cloud Run (Always-Free Tier)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FINBERT_ALLOW_DOWNLOAD=false \
    NLP_PROVIDER=auto \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    PORT=8080

WORKDIR /app

# Zależności systemowe tylko minimalne (certyfikaty TLS)
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Najpierw zależności Pythona (lepsze cache'owanie warstw Docker/Cloud Build)
COPY requirements-cloud.txt ./
RUN pip install --no-cache-dir -r requirements-cloud.txt

# Kopiujemy wyłącznie kod aplikacji (bez .env, .venv i lokalnych baz SQLite — wykluczone w .dockerignore)
COPY . .

# Uruchomienie bez uprawnień roota + bezpieczne prawa zapisu do /tmp (sesje, profile GCS i cache SQLite)
RUN useradd -m -u 1000 appuser \
    && mkdir -p /app/database /tmp/ai_advisor_sessions /tmp/ai_advisor_profiles \
    && chown -R appuser:appuser /app /tmp/ai_advisor_sessions /tmp/ai_advisor_profiles
USER appuser

EXPOSE 8080

CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8080} --server.address=0.0.0.0 --server.headless=true --server.enableCORS=false"]
