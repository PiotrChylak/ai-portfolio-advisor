# Obraz produkcyjny pod Google Cloud Run z pełną hybrydą FinBERT + Gemini (2 GiB RAM / 2 vCPU).
# Używa lekkiego PyTorch CPU-only (~200 MB bez sterowników CUDA) i zapisuje zoptymalizowane wagi
# ProsusAI/finbert (safetensors) bezpośrednio w /app/models/finbert podczas budowania obrazu.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FINBERT_LOCAL_DIR=/app/models/finbert \
    TOKENIZERS_PARALLELISM=false \
    FINBERT_ALLOW_DOWNLOAD=false \
    NLP_PROVIDER=finbert_gemini \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    PORT=8080

WORKDIR /app

# Minimalne zależności systemowe (certyfikaty TLS + strefy czasowe Europe/Warsaw dla harmonogramu raportów)
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates tzdata \
    && rm -rf /var/lib/apt/lists/*

# 1. Lekki PyTorch CPU-only (~200 MB zamiast ~2.2 GB z CUDA) + zależności aplikacji
COPY requirements-cloud.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.6.0,<3.0.0" \
    && pip install --no-cache-dir -r requirements-cloud.txt

# 2. Pobranie i zapisanie ProsusAI/finbert w formacie safetensors + natychmiastowe usunięcie cache pobierania
RUN HF_HOME=/tmp/hf_dl python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification; \
    tok = AutoTokenizer.from_pretrained('ProsusAI/finbert'); \
    mdl = AutoModelForSequenceClassification.from_pretrained('ProsusAI/finbert'); \
    tok.save_pretrained('/app/models/finbert'); \
    mdl.save_pretrained('/app/models/finbert', safe_serialization=True)" \
    && rm -rf /tmp/hf_dl

# 3. Kod aplikacji (bez .env, .venv i lokalnych baz SQLite — wykluczone w .dockerignore)
COPY . .

# 4. Uruchomienie bez uprawnień roota + prawa zapisu do /tmp (sesje, profile GCS i cache SQLite)
RUN useradd -m -u 1000 appuser \
    && mkdir -p /app/database /tmp/ai_advisor_sessions /tmp/ai_advisor_profiles \
    && chown -R appuser:appuser /app /tmp/ai_advisor_sessions /tmp/ai_advisor_profiles
USER appuser

EXPOSE 8080

CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8080} --server.address=0.0.0.0 --server.headless=true --server.enableCORS=false"]
