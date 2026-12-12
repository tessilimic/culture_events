# syntax=docker/dockerfile:1
# Image de l'API du chatbot RAG (FastAPI + Faiss + Mistral).
#
#   docker build -t chatbot-rag-culture .
#   docker run --rm -p 8000:8000 --env-file .env -v "./data:/app/data" chatbot-rag-culture
#
# La clé Mistral n'est jamais copiée dans l'image : elle est fournie au lancement
# (--env-file .env). Les données (index Faiss) sont dans un volume monté sur /app/data.

# --- Étape 1 : installation des dépendances avec uv (versions figées par uv.lock) ---
FROM python:3.11-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dépendances d'abord (couche mise en cache tant que pyproject.toml/uv.lock ne changent pas).
# --no-default-groups : ni outils de test, ni notebooks/torch, inutiles pour l'API.
COPY pyproject.toml uv.lock README.md .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-install-project

# Puis le code du projet.
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups


# --- Étape 2 : image d'exécution, sans uv ni cache ---
FROM python:3.11-slim

# Utilisateur sans privilèges : l'API ne tourne pas en root.
RUN useradd --create-home --uid 1000 app

WORKDIR /app
COPY --from=builder --chown=app:app /app /app
RUN mkdir -p /app/data && chown app:app /app/data

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DATA_DIR=/app/data \
    RAGAS_DO_NOT_TRACK=true

USER app
VOLUME ["/app/data"]
EXPOSE 8000

# Docker vérifie régulièrement que l'API répond (état « healthy » dans docker ps).
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

# Un seul processus : le chatbot, le cache et l'état de /rebuild sont en mémoire.
CMD ["uvicorn", "chatbot_rag_culture.api:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
