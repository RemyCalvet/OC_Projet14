# syntax=docker/dockerfile:1
FROM python:3.14-slim-bookworm AS runtime

# Installer uv pour préparer les dépendances Python de l’image.
COPY --from=ghcr.io/astral-sh/uv:0.11.3 /uv /usr/local/bin/uv

# Définir les chemins, les caches et le fonctionnement local du modèle.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/models/huggingface \
    XDG_CACHE_HOME=/tmp/cache \
    API_LOCAL_FILES_ONLY=true

# Installer la bibliothèque système nécessaire et créer un utilisateur sans droits administrateur.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --create-home app

# Installer les dépendances verrouillées avant de copier le code pour réutiliser le cache de construction.
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_CACHE_DIR=/root/.cache/uv uv sync --locked --no-dev --no-install-project

# Copier le code du service et préparer son dossier de journaux.
COPY README.md ./
COPY src ./src
COPY docker_deployment ./docker_deployment
RUN mkdir -p /app/data/audit && chown app:app /app/data/audit

# Conserver la référence du commit dans les informations de l’image.
ARG VCS_REF=local
LABEL org.opencontainers.image.title="OC Projet 14 - API FastAPI" \
      org.opencontainers.image.revision="${VCS_REF}"

USER app
EXPOSE 8000

# Vérifier que le serveur HTTP répond ; ce contrôle ne charge pas les modèles.
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=6 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/openapi.json', timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "src.api.application:ApiApplication.create_container_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

# L'image de test dérive de l'image de service : mêmes sources et dépendances.
FROM runtime AS test
USER root
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_CACHE_DIR=/root/.cache/uv uv sync --locked --dev --no-install-project
COPY tests ./tests
# Les tests de cohérence CI lisent ces deux configurations ; elles restent hors de l'image de production.
COPY .gitlab-ci.yml ./
COPY .github/workflows/local.yml ./.github/workflows/local.yml
ENV API_DEVICE=cpu HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLBACKEND=Agg
USER app
CMD ["python", "-m", "unittest", "discover", "-s", "tests", "-v"]

# Un docker build sans --target produit l'image de service, sans les tests.
FROM runtime AS production
