FROM python:3.12-slim-bookworm
WORKDIR /srv/shop
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    API_MODE=fixture API_PROFILE=candidate API_MLFLOW=0 API_DATA_DIR=/var/lib/shop

COPY requirements-api.txt ./
RUN python -m pip install --no-cache-dir --retries 5 --timeout 120 -r requirements-api.txt \
    && python -m pip check

# Приложение может менять только рабочие данные. Код принадлежит root.
RUN groupadd --gid 10001 shop && useradd --uid 10001 --gid shop --no-create-home shop \
    && install -d -o shop -g shop /var/lib/shop
COPY agent.py costs.py llm_client.py tracing.py tool_schemas.py shop_tools.py smoke_api.py ./
COPY app/__init__.py app/main.py app/observation.py ./app/
COPY config/project.json ./config/
COPY data/shop.sql data/courses.md data/rules.md ./data/
COPY prompts/v1.txt prompts/v2.txt ./prompts/
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=${GIT_COMMIT}
LABEL org.opencontainers.image.revision="${GIT_COMMIT}"
USER 10001:10001
RUN python -c "from app.main import create_app; create_app()"
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=4s --start-period=10s --retries=3 \
  CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health',timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
