FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir . && useradd --create-home --uid 1000 app \
    && mkdir -p /app/var && chown app /app/var
USER app

ENV DB_PATH=/app/var/feedback.sqlite3
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
# One process: the queue and workers live in it (see docs, section 4.2 on scaling).
CMD ["uvicorn", "feedback_assistant.api:app", "--host", "0.0.0.0", "--port", "8000"]
