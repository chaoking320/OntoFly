FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY examples ./examples

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1

RUN mkdir -p /data

EXPOSE 8765

CMD ["python", "-m", "ontofly", "serve", "--host", "0.0.0.0", "--port", "8765", "--db", "/data/ontofly.db"]
