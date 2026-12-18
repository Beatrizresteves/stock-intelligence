FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir \
    --default-timeout=120 \
    --retries 10 \
    --only-binary=:all: \
    -r requirements.txt

COPY src ./src
COPY tests ./tests

CMD ["python", "-m", "src.ingestion"]