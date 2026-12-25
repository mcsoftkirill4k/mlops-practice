FROM python:3.11-slim AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip wheel --no-cache-dir --only-binary=:all: \
    --wheel-dir=/wheels -r requirements.txt
RUN pip install --no-cache-dir --no-index --find-links=/wheels \
    --prefix=/install -r requirements.txt

FROM python:3.11-slim
WORKDIR /app
COPY --from=builder /install /usr/local
COPY ranker.onnx example.json schema.json main.py ./
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
