# API + worker image. One image, two commands (see docker-compose.yml).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# OpenCV needs libGL at runtime even for headless decoding paths.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock ./
RUN pip install uv && uv sync --locked --extra onnx --no-dev

COPY backend ./backend
COPY contracts ./contracts
COPY evaluation ./evaluation
COPY inference ./inference
COPY jobqueue ./jobqueue
COPY storage ./storage
COPY workers ./workers
COPY training ./training
COPY frontend ./frontend

RUN useradd --create-home appuser && mkdir -p var && chown -R appuser var
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s \
    CMD curl -f http://127.0.0.1:8000/health || exit 1

CMD ["uv", "run", "--locked", "--with", "uvicorn", "uvicorn", \
     "backend.app:create_app", "--factory", "--host", "0.0.0.0", \
     "--port", "8000", "--no-proxy-headers"]
