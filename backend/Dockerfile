FROM python:3.12-slim

WORKDIR /app

# System dependencies for LightGBM (libgomp1) and psycopg
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
# CPU-only torch first (keeps the image ~2 GB smaller than the default CUDA wheel).
RUN pip install --no-cache-dir uv \
    && uv pip install --system --no-cache torch --index-url https://download.pytorch.org/whl/cpu \
    && uv pip install --system --no-cache -r pyproject.toml

COPY . .

EXPOSE 8000

CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
