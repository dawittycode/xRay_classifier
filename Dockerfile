FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
WORKDIR /app
COPY pyproject.toml /app/pyproject.toml
COPY requirements-runtime.txt /app/requirements-runtime.txt
RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url "${TORCH_INDEX_URL}" && pip install --no-cache-dir --require-hashes -r requirements-runtime.txt
COPY backend /app/backend
COPY migrations /app/migrations
COPY alembic.ini /app/alembic.ini
COPY model_assets /app/model_assets
COPY scripts /app/scripts
RUN pip install --no-cache-dir --no-deps .
ENV PYTHONPATH=/app/backend
RUN useradd --create-home --uid 10001 appuser && mkdir -p /data/original /data/derived /data/models && chown -R appuser:appuser /app /data
USER appuser
CMD ["uvicorn", "spine_ai.main:app", "--host", "0.0.0.0", "--port", "8000"]
