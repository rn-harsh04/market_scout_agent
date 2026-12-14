FROM node:22.14-alpine AS frontend-build

WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12.8-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir .

COPY --from=frontend-build /app/frontend/dist/ ./frontend/dist/

EXPOSE 10000
CMD ["sh", "-c", "exec uvicorn market_scout.api:app --host 0.0.0.0 --port ${PORT:-10000}"]
