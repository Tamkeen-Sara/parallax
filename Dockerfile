# Platform image: API, live pipeline and the built web app.
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY parallax/ parallax/
RUN pip install --no-cache-dir -e '.[serve,data]'
COPY configs/ configs/
COPY scripts/ scripts/
COPY --from=web /web/dist frontend/dist
EXPOSE 8000
CMD ["parallax", "serve", "--site", "configs/sites/demo.yaml", "--port", "8000"]
