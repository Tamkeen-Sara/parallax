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
# Run as an ordinary user. The work area is a volume; footage is mounted read only by the compose file.
RUN useradd --system --create-home appuser && mkdir -p runs data artifacts && chown -R appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/api/health', timeout=4).status == 200 else 1)"
CMD ["parallax", "serve", "--site", "configs/sites/demo.yaml", "--port", "8000"]
