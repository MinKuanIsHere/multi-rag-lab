FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# poppler for pdftotext/pdfinfo/pdfimages/pdf2image; the rest are headless_shell's runtime libs (from PixelRAG's Dockerfile).
RUN apt-get update && apt-get install -y --no-install-recommends \
      poppler-utils zstd git ca-certificates fonts-liberation fonts-noto-cjk \
      libasound2 libatk-bridge2.0-0 libatk1.0-0 libatspi2.0-0 libcups2 libdbus-1-3 libdrm2 \
      libfontconfig1 libfreetype6 libgbm1 libglib2.0-0 libgomp1 libgtk-3-0 libnspr4 libnss3 \
      libpango-1.0-0 libpangocairo-1.0-0 libx11-6 libx11-xcb1 libxcomposite1 libxcursor1 \
      libxdamage1 libxext6 libxfixes3 libxkbcommon0 libxrandr2 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
RUN mkdir rag_api eval && touch rag_api/__init__.py eval/__init__.py \
    && pip install --no-cache-dir -e ".[dev]" \
    && pixelshot install-chrome
COPY . .

CMD ["uvicorn", "rag_api.app:app", "--host", "0.0.0.0", "--port", "8000"]
