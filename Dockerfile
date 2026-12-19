FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOST=0.0.0.0 PORT=8000 TORCH_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 SURFACELENS_HISTORY=0
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu torchvision==0.20.1+cpu
COPY src ./src
COPY web ./web
COPY data/splits ./data/splits
COPY artifacts ./artifacts
RUN useradd --create-home --uid 10001 surface && chown -R surface:surface /app
USER surface
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:'+__import__('os').environ['PORT']+'/api/info', timeout=4)"
CMD ["python","-m","src.server"]
