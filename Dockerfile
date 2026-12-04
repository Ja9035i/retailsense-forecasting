# The forecasting service. Build the bundle first: python -m retailsense.serving.bundle
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-serve.txt ./
RUN pip install --no-cache-dir -r requirements-serve.txt -c requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps .

# The model and the feature rows of the forecast days; no raw sales data.
COPY models/serving ./bundle
ENV RETAILSENSE_BUNDLE=/app/bundle

RUN useradd --create-home service
USER service

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["uvicorn", "retailsense.serving.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
