# CPU serving image. Without a trained run mounted at /app/artifacts it reports a fallback model_tier.
#   docker build -t veriscore . && docker run -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" veriscore
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install "torch>=2.3.0" --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
RUN pip install .
COPY configs ./configs
COPY app ./app
COPY .streamlit ./.streamlit
RUN useradd --create-home appuser && mkdir -p artifacts data && chown -R appuser /app
USER appuser
EXPOSE 8000
CMD ["uvicorn", "veriscore.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
