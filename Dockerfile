# CPU image for the API and the Streamlit page. Build after exporting the model:
#   python -m complaintrouter.export_onnx --run runs/modernbert --out models/router
#   docker build -t complaintrouter .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/models/router ROUTER_THREADS=1
WORKDIR /app

COPY pyproject.toml ./
COPY complaintrouter ./complaintrouter
RUN pip install ".[serve]"

COPY app ./app
COPY models/router/model.onnx models/router/tokenizer.json models/router/router_config.json ./models/router/

RUN useradd --create-home appuser
USER appuser
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "complaintrouter.api:app", "--host", "0.0.0.0", "--port", "8000"]
