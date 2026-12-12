FROM python:3.12-slim
WORKDIR /app
COPY requirements-runtime.txt .
RUN pip install --no-cache-dir -r requirements-runtime.txt
COPY creditlab ./creditlab
COPY models/credit_model.joblib ./models/credit_model.joblib
COPY showcase ./showcase
RUN useradd --create-home demo
USER demo
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "creditlab.api:app", "--host", "0.0.0.0", "--port", "8000"]
