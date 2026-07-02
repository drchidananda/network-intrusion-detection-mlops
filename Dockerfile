FROM python:3.11-slim

WORKDIR /srv

# System deps kept minimal; scikit-learn/pandas wheels are manylinux so no compiler needed.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY model/pipeline.joblib model/metrics.json model/feature_schema.json ./model/

# Render/Railway inject $PORT at runtime; default to 8000 for local `docker run`.
ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
