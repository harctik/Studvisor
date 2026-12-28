# Same image as the Dockerfile at the repository root. Build it with the repository root as
# the context, for example: docker build -f backend/Dockerfile .
FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONPATH=/app

# Most hosts say which port to use in PORT
CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
