FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

COPY src/ /app/src/
COPY configs/ /app/configs/
COPY sample_data/ /app/sample_data/
COPY tests/ /app/tests/
COPY README.md /app/README.md

EXPOSE 8000
CMD ["python3", "-m", "leasing_rec_feats.server", "--host", "0.0.0.0", "--port", "8000"]
