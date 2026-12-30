FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_CACHE_DIR=/models \
    HF_HOME=/models

WORKDIR /app

COPY requirements.txt .
# Install CPU-only PyTorch wheel first (version spec sourced from requirements.txt)
# so Docker builds remain compact and GPU-independent without duplicating the constraint.
RUN TORCH_SPEC="$(grep -E '^torch([<>=!~]|$)' requirements.txt | head -n 1 | tr -d '\r')" \
    && test -n "$TORCH_SPEC" \
    && pip install --no-cache-dir "$TORCH_SPEC" --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

RUN mkdir -p /models

COPY . .

EXPOSE 8001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
