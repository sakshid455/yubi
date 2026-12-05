FROM python:3.12.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir --no-deps -r requirements.txt

COPY src/ ./src/
COPY bench/ ./bench/
COPY data/ ./data/
COPY Makefile ./

RUN pip install --no-cache-dir --no-deps -e .

CMD ["python", "-m", "bondengine"]
