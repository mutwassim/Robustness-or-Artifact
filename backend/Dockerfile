FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# url_utils.py and attacks.py are needed because the saved pipelines reference them
COPY app.py url_utils.py attacks.py ./
COPY models/ ./models/
EXPOSE 5000
# app.py binds to 127.0.0.1 for local runs; inside the container we bind to 0.0.0.0
CMD ["flask", "--app", "app", "run", "--host", "0.0.0.0", "--port", "5000"]
