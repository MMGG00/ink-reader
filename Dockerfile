FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ink_reader/ ink_reader/
COPY data/digit_reader.pt data/digit_reader.pt
CMD python -m uvicorn ink_reader.app:app --host 0.0.0.0 --port ${PORT:-8080}