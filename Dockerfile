FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python train.py
CMD ["sh","-c","streamlit run dashboard.py --server.address=0.0.0.0 --server.port=${PORT:-8501}"]
