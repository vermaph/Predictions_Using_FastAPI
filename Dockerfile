FROM python:3.11-slim
WORKDIR /app
COPY app/requirements.txt ./
RUN pip install --no-cache-dir -r app/requirements.txt
# copy app and model
COPY app ./app
COPY churn_model_pipeline.pkl ./
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]