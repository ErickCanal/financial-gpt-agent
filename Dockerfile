# Image for the options paper-trading services (price producer, fill engine, consumers).
# The Streamlit app runs outside it: `streamlit run options_app.py`.
FROM python:3.12-slim
WORKDIR /app
COPY requirements-workers.txt .
RUN pip install --no-cache-dir -r requirements-workers.txt
COPY paper_options/ paper_options/
ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "-m", "paper_options"]
