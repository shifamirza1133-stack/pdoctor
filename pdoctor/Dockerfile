FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PDOCTOR_SHOW_RESET_LINK=0 PORT=8000
EXPOSE 8000
# SECRET_KEY must be provided in production:  docker run -e SECRET_KEY=... -p 8000:8000 pdoctor
CMD ["gunicorn", "-b", "0.0.0.0:8000", "-w", "2", "app:create_app()"]
