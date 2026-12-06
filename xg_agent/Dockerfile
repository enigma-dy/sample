FROM python:3.11-slim

WORKDIR /app
COPY db.py engine.py grader.py server.py ./

ENV HOST=0.0.0.0
ENV PORT=8080
ENV SCAN_DAYS_AHEAD=7
ENV SCAN_INTERVAL_MIN=60
ENV GRADE_INTERVAL_MIN=30
ENV XG_DB_PATH=/app/data/xg_agent.db
ENV PYTHONUNBUFFERED=1

VOLUME ["/app/data"]
EXPOSE 8080

CMD ["python", "server.py"]
