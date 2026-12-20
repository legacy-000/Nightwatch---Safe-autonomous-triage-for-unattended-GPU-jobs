# Build from the repository root:  docker build -f triage/Dockerfile -t triage-watch .
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
RUN useradd --create-home --uid 10001 triage
WORKDIR /app
COPY triage/requirements.txt /app/triage/requirements.txt
RUN pip install --no-cache-dir -r triage/requirements.txt
COPY triage/ /app/triage/
RUN mkdir /jobs && chown triage /jobs
USER triage
# Secrets come from the environment at run time, never from the image:
#   NVIDIA_API_KEY, NIM_MODEL, TRIAGE_WEBHOOK_URL (optional)
# Dry run by default. Add --execute only when you want it to apply fixes.
VOLUME /jobs
HEALTHCHECK --interval=5m --timeout=20s --start-period=2m \
  CMD python -m triage.inbox check --root /jobs --max-age 1800
CMD ["python", "-m", "triage.watch", "--root", "/jobs", "--interval", "600", \
     "--notify-cmd", "python -m triage.notify_webhook"]
