FROM python:3.12.14-slim-bookworm@sha256:392307d22300de8b5986851a12d9176dfc0fc073e65bf6523ebd7dcbeb23564e
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/opt/science
WORKDIR /app
COPY package/ /opt/science/
COPY private/spec.json /opt/private/spec.json
RUN mkdir -p /state
CMD ["python", "-m", "scitmax.lab", "serve", "--spec", "/opt/private/spec.json", "--state-dir", "/state", "--host", "0.0.0.0", "--port", "8000"]
