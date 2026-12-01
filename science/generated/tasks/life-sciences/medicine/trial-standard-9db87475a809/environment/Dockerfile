FROM python:3.12.14-slim-bookworm@sha256:392307d22300de8b5986851a12d9176dfc0fc073e65bf6523ebd7dcbeb23564e
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/opt/science-client OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends tmux=3.3a-3 asciinema=2.2.0-1 \
    && dpkg-query -W > /opt/science-system-packages.txt \
    && rm -rf /var/lib/apt/lists/*
COPY agent-requirements.txt /tmp/agent-requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /tmp/agent-requirements.txt
COPY client/ /opt/science-client/
COPY public/ /app/data/
COPY science-lab /usr/local/bin/science-lab
RUN chmod 755 /usr/local/bin/science-lab && mkdir -p /app/output
CMD ["sleep", "infinity"]
