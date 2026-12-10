FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends tmux asciinema && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==2.4.6 scipy==1.18.1
RUN pip install --no-cache-dir uv==0.9.21 && uv tool install --python /usr/local/bin/python mini-swe-agent==2.4.6 --with 'litellm[mcp]' --with orjson --with fastapi
ENV PATH=/root/.local/bin:$PATH
WORKDIR /app
