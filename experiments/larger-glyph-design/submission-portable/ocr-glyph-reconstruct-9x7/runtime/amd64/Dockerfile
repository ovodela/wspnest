# Portable research image recipe; never retag or overwrite active WSPNest images.
FROM --platform=linux/amd64 node:22.16.0-bookworm-slim@sha256:1471ea646673136b8308550ac14b36d847ffb21c24bc31828279e443c924e488 AS node
FROM --platform=linux/amd64 python:3.12-slim@sha256:4a68d3169325c47e1bafbb86425220f03fbdff6f079a419e8d39407183288217

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PATH=/usr/local/bin:/root/.local/bin:$PATH

COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx

RUN apt-get update \
    && apt-get install -y --no-install-recommends tmux=3.5a-3 asciinema=2.4.0-1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /opt/portable/requirements.txt
RUN python -m pip install --no-cache-dir --only-binary=:all: \
      --index-url https://pypi.org/simple -r /opt/portable/requirements.txt \
    && python -m pip install --no-cache-dir --no-deps --only-binary=:all: \
      --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu \
    && python -m pip check
RUN npm install --global --registry=https://registry.npmjs.org --userconfig=/dev/null npm@9.2.0 \
    && npm install --global --registry=https://registry.npmjs.org --userconfig=/dev/null \
      @anthropic-ai/claude-code@2.1.337 @openai/codex@0.175.0 \
    && npm cache clean --force

COPY inspect_versions.py validate_public_model.py public_model.py /opt/portable/
WORKDIR /app
CMD ["python3", "/opt/portable/inspect_versions.py"]
