# BlindTrial portable Linux container image for macOS, Windows, and CI users.
# Build locally:
#   docker build -t blindtrial -f docker/Dockerfile .
# Run zero-token deterministic probes against any local repository:
#   docker run --rm --network=none -v "$PWD:/work:ro" blindtrial audit /work --allow-subprocess-clean
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN apt-get update -qq \
    && apt-get install -y --no-install-recommends bubblewrap ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/blindtrial
COPY pyproject.toml README.md /opt/blindtrial/
COPY src /opt/blindtrial/src
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-deps .

WORKDIR /work
ENTRYPOINT ["blindtrial"]
CMD ["--help"]
