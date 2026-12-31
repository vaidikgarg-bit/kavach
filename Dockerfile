# Minimal, read-only friendly container for isolated Kavach model scanning.
# Example locked-down run (zero network, read-only rootfs, capped CPU/memory):
#   docker build -t kavach:0.1.0 .
#   docker run --rm --network=none --read-only --tmpfs /tmp:size=64m \
#     --memory=512m --cpus=1 --cap-drop=ALL --security-opt=no-new-privileges \
#     -v "$(pwd)/path/to/model:/model:ro" kavach:0.1.0 scan /model

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml LICENSE README.md ./
COPY kavach ./kavach

RUN pip install ".[forensics]" \
    && useradd --create-home --uid 10001 kavach \
    && chown -R kavach:kavach /app

USER kavach

ENTRYPOINT ["kavach"]
CMD ["--help"]
