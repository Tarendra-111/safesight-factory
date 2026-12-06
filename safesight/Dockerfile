# Repeatable run for judges:  docker build -t safesight .   then   docker run --rm -v "$PWD/out:/out" safesight
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# EXTRAS="" (default) installs the core pipeline only; use --build-arg EXTRAS=dev for pytest + Streamlit
ARG EXTRAS=""
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY tests ./tests
RUN if [ -n "$EXTRAS" ]; then pip install ".[${EXTRAS}]"; else pip install .; fi

VOLUME ["/out"]
ENTRYPOINT ["python", "-m", "safesight"]
# generate -> validate -> evaluate (honest baselines + simulated stand-ins) -> report, written to /out/demo
CMD ["demo", "--config", "configs/demo.yaml", "--output", "/out/demo"]
