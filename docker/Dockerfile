# GPU-Accelerated Deep Learning & Financial Workload Benchmarking Suite
#
# Build:
#   docker build -t gpu-benchmark-suite -f docker/Dockerfile .
#
# Run on a CUDA host (requires the NVIDIA Container Toolkit):
#   docker run --rm --gpus all -v $(pwd)/results:/app/results gpu-benchmark-suite \
#       run --all --device cuda --output results/latest
#
# Run on CPU only (e.g. local dev laptop, CI):
#   docker run --rm -v $(pwd)/results:/app/results gpu-benchmark-suite \
#       run --all --device cpu --output results/latest

FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 \
        python3-pip \
        && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src/ src/
COPY tests/ tests/

RUN pip3 install --no-cache-dir -e .

RUN mkdir -p results

ENTRYPOINT ["gpu-benchmark"]
CMD ["run", "--all", "--device", "auto", "--output", "results/latest"]
