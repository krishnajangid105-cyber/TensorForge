# syntax=docker/dockerfile:1
# Reproducible build of TensorForge. The C++ tests run during the image build.
# The build uses -march=native, so run the image on the CPU family it was built on.
FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake ninja-build git ca-certificates \
      python3 python3-dev python3-venv libgtest-dev libbenchmark-dev \
 && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install --no-cache-dir numpy pytest matplotlib pybind11 scikit-build-core \
 && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

WORKDIR /opt/tensorforge
COPY CMakeLists.txt pyproject.toml README.md ./
COPY csrc csrc
COPY python python
COPY tests tests
COPY examples examples
COPY benchmarks benchmarks
COPY docs docs

RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
 && cmake --build build \
 && ctest --test-dir build --output-on-failure

# Default: the Python test suite. Try also:
#   docker run --rm tensorforge python examples/train_mnist.py --synthetic
#   docker run --rm tensorforge python benchmarks/bench_vs_pytorch.py --quick --out /tmp/bench
CMD ["python", "-m", "pytest", "-q"]
