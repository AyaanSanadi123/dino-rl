# ==============================================================================
# Stage 1: Builder — Compile headless C++17 pybind11 extension (dino_cpp)
# ==============================================================================
FROM python:3.12-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src

RUN pip install --no-cache-dir "pybind11>=2.11"

COPY CMakeLists.txt ./
COPY engine/ ./engine/

RUN cmake -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DDINO_BUILD_HUMAN=OFF \
        -DDINO_BUILD_PYTHON=ON \
    && cmake --build build --target dino_cpp -j

# ==============================================================================
# Stage 2: Runtime — Slim serving image (ZERO PyTorch, ZERO C++ compilers)
# ==============================================================================
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DINO_MODE=both \
    DINO_MODEL_PATH=/app/models/best_model.npz \
    DINO_HF_REPO="" \
    DINO_RETRAIN_EVERY=50 \
    DINO_COOLDOWN_BASE_MIN=15 \
    DINO_COOLDOWN_MAX_MIN=360 \
    DINO_FPS=60

WORKDIR /app

# Install lightweight serving dependencies first for Docker layer caching
COPY rl/requirements-serve.txt ./rl/requirements-serve.txt
RUN pip install --no-cache-dir -r rl/requirements-serve.txt

# Copy only the compiled Linux C++ extension from Stage 1
COPY --from=builder /src/build/dino_cpp*.so ./

# Copy minimal runtime application code and sprites
COPY rl/__init__.py rl/policy_io.py rl/registry.py ./rl/
COPY service/ ./service/
COPY assets/ ./assets/

RUN mkdir -p /app/models

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
