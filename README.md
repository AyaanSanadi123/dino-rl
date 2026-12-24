# Dino RL — Autonomous Cloud-Trained Actor-Critic Agent

A headless **C++17** Chrome Dino engine paired with a vectorized **Actor-Critic PPO** agent, a **unified 60 FPS Web Canvas renderer** (AI + Human modes), and a **$0/month end-to-end MLOps + CI/CD/CT pipeline** that runs 24/7 on Google Cloud and retrains itself autonomously via GitHub Actions and Hugging Face Hub.

![Dino RL 3-Biome Visual Showcase](docs/visual_showcase.png)

- **Model Registry & Live Leaderboard:** [AyaanSanadi1234/dino-rl-ppo](https://huggingface.co/AyaanSanadi1234/dino-rl-ppo)
- **CI / CD / CT Pipelines:** [GitHub Actions](https://github.com/AyaanSanadi123/dino-rl/actions)

---

## System Architecture

### 1. Core Engine & Unified Serving
One header-only C++17 physics engine (`dino_engine.hpp`) drives training, evaluation, and the live web app—eliminating training-serving skew.

```text
               ┌──────────────────────────────────────────┐
               │       engine/include/dino_engine.hpp     │
               │  Single DinoState · Physics · Collisions │
               │  Shaped Rewards · 24-Float Observations  │
               └────────────┬─────────────────┬───────────┘
                            │                 │
             (Native C++17) │                 │ (Headless pybind11: dino_cpp)
                            ▼                 ▼
               ┌──────────────────┐  ┌────────────────────────────────────┐
               │ apps/play_human  │  │  Training (rl/)   │ Serving (service/)
               │ Optional Desktop │  │  • SB3 PPO (CPU)  │ • FastAPI + WS
               └──────────────────┘  │  • MLflow logging │ • Pure-NumPy .npz
                                     │  • .zip → .npz    │   (~45 MB RAM)
                                     └───────────────────┴────────┬───────┘
                                                                  ▼
                                                     ┌────────────────────┐
                                                     │ Unified Web Canvas │
                                                     │ Watch AI / Human   │
                                                     └────────────────────┘
```

### 2. Autonomous MLOps Loop (CI + CD + CT)

```text
┌──────────────────────────────────────────────────────────────────────┐
│  GCP Always-Free VM (e2-micro, 24/7 Docker + Watchtower GitOps)      │
│  • Runs dino_cpp + pure-NumPy Actor-Critic (~45 MB RAM, zero Torch)  │
│  • Serves unified 60 FPS Web Canvas & live MLOps telemetry HUD       │
│  • Progressive backoff scheduler: min(15m × 2^(gen // 2), 6h)        │
└───────────────────┬──────────────────────────────────▲───────────────┘
                    │ (1) repository_dispatch webhook  │ (4) Authenticated
                    ▼     (when runs ≥ 50 + cooldown)  │     POST /api/reload
┌──────────────────────────────────────────────────────────────────────┐
│  GitHub Actions — Continuous Training (4-Runner 2×2 Mini Grid Search)│
│  1. Prepare: Pull Champion Gen N from Hugging Face & benchmark       │
│  2. Train:   4 parallel Ubuntu CPUs resume PPO (lr × ent_coef grid)  │
│  3. Gate:    Rank Challengers vs. Champion on identical test seeds   │
│  4. Promote: Upload Gen N+1 + tag gen-(N+1) + update Model Card      │
└───────────────────┬──────────────────────────────────▲───────────────┘
                    ▼                                  │
┌──────────────────────────────────────────────────────────────────────┐
│  Hugging Face Hub Model Registry (AyaanSanadi1234/dino-rl-ppo)       │
│  • champion.zip (SB3 resume) · champion.npz (50 KB live weights)     │
│  • metadata.json · history.json · auto-generated leaderboard README  │
└──────────────────────────────────────────────────────────────────────┘
```

### MLOps & DevOps Highlights

| Pillar | Implementation |
| :--- | :--- |
| **Containerization** | 2-stage Linux [Dockerfile](Dockerfile): Stage 1 compiles headless `dino_cpp` (`-DDINO_BUILD_HUMAN=OFF`); Stage 2 ships a slim Python runtime with **zero compilers and zero PyTorch** (~45 MB live RAM). |
| **Continuous Integration (CI)** | [.github/workflows/ci.yml](.github/workflows/ci.yml) compiles `dino_cpp` on Ubuntu, runs `pytest` (NumPy↔PyTorch parity, resume training, eval gate, WebSockets, hot-reload, auth), and smoke-tests the live Docker container. |
| **Continuous Deployment (CD)** | Green `main` builds push `ghcr.io/ayaansanadi123/dino-rl:latest`; **Watchtower** on the GCP VM automatically pulls and restarts updated containers. |
| **Continuous Training (CT)** | [.github/workflows/retrain.yml](.github/workflows/retrain.yml) runs a 2×2 parallel `strategy.matrix` (`lr ∈ {3e-4, 1e-4}` × `ent_coef ∈ {0.015, 0.005}`), ranks candidates in [rl/select_winner.py](rl/select_winner.py), and only promotes winners that beat the current Champion. |
| **Model Registry & Tracking** | [rl/registry.py](rl/registry.py) versions artifacts (`gen-1`, `gen-2`, …) on Hugging Face Hub with an automated Model Card; [rl/train.py](rl/train.py) supports optional local **MLflow** experiment tracking (`--mlflow`). |
| **Zero-Downtime Serving** | [service/policy.py](service/policy.py) runs pure-NumPy inference on exported `.npz` weights and atomically hot-reloads new generations via `POST /api/reload` protected by `X-Reload-Secret`. |

---

## Repository Layout

```text
dino-rl/
├── CMakeLists.txt                  # Builds headless dino_cpp (and optional Raylib play_human)
├── Dockerfile                      # 2-stage headless Linux serving image (zero PyTorch)
├── docker-compose.yml              # Local containerized run with mounted models/
├── deploy/
│   ├── docker-compose.prod.yml     # Production GHCR + Watchtower compose stack
│   └── setup_vm.sh                 # One-command Ubuntu GCP VM bootstrap script
├── .github/workflows/
│   ├── ci.yml                      # C++ build, pytest, Docker smoke test, GHCR publish
│   └── retrain.yml                 # 3-stage 2×2 Mini Grid Search + Eval Gate + HF promote
├── engine/                         # Pure C++17 game engine, ring buffer & pybind11 module
├── rl/
│   ├── env.py                      # Gymnasium wrapper over dino_cpp
│   ├── policy_io.py                # SB3 .zip → .npz exporter & pure-NumPy Actor-Critic
│   ├── train.py                    # PPO training (--resume-from, --ent-coef, --mlflow)
│   ├── evaluate.py                 # .zip/.npz evaluator & Champion-vs-Challenger gate
│   ├── select_winner.py            # Grid Search ranker & GitHub Actions summary table
│   └── registry.py                 # Hugging Face Hub upload/download + stdlib HTTPS fetcher
├── service/
│   ├── app.py                      # FastAPI + WebSocket server (--mode both|ai|human)
│   ├── runner.py                   # 24/7 shared AI loop & per-player Human sessions
│   ├── policy.py                   # Thread-safe atomic model loader & remote HF hot-reload
│   ├── scheduler.py                # Exponential-backoff trigger & GitHub webhook client
│   └── static/                     # Unified 60 FPS HTML5 Canvas renderer & MLOps HUD
├── tests/
│   └── test_pipeline.py            # End-to-end unit & integration test suite
└── assets/                         # Shared pixel sprites
```

---

## State, Action & Reward Design

- **Observation (`24` normalized floats):**
  - `4` player features: altitude, vertical velocity, ducking flag, and normalized speed (`7.0 → 16.0`).
  - `5 × 4` active threat slots (FIFO): relative distance, elevation (`0` cactus, `35` mid bird, `65` high bird), width, and height.
- **Actions (`Discrete(3)`):** `0 = RUN`, `1 = JUMP`, `2 = DUCK / FAST-FALL`.
- **Network (`11,780` params total):** Separate `24 → 64 → 64 → 3` Actor (`Tanh`) and `24 → 64 → 64 → 1` Critic (`Tanh`).
- **Rewards:** `+0.01`/tick alive, `+1.0`/cleared obstacle, `-0.02` jump-initiation tax, `-0.003` ground-duck micro-tax, `-1.0` on collision.

---

## Quickstart

### Run With Docker (Fastest)
```bash
# Optional: sync the latest cloud Champion from Hugging Face Hub on startup
DINO_HF_REPO=AyaanSanadi1234/dino-rl-ppo docker compose up --build -d
```
Open **http://127.0.0.1:8000** to watch the live AI or click **Play Human** (`Space`/`↑` jump, `↓` duck).

### Local Development & Training
```bash
# 1. Create virtualenv & install dependencies
python3.12 -m venv .venv
.venv/bin/pip install -r rl/requirements.txt

# 2. Build headless C++ extension (omit -DDINO_BUILD_HUMAN=OFF to also build native play_human)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DDINO_BUILD_HUMAN=OFF -DPython_EXECUTABLE=.venv/bin/python
cmake --build build --target dino_cpp -j

# 3. Run the unified web app locally
.venv/bin/python -m service.app --mode both --port 8000

# 4. Train incrementally with optional local MLflow tracking
.venv/bin/python -m rl.train --timesteps 300000 --n-envs 8 --generation 1 --no-early-stop --mlflow
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# 5. Run the test suite
.venv/bin/pytest -v
```

---

## Training Telemetry & Policy Architecture

![PPO Training Metrics](docs/ppo_training_metrics.png)

![Actor-Critic Policy Architecture](docs/actor_critic_architecture.png)
