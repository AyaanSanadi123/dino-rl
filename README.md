# Dino RL

A clean, high-speed Chrome Dino Reinforcement Learning environment powered by **one header-only C++17 game engine and canonical `DinoState`** that drives both 60 FPS Raylib gameplay and a vectorized **Actor-Critic PPO** agent.

![Dino RL 3-Biome Visual Showcase](docs/visual_showcase.png)

---

## Architecture

```text
                ┌──────────────────────────────────────────┐
                │       engine/include/dino_engine.hpp     │
                │  Single DinoState · Physics · Collisions │
                │  Shaped Rewards · 24-Float Observations  │
                └────────────┬─────────────────┬───────────┘
                             │                 │
              (Native C++17) │                 │ (Headless pybind11: dino_cpp)
                             ▼                 ▼
                ┌────────────────────┐  ┌────────────────────────────────┐
                │ apps/play_human    │  │ rl/env.py (DinoEnv)            │
                │ Raylib 60 FPS App  │  │ Vectorized Gymnasium Wrapper   │
                └────────────────────┘  └──────────────┬─────────────────┘
                                                       │
                                          24-float obs │ ▲ action ∈ {0, 1, 2}
                                                       ▼ │
                                        ┌────────────────────────────────┐
                                        │ Actor-Critic PPO (SB3/PyTorch) │
                                        │  • Actor  π(a|s): 24→64→64→3   │
                                        │  • Critic V(s)  : 24→64→64→1   │
                                        └────────────────────────────────┘
```

## Repository Layout

```text
dino-rl/
├── CMakeLists.txt                  # Builds play_human (Raylib) and dino_cpp (headless pybind11)
├── assets/                         # Single shared sprite directory (Dino, cacti, pterodactyls)
├── apps/
│   └── play_human.cpp              # Playable 60 FPS desktop game
├── engine/
│   ├── include/
│   │   ├── compat.hpp              # Portable HOST_DEVICE / FORCE_INLINE macros
│   │   ├── obstacle_queue.hpp      # Fixed-capacity O(1) circular obstacle ring buffer
│   │   ├── dino_engine.hpp         # Canonical DinoState, step(), reset(), and extract_obs()
│   │   └── renderer.hpp            # Raylib 2D renderer interface
│   ├── src/
│   │   └── renderer.cpp            # Raylib renderer implementation
│   └── bindings/
│       └── pybind_module.cpp       # Headless pybind11 module (dino_cpp)
├── rl/
│   ├── requirements.txt            # Python RL & visualization dependencies
│   ├── env.py                      # Thin Gymnasium wrapper over dino_cpp
│   ├── train.py                    # Vectorized Actor-Critic PPO training with early stopping
│   ├── evaluate.py                 # Deterministic multi-episode evaluation & summary metrics
│   ├── inspect_policy.py           # Actor-Critic network inspector & live forward-pass test
│   └── play_ai.py                  # Live 60 FPS visualizer with Actor action & Critic V(s) HUD
└── docs/
    ├── ppo_training_metrics.png
    └── actor_critic_architecture.png
```

---

## State, Action & Reward Design

- **State (`DinoState` → 24 normalized floats):**
  - `4` player features: normalized altitude, vertical velocity, ducking flag, and normalized game speed (`7.0 → 16.0`).
  - `5 × 4` active threat features in FIFO order: relative horizontal distance, elevation (`0` ground cactus, `35` mid bird, `65` high bird), width, and height (empty slots padded with `[1.5, 0, 0, 0]`).
- **Actions (`Discrete(3)`):** `0 = RUN`, `1 = JUMP`, `2 = DUCK / FAST-FALL`.
- **Rewards:** `+0.01` per frame survived, `+1.0` per cleared obstacle, `-0.02` jump-initiation tax, `-0.003` ground-duck micro-tax (prevents degenerate permanent ducking), and `-1.0` on collision.

---

## Quickstart

### 1. Install Python Dependencies

```bash
pip install -r rl/requirements.txt
```

### 2. Build C++ Engine, `play_human`, and `dino_cpp`

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

*(For headless servers without X11/OpenGL headers, pass `-DDINO_BUILD_HUMAN=OFF` to build only `dino_cpp`.)*

### 3. Play as a Human

```bash
./build/play_human
```

### 4. Train, Evaluate & Watch the Actor-Critic Agent

```bash
# Train vectorized PPO across 8 parallel C++ environments
python -m rl.train --timesteps 5000000 --n-envs 8 --device cpu

# Inspect Actor (pi) & Critic (vf) architecture and sample forward pass
python -m rl.inspect_policy

# Run deterministic evaluation episodes
python -m rl.evaluate --episodes 10

# Watch the trained agent play live at 60 FPS
python -m rl.play_ai
```

---

## Training Telemetry & Policy Architecture

![PPO Training Metrics](docs/ppo_training_metrics.png)

![Actor-Critic Policy Architecture](docs/actor_critic_architecture.png)
