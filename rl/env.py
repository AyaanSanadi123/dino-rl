from pathlib import Path
import sys
import gymnasium as gym
from gymnasium import spaces
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "best_model.zip"

# Automatically locate compiled dino_cpp extension from common CMake output dirs
for _candidate in (
    REPO_ROOT,
    REPO_ROOT / "build",
    REPO_ROOT / "build" / "Release",
    REPO_ROOT / "build" / "Debug",
):
    _path_str = str(_candidate)
    if _candidate.exists() and _path_str not in sys.path:
        sys.path.insert(0, _path_str)

try:
    import dino_cpp
except ImportError as exc:
    raise ImportError(
        "Could not import compiled C++ extension 'dino_cpp'. Build it first from the repo root:\n"
        "  cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"
    ) from exc


class DinoEnv(gym.Env):
    """Thin Gymnasium wrapper around the unified C++ DinoState and engine."""

    metadata = {"render_modes": []}

    def __init__(self, max_ticks: int = dino_cpp.DEFAULT_MAX_TICKS):
        super().__init__()
        self.max_ticks = int(max_ticks)
        self.state = dino_cpp.DinoState()

        # 0 = Run/Stand, 1 = Jump, 2 = Duck/Fast-Fall
        self.action_space = spaces.Discrete(dino_cpp.NUM_ACTIONS)

        # 24 normalized floats: 4 player features + 5 active threats * 4 features
        self.observation_space = spaces.Box(
            low=-2.0,
            high=2.0,
            shape=(dino_cpp.OBS_DIM,),
            dtype=np.float32,
        )

        self.rng = np.random.default_rng()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        cpp_seed = int(self.rng.integers(1, 2**31 - 1))
        obs = dino_cpp.reset(self.state, cpp_seed)
        info = {
            "score": self.state.score,
            "ticks_alive": self.state.ticks_alive,
        }
        return obs, info

    def step(self, action: int):
        obs, reward, terminated, truncated = dino_cpp.step(
            self.state, int(action), self.max_ticks
        )
        info = {
            "score": self.state.score,
            "ticks_alive": self.state.ticks_alive,
            "game_speed": self.state.game_speed,
        }
        return obs, float(reward), bool(terminated), bool(truncated), info
