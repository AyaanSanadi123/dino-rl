"""Reinforcement Learning suite for Dino RL (C++ engine -> SB3 Actor-Critic PPO)."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "best_model.zip"

__all__ = ["DinoEnv", "REPO_ROOT", "DEFAULT_MODEL_PATH"]


def __getattr__(name: str):
    if name == "DinoEnv":
        from .env import DinoEnv

        return DinoEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
