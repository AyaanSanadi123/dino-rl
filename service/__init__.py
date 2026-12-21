"""Lightweight FastAPI + WebSocket serving backend for Dino RL."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

__all__ = ["REPO_ROOT"]
