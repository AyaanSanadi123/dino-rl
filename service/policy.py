"""Thread-safe hot-reloadable policy manager backed by NumPy actor-critic inference."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import threading
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_numpy_actor_critic() -> type:
    """Import NumpyActorCritic from rl.policy_io without pulling in torch or gymnasium."""
    repo_str = str(REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    try:
        from rl.policy_io import NumpyActorCritic  # type: ignore[import-not-found]

        return NumpyActorCritic
    except ImportError:
        policy_io_path = REPO_ROOT / "rl" / "policy_io.py"
        if not policy_io_path.is_file():
            raise
        # Fallback if rl/__init__.py eagerly imports optional training deps (e.g. gymnasium)
        spec = importlib.util.spec_from_file_location("rl_policy_io", policy_io_path)
        if spec is None or spec.loader is None:
            raise
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.NumpyActorCritic


def _resolve_model_path(path: Path | str | None) -> Path | None:
    if path is None:
        return None
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    if not candidate.is_absolute():
        repo_candidate = REPO_ROOT / candidate
        if repo_candidate.is_file():
            return repo_candidate
    return candidate


class PolicyManager:
    """Manages the active NumpyActorCritic model with atomic, lock-protected hot reload."""

    def __init__(self, model_path: Path | str | None = None) -> None:
        self._lock = threading.RLock()
        self._policy_cls = _load_numpy_actor_critic()
        self.model_path: Path | None = Path(model_path) if model_path is not None else None

        resolved = _resolve_model_path(self.model_path)
        if resolved is not None and resolved.is_file() and resolved.suffix.lower() == ".npz":
            self.model_path = resolved
            self._policy = self._policy_cls.load(resolved)
        else:
            self._policy = self._policy_cls.random_init(seed=42, generation=0)
            if not isinstance(getattr(self._policy, "metadata", None), dict):
                self._policy.metadata = {}
            self._policy.metadata["source"] = "random_gen0"

    def predict(
        self,
        obs: np.ndarray,
        deterministic: bool = True,
    ) -> tuple[int, list[float], float]:
        """Run lightweight NumPy forward pass on the active policy."""
        with self._lock:
            policy = self._policy

        action, probs, value = policy.predict(obs, deterministic=deterministic)
        return int(action), [float(p) for p in probs], float(value)

    def reload(self, model_path: Path | str | None = None) -> dict[str, Any]:
        """Atomically reload a .npz policy from disk and return its metadata."""
        requested = model_path if model_path is not None else self.model_path
        target = _resolve_model_path(requested)
        if target is None or not target.is_file():
            raise FileNotFoundError(f"Model file not found: {requested}")

        new_policy = self._policy_cls.load(target)
        with self._lock:
            self._policy = new_policy
            self.model_path = target
            return dict(self._policy.metadata)

    @property
    def generation(self) -> int:
        with self._lock:
            return int(self._policy.metadata.get("generation", 0))

    @property
    def source(self) -> str:
        with self._lock:
            return str(self._policy.metadata.get("source", "unknown"))

    @property
    def metadata(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._policy.metadata)
