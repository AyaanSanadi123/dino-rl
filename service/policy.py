"""Thread-safe hot-reloadable policy manager backed by NumPy actor-critic inference."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
import sys
import threading
from typing import Any

import numpy as np

from rl.registry import DEFAULT_HF_BASE_URL, fetch_remote_npz

logger = logging.getLogger(__name__)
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

    def __init__(
        self,
        model_path: Path | str | None = None,
        hf_repo: str | None = None,
        hf_base_url: str = DEFAULT_HF_BASE_URL,
        sync_on_start: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._policy_cls = _load_numpy_actor_critic()
        self.model_path: Path | None = Path(model_path) if model_path is not None else None
        self.hf_repo: str | None = hf_repo.strip() if hf_repo and hf_repo.strip() else None
        self.hf_base_url: str = hf_base_url

        if self.hf_repo and sync_on_start:
            self._try_sync_remote()

        resolved = _resolve_model_path(self.model_path)
        if resolved is not None and resolved.is_file() and resolved.suffix.lower() == ".npz":
            self.model_path = resolved
            self._policy = self._policy_cls.load(resolved)
            if self.hf_repo:
                self._policy.metadata["source"] = f"hf:{self.hf_repo}"
        else:
            self._policy = self._policy_cls.random_init(seed=42, generation=0)
            if not isinstance(getattr(self._policy, "metadata", None), dict):
                self._policy.metadata = {}
            self._policy.metadata["source"] = "random_gen0"

    def _try_sync_remote(self, dest_path: Path | None = None) -> Path | None:
        """Attempt to download champion.npz from Hugging Face Hub without crashing on offline/empty."""
        if not self.hf_repo:
            return None
        target = dest_path or self.model_path or (REPO_ROOT / "models" / "best_model.npz")
        try:
            downloaded = fetch_remote_npz(
                self.hf_repo,
                target,
                base_url=self.hf_base_url,
            )
            if downloaded is not None:
                logger.info("Synced remote champion from %s -> %s", self.hf_repo, downloaded)
            else:
                logger.info("Remote repo %s has no champion.npz yet; using local/Gen 0.", self.hf_repo)
            return downloaded
        except Exception as exc:
            logger.warning("Remote sync from %s failed (%s); falling back to local/Gen 0.", self.hf_repo, exc)
            return None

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

    def reload(
        self,
        model_path: Path | str | None = None,
        *,
        pull_remote: bool | None = None,
    ) -> dict[str, Any]:
        """Atomically reload a .npz policy (optionally syncing from Hugging Face Hub first)."""
        should_pull = pull_remote if pull_remote is not None else (
            self.hf_repo is not None and model_path is None
        )
        pulled_from_hf = False

        if should_pull:
            if not self.hf_repo:
                raise ValueError("pull_remote=True requested, but DINO_HF_REPO is not configured.")
            dest = Path(model_path) if model_path is not None else (
                self.model_path or (REPO_ROOT / "models" / "best_model.npz")
            )
            downloaded = fetch_remote_npz(
                self.hf_repo,
                dest,
                base_url=self.hf_base_url,
            )
            if downloaded is None:
                raise FileNotFoundError(
                    f"Remote repo '{self.hf_repo}' does not contain champion.npz yet."
                )
            target = downloaded
            pulled_from_hf = True
        else:
            requested = model_path if model_path is not None else self.model_path
            target = _resolve_model_path(requested)
            if target is None or not target.is_file():
                raise FileNotFoundError(f"Model file not found: {requested}")

        new_policy = self._policy_cls.load(target)
        if pulled_from_hf and self.hf_repo:
            new_policy.metadata["source"] = f"hf:{self.hf_repo}"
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
