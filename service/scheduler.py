"""Progressive exponential-backoff retrain scheduler and GitHub dispatch webhook client.

Uses ONLY the Python standard library so the slim Docker serving container stays
dependency-free and ~45 MB RAM.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

DEFAULT_GH_API_BASE = "https://api.github.com"
DEFAULT_EVENT_TYPE = "retrain-dino"


def compute_cooldown_seconds(
    generation: int,
    base_cooldown_min: float = 15.0,
    max_cooldown_min: float = 360.0,
) -> float:
    """Exponential backoff with cap: min(base_min * 2^(gen // 2), max_min) in seconds."""
    gen = max(0, int(generation))
    base = max(0.0, float(base_cooldown_min))
    cap = max(base, float(max_cooldown_min))
    minutes = min(base * (2 ** (gen // 2)), cap)
    return minutes * 60.0


def trigger_github_retrain(
    gh_repo: str,
    gh_token: str,
    *,
    event_type: str = DEFAULT_EVENT_TYPE,
    payload: dict[str, Any] | None = None,
    api_base: str = DEFAULT_GH_API_BASE,
    timeout: float = 10.0,
) -> int:
    """Fire a GitHub repository_dispatch webhook to trigger .github/workflows/retrain.yml."""
    clean_repo = gh_repo.strip().strip("/")
    url = f"{api_base.rstrip('/')}/repos/{clean_repo}/dispatches"
    body = json.dumps(
        {
            "event_type": event_type,
            "client_payload": payload or {},
        }
    ).encode("utf-8")

    req = Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {gh_token.strip()}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
            "User-Agent": "dino-rl-service/1.0",
        },
    )

    try:
        with urlopen(req, timeout=timeout) as resp:
            status = int(resp.status)
    except HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore")[:200]
        except Exception:
            pass
        raise RuntimeError(
            f"GitHub dispatch failed with HTTP {exc.code}: {exc.reason} {detail}".strip()
        ) from exc
    except URLError as exc:
        raise RuntimeError(f"Network error calling GitHub dispatch: {exc.reason}") from exc

    if status not in (200, 201, 202, 204):
        raise RuntimeError(f"Unexpected HTTP {status} from GitHub dispatch endpoint")
    return status


class RetrainScheduler:
    """Tracks run count + progressive cooldown and fires GitHub Actions retrain webhooks."""

    def __init__(
        self,
        *,
        retrain_every: int = 50,
        base_cooldown_min: float = 15.0,
        max_cooldown_min: float = 360.0,
        in_progress_timeout_min: float = 20.0,
        gh_repo: str | None = None,
        gh_token: str | None = None,
        event_type: str = DEFAULT_EVENT_TYPE,
        api_base: str = DEFAULT_GH_API_BASE,
        clock: Callable[[], float] = time.monotonic,
        dispatch_fn: Callable[..., int] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.retrain_every = max(1, int(retrain_every))
        self.base_cooldown_min = max(0.0, float(base_cooldown_min))
        self.max_cooldown_min = max(self.base_cooldown_min, float(max_cooldown_min))
        self.in_progress_timeout_sec = max(60.0, float(in_progress_timeout_min) * 60.0)
        self.gh_repo = gh_repo.strip() if gh_repo and gh_repo.strip() else None
        self.gh_token = gh_token.strip() if gh_token and gh_token.strip() else None
        self.event_type = event_type
        self.api_base = api_base
        self._clock = clock
        self._dispatch_fn = dispatch_fn or trigger_github_retrain

        self._cycle_start_ts: float = self._clock()
        self._in_progress: bool = False
        self._last_trigger_ts: float | None = None
        self._trigger_count: int = 0
        self._last_trigger_reason: str | None = None
        self._last_error: str | None = None

    @property
    def webhook_enabled(self) -> bool:
        return bool(self.gh_repo and self.gh_token)

    def cooldown_sec_for(self, generation: int) -> float:
        return compute_cooldown_seconds(
            generation,
            base_cooldown_min=self.base_cooldown_min,
            max_cooldown_min=self.max_cooldown_min,
        )

    def _refresh_lock_state(self, now: float) -> None:
        if (
            self._in_progress
            and self._last_trigger_ts is not None
            and (now - self._last_trigger_ts) >= self.in_progress_timeout_sec
        ):
            logger.info("Retrain in-progress lock timed out; unlocking scheduler for next cycle.")
            self._in_progress = False
            self._cycle_start_ts = now

    def should_trigger(self, generation: int, runs_since_retrain: int) -> tuple[bool, str]:
        """Evaluate whether a new retraining cycle should fire right now."""
        with self._lock:
            now = self._clock()
            self._refresh_lock_state(now)

            if self._in_progress:
                return False, "in_progress"

            cooldown = self.cooldown_sec_for(generation)
            elapsed = max(0.0, now - self._cycle_start_ts)

            if runs_since_retrain >= self.retrain_every and elapsed >= cooldown:
                return True, "runs_and_cooldown"

            # Safety valve: if a strong Dino survives for ages without crashing enough times
            if cooldown > 0.0 and elapsed >= 2.0 * cooldown:
                return True, "max_wait_override"

            return False, "waiting"

    def maybe_trigger(
        self,
        generation: int,
        runs_since_retrain: int,
        *,
        extra_payload: dict[str, Any] | None = None,
        background: bool = True,
    ) -> bool:
        """Check trigger conditions and dispatch GitHub webhook if configured."""
        with self._lock:
            ready, reason = self.should_trigger(generation, runs_since_retrain)
            if not ready or not self.webhook_enabled:
                return False

            now = self._clock()
            self._in_progress = True
            self._last_trigger_ts = now
            self._trigger_count += 1
            self._last_trigger_reason = reason
            self._last_error = None

            payload: dict[str, Any] = {
                "generation": int(generation),
                "runs_since_retrain": int(runs_since_retrain),
                "reason": reason,
            }
            if extra_payload:
                payload.update(extra_payload)

            repo = self.gh_repo
            token = self.gh_token

        def _send() -> None:
            assert repo is not None and token is not None
            try:
                status = self._dispatch_fn(
                    repo,
                    token,
                    event_type=self.event_type,
                    payload=payload,
                    api_base=self.api_base,
                )
                logger.info(
                    "Triggered GitHub retrain webhook for %s (gen=%s, reason=%s, http=%s)",
                    repo,
                    generation,
                    reason,
                    status,
                )
            except Exception as exc:
                logger.warning("Failed to trigger GitHub retrain webhook: %s", exc)
                with self._lock:
                    self._last_error = str(exc)
                    # Unlock and reset cycle timer so a network hiccup doesn't spam every second
                    self._in_progress = False
                    self._cycle_start_ts = self._clock()

        if background:
            thread = threading.Thread(target=_send, name="dino-retrain-webhook", daemon=True)
            thread.start()
        else:
            _send()

        return True

    def on_model_reloaded(self, new_generation: int) -> None:
        """Reset cycle timer and unlock scheduler when a new model generation loads."""
        with self._lock:
            self._cycle_start_ts = self._clock()
            self._in_progress = False
            self._last_error = None
            logger.info(
                "RetrainScheduler reset for Gen %d (next cooldown: %.0fs)",
                new_generation,
                self.cooldown_sec_for(new_generation),
            )

    def get_status(self, generation: int, runs_since_retrain: int) -> dict[str, Any]:
        """Return live scheduler telemetry for /api/stats."""
        with self._lock:
            now = self._clock()
            self._refresh_lock_state(now)
            cooldown = self.cooldown_sec_for(generation)
            elapsed = max(0.0, now - self._cycle_start_ts)
            remaining = max(0.0, cooldown - elapsed)
            ready, reason = self.should_trigger(generation, runs_since_retrain)
            return {
                "cooldown_sec": round(cooldown, 1),
                "next_retrain_in_sec": round(remaining, 1),
                "retrain_in_progress": bool(self._in_progress),
                "retrain_ready": bool(ready),
                "retrain_status": reason,
                "webhook_enabled": self.webhook_enabled,
                "trigger_count": int(self._trigger_count),
                "last_trigger_reason": self._last_trigger_reason,
                "last_webhook_error": self._last_error,
            }
