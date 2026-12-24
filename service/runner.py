"""Headless C++ Dino engine runners for shared 24/7 AI mode and per-player Human mode."""

from __future__ import annotations

import asyncio
from collections import deque
from pathlib import Path
import random
import sys
import time
from typing import Any

from service.policy import PolicyManager
from service.scheduler import RetrainScheduler

REPO_ROOT = Path(__file__).resolve().parent.parent
_DINO_CPP_MODULE: Any | None = None


def load_dino_cpp() -> Any:
    """Import compiled C++ extension dino_cpp directly from build/ without gymnasium."""
    global _DINO_CPP_MODULE
    if _DINO_CPP_MODULE is not None:
        return _DINO_CPP_MODULE

    for candidate in (
        REPO_ROOT,
        REPO_ROOT / "build",
        REPO_ROOT / "build" / "Release",
        REPO_ROOT / "build" / "Debug",
    ):
        path_str = str(candidate)
        if candidate.exists() and path_str not in sys.path:
            sys.path.insert(0, path_str)

    try:
        import dino_cpp  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Could not import compiled C++ extension 'dino_cpp'. Build it first from the repo root:\n"
            "  cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"
        ) from exc

    _DINO_CPP_MODULE = dino_cpp
    return dino_cpp


def serialize_obstacles(state: Any) -> list[list[float]]:
    """Serialize active DinoState obstacles into compact [x, y, w, h] lists."""
    return [
        [
            round(float(o.x), 1),
            round(float(o.y), 1),
            round(float(o.width), 1),
            round(float(o.height), 1),
        ]
        for o in state.obstacles
    ]


class AIRunner:
    """Shared 24/7 background AI game loop streaming 60 FPS frames to WebSocket viewers."""

    def __init__(
        self,
        policy_manager: PolicyManager,
        retrain_every: int = 50,
        target_fps: int = 60,
        deterministic: bool = True,
        crash_pause_frames: int = 54,
        scheduler: RetrainScheduler | None = None,
    ) -> None:
        self.dino_cpp = load_dino_cpp()
        self.policy_manager = policy_manager
        self.retrain_every = max(1, int(retrain_every))
        self.target_fps = max(1, int(target_fps))
        self.deterministic = bool(deterministic)
        self.crash_pause_frames = max(1, int(crash_pause_frames))
        self.scheduler = scheduler or RetrainScheduler(retrain_every=self.retrain_every)
        self._ticks_since_sched_check = 0

        self._rng = random.Random()
        self.state = self.dino_cpp.DinoState()
        self._obs = self._reset_episode()
        self.is_game_over = False
        self._crash_pause_remaining = 0

        self._last_action = int(self.dino_cpp.ACTION_RUN)
        self._last_probs: list[float] = [1.0, 0.0, 0.0]
        self._last_value = 0.0

        self.total_runs = 0
        self.runs_since_retrain = 0
        self.high_score = 0
        self.last_score = 0
        self.recent_scores: deque[int] = deque(maxlen=50)
        self.start_time = time.monotonic()

        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self.latest_frame: dict[str, Any] | None = None

    def _next_seed(self) -> int:
        return self._rng.randint(1, 2**31 - 1)

    def _reset_episode(self) -> Any:
        return self.dino_cpp.reset(self.state, self._next_seed())

    @property
    def is_running(self) -> bool:
        return self._running and self._task is not None and not self._task.done()

    async def start(self) -> None:
        """Start the 24/7 background asyncio simulation loop."""
        if self.is_running:
            return
        self._running = True
        self.start_time = time.monotonic()
        self._task = asyncio.create_task(self._run_loop(), name="dino-ai-runner")

    async def stop(self) -> None:
        """Stop the background simulation loop cleanly."""
        self._running = False
        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        """Register a WebSocket viewer with a bounded drop-oldest frame queue."""
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=2)
        self._subscribers.add(queue)
        if self.latest_frame is not None:
            try:
                queue.put_nowait(self.latest_frame)
            except asyncio.QueueFull:
                pass
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        """Remove a disconnected WebSocket viewer queue."""
        self._subscribers.discard(queue)

    def on_model_reloaded(self) -> None:
        """Reset retrain counter, unlock scheduler, and transition to the new generation."""
        self.runs_since_retrain = 0
        self.scheduler.on_model_reloaded(int(self.policy_manager.generation))
        if self.is_game_over:
            # Skip any remaining crash pause so viewers immediately see the new generation
            self._crash_pause_remaining = 0

    def get_stats(self) -> dict[str, Any]:
        """Return live telemetry and retrain progress statistics."""
        mean_recent = (
            sum(self.recent_scores) / len(self.recent_scores)
            if self.recent_scores
            else 0.0
        )
        gen = int(self.policy_manager.generation)
        sched_status = self.scheduler.get_status(gen, int(self.runs_since_retrain))
        return {
            "generation": gen,
            "model_source": str(self.policy_manager.source),
            "total_runs": int(self.total_runs),
            "runs_since_retrain": int(self.runs_since_retrain),
            "retrain_every": int(self.retrain_every),
            "high_score": int(self.high_score),
            "last_score": int(self.last_score),
            "mean_recent_score": round(float(mean_recent), 2),
            "recent_scores": list(self.recent_scores),
            "uptime_sec": round(float(time.monotonic() - self.start_time), 2),
            "viewers": len(self._subscribers),
            **sched_status,
        }

    def _build_frame(self) -> dict[str, Any]:
        return {
            "mode": "ai",
            "y": round(float(self.state.player_y), 2),
            "vy": round(float(self.state.player_vy), 2),
            "duck": bool(self.state.is_ducking),
            "speed": round(float(self.state.game_speed), 3),
            "score": int(self.state.score),
            "ticks": int(self.state.ticks_alive),
            "over": bool(self.is_game_over),
            "action": int(self._last_action),
            "probs": [round(float(p), 4) for p in self._last_probs],
            "v": round(float(self._last_value), 3),
            "gen": int(self.policy_manager.generation),
            "runs": int(self.total_runs),
            "runs_since_retrain": int(self.runs_since_retrain),
            "retrain_every": int(self.retrain_every),
            "high_score": int(self.high_score),
            "obs": serialize_obstacles(self.state),
        }

    def _step_once(self) -> dict[str, Any]:
        if self.is_game_over:
            self._crash_pause_remaining -= 1
            if self._crash_pause_remaining > 0:
                return self._build_frame()
            self._obs = self._reset_episode()
            self.is_game_over = False

        action, probs, value = self.policy_manager.predict(
            self._obs, deterministic=self.deterministic
        )
        # max_ticks=0 disables episode truncation for endless AI runs
        obs, _reward, terminated, _truncated = self.dino_cpp.step(
            self.state, int(action), 0
        )
        self._obs = obs
        self._last_action = int(action)
        self._last_probs = probs
        self._last_value = float(value)

        current_score = int(self.state.score)
        if current_score > self.high_score:
            self.high_score = current_score

        if terminated:
            self.is_game_over = True
            self._crash_pause_remaining = self.crash_pause_frames
            self.total_runs += 1
            self.runs_since_retrain += 1
            self.last_score = current_score
            self.recent_scores.append(current_score)
            self._check_scheduler()

        self._ticks_since_sched_check += 1
        if self._ticks_since_sched_check >= self.target_fps:
            self._ticks_since_sched_check = 0
            self._check_scheduler()

        return self._build_frame()

    def _check_scheduler(self) -> None:
        self.scheduler.maybe_trigger(
            int(self.policy_manager.generation),
            int(self.runs_since_retrain),
            extra_payload={
                "total_runs": int(self.total_runs),
                "high_score": int(self.high_score),
                "last_score": int(self.last_score),
            },
        )

    def _broadcast(self, frame: dict[str, Any]) -> None:
        self.latest_frame = frame
        if not self._subscribers:
            return
        for queue in tuple(self._subscribers):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(frame)
            except asyncio.QueueFull:
                pass

    async def _run_loop(self) -> None:
        frame_interval = 1.0 / float(self.target_fps)
        next_tick = time.perf_counter()

        while self._running:
            frame = self._step_once()
            self._broadcast(frame)

            next_tick += frame_interval
            now = time.perf_counter()
            sleep_for = next_tick - now
            if sleep_for > 0.0:
                await asyncio.sleep(sleep_for)
            else:
                next_tick = now
                await asyncio.sleep(0)


class HumanSession:
    """Per-WebSocket isolated C++ DinoState session driven by player keyboard inputs."""

    def __init__(self) -> None:
        self.dino_cpp = load_dino_cpp()
        self._rng = random.Random()
        self.state = self.dino_cpp.DinoState()
        self.action = int(self.dino_cpp.ACTION_RUN)
        self.is_game_over = False
        self.high_score = 0
        self.runs = 0
        self._reset_state()

    def _next_seed(self) -> int:
        return self._rng.randint(1, 2**31 - 1)

    def _reset_state(self) -> None:
        self.dino_cpp.reset(self.state, self._next_seed())

    def set_action(self, action: int) -> None:
        """Update the player's current discrete action (0=Run, 1=Jump, 2=Duck)."""
        act = int(action)
        if act in (0, 1, 2):
            self.action = act

    def restart(self) -> None:
        """Reset this player's private DinoState to start a new run."""
        self._reset_state()
        self.is_game_over = False
        self.action = int(self.dino_cpp.ACTION_RUN)

    def step_frame(self) -> dict[str, Any]:
        """Advance the player's game by one tick (if alive) and return the broadcast frame."""
        if not self.is_game_over:
            _obs, _reward, terminated, _truncated = self.dino_cpp.step(
                self.state, int(self.action), 0
            )
            current_score = int(self.state.score)
            if current_score > self.high_score:
                self.high_score = current_score
            if terminated:
                self.is_game_over = True
                self.runs += 1

        return {
            "mode": "human",
            "y": round(float(self.state.player_y), 2),
            "vy": round(float(self.state.player_vy), 2),
            "duck": bool(self.state.is_ducking),
            "speed": round(float(self.state.game_speed), 3),
            "score": int(self.state.score),
            "ticks": int(self.state.ticks_alive),
            "over": bool(self.is_game_over),
            "action": int(self.action),
            "probs": None,
            "v": None,
            "gen": None,
            "runs": int(self.runs),
            "runs_since_retrain": None,
            "retrain_every": None,
            "high_score": int(self.high_score),
            "obs": serialize_obstacles(self.state),
        }
