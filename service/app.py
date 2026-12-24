"""Unified FastAPI + WebSocket serving backend for Dino RL (AI & Human modes)."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import hmac
import os
from pathlib import Path
import time
from typing import Any

from fastapi import Body, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from service.policy import PolicyManager
from service.runner import AIRunner, HumanSession, load_dino_cpp
from service.scheduler import RetrainScheduler

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "best_model.npz"
VALID_MODES = ("both", "ai", "human")


class ReloadRequest(BaseModel):
    model_path: str | None = None
    pull_remote: bool | None = None


def create_app(
    mode: str = "both",
    model_path: Path | str | None = None,
    retrain_every: int = 50,
    fps: int = 60,
    hf_repo: str | None = None,
    hf_base_url: str = "https://huggingface.co",
    cooldown_base_min: float = 15.0,
    cooldown_max_min: float = 360.0,
    gh_repo: str | None = None,
    gh_token: str | None = None,
    reload_secret: str | None = None,
) -> FastAPI:
    """Create the unified FastAPI application for AI and/or Human Dino play."""
    normalized_mode = mode.strip().lower()
    if normalized_mode not in VALID_MODES:
        raise ValueError(f"Invalid mode '{mode}'. Expected one of {VALID_MODES}.")

    target_fps = max(1, int(fps))
    retrain_interval = max(1, int(retrain_every))
    dino_cpp = load_dino_cpp()

    effective_model_path = (
        Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    )
    policy_manager = PolicyManager(
        model_path=effective_model_path,
        hf_repo=hf_repo,
        hf_base_url=hf_base_url,
    )

    effective_reload_secret = reload_secret.strip() if reload_secret and reload_secret.strip() else None
    scheduler = RetrainScheduler(
        retrain_every=retrain_interval,
        base_cooldown_min=cooldown_base_min,
        max_cooldown_min=cooldown_max_min,
        gh_repo=gh_repo,
        gh_token=gh_token,
    )

    ai_runner: AIRunner | None = (
        AIRunner(
            policy_manager=policy_manager,
            retrain_every=retrain_interval,
            target_fps=target_fps,
            scheduler=scheduler,
        )
        if normalized_mode in ("ai", "both")
        else None
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if ai_runner is not None:
            await ai_runner.start()
        try:
            yield
        finally:
            if ai_runner is not None:
                await ai_runner.stop()

    app = FastAPI(title="Dino RL Service", lifespan=lifespan)
    app.state.mode = normalized_mode
    app.state.policy_manager = policy_manager
    app.state.ai_runner = ai_runner
    app.state.retrain_every = retrain_interval
    app.state.fps = target_fps

    assets_dir = REPO_ROOT / "assets"
    static_dir = REPO_ROOT / "service" / "static"
    app.mount(
        "/assets",
        StaticFiles(directory=str(assets_dir), check_dir=False),
        name="assets",
    )
    app.mount(
        "/static",
        StaticFiles(directory=str(static_dir), check_dir=False),
        name="static",
    )

    @app.get("/")
    async def index() -> FileResponse:
        index_path = static_dir / "index.html"
        if not index_path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Frontend entry not found at {index_path}",
            )
        return FileResponse(index_path)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "mode": normalized_mode,
            "generation": policy_manager.generation,
            "ai_running": bool(ai_runner.is_running) if ai_runner is not None else False,
        }

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return {
            "mode": normalized_mode,
            "screen_width": int(dino_cpp.SCREEN_WIDTH),
            "screen_height": int(dino_cpp.SCREEN_HEIGHT),
            "ground_y": float(dino_cpp.GROUND_Y),
            "player_x": float(dino_cpp.PLAYER_X),
            "player_w": float(dino_cpp.PLAYER_W),
            "player_h_stand": float(dino_cpp.PLAYER_H_STAND),
            "player_h_duck": float(dino_cpp.PLAYER_H_DUCK),
            "initial_speed": float(dino_cpp.INITIAL_SPEED),
            "max_speed": float(dino_cpp.MAX_SPEED),
            "retrain_every": retrain_interval,
        }

    @app.get("/api/stats")
    async def get_stats() -> dict[str, Any]:
        if ai_runner is not None:
            return ai_runner.get_stats()
        return {
            "generation": policy_manager.generation,
            "model_source": policy_manager.source,
            "total_runs": 0,
            "runs_since_retrain": 0,
            "retrain_every": retrain_interval,
            "high_score": 0,
            "last_score": 0,
            "mean_recent_score": 0.0,
            "recent_scores": [],
            "uptime_sec": 0.0,
            "viewers": 0,
            "retrain_ready": False,
        }

    @app.post("/api/reload")
    async def reload_model(
        payload: ReloadRequest | None = Body(default=None),
        x_reload_secret: str | None = Header(default=None, alias="X-Reload-Secret"),
    ) -> dict[str, Any]:
        if effective_reload_secret is not None:
            if not x_reload_secret or not hmac.compare_digest(
                x_reload_secret, effective_reload_secret
            ):
                raise HTTPException(
                    status_code=401, detail="Invalid or missing X-Reload-Secret header."
                )

        requested_path = payload.model_path if payload is not None else None
        pull_remote = payload.pull_remote if payload is not None else None
        try:
            policy_manager.reload(requested_path, pull_remote=pull_remote)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            raise HTTPException(
                status_code=400, detail=f"Failed to reload model: {exc}"
            ) from exc

        if ai_runner is not None:
            ai_runner.on_model_reloaded()

        return {
            "reloaded": True,
            "generation": policy_manager.generation,
            "model_source": policy_manager.source,
        }

    @app.websocket("/ws/ai")
    async def ws_ai(websocket: WebSocket) -> None:
        await websocket.accept()
        if normalized_mode == "human" or ai_runner is None:
            await websocket.close(code=1008, reason="AI mode is disabled")
            return

        queue = ai_runner.subscribe()
        try:
            while True:
                frame = await queue.get()
                await websocket.send_json(frame)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            ai_runner.unsubscribe(queue)

    @app.websocket("/ws/human")
    async def ws_human(websocket: WebSocket) -> None:
        await websocket.accept()
        if normalized_mode == "ai":
            await websocket.close(code=1008, reason="Human mode is disabled")
            return

        session = HumanSession()
        frame_interval = 1.0 / float(target_fps)

        async def _receive_loop() -> None:
            while True:
                try:
                    msg = await websocket.receive_json()
                except (ValueError, KeyError):
                    continue
                if not isinstance(msg, dict):
                    continue
                msg_type = msg.get("type")
                if msg_type == "input":
                    try:
                        session.set_action(int(msg.get("action", 0)))
                    except (TypeError, ValueError):
                        pass
                elif msg_type == "restart":
                    session.restart()

        async def _send_loop() -> None:
            next_tick = time.perf_counter()
            while True:
                frame = session.step_frame()
                await websocket.send_json(frame)
                next_tick += frame_interval
                now = time.perf_counter()
                sleep_for = next_tick - now
                if sleep_for > 0.0:
                    await asyncio.sleep(sleep_for)
                else:
                    next_tick = now
                    await asyncio.sleep(0)

        recv_task = asyncio.create_task(_receive_loop())
        send_task = asyncio.create_task(_send_loop())
        try:
            done, pending = await asyncio.wait(
                {recv_task, send_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            for task in pending:
                try:
                    await task
                except (asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                    pass
            for task in done:
                try:
                    task.result()
                except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
                    pass
        finally:
            for task in (recv_task, send_task):
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except (asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                        pass

    return app


def create_app_from_env() -> FastAPI:
    """Build the FastAPI app using DINO_* environment variables."""
    mode = os.environ.get("DINO_MODE", "both")
    model_env = os.environ.get("DINO_MODEL_PATH")
    model_path = Path(model_env) if model_env else DEFAULT_MODEL_PATH
    retrain_every = int(os.environ.get("DINO_RETRAIN_EVERY", "50"))
    fps = int(os.environ.get("DINO_FPS", "60"))
    hf_repo = os.environ.get("DINO_HF_REPO") or None
    cooldown_base_min = float(os.environ.get("DINO_COOLDOWN_BASE_MIN", "15"))
    cooldown_max_min = float(os.environ.get("DINO_COOLDOWN_MAX_MIN", "360"))
    gh_repo = os.environ.get("DINO_GH_REPO") or None
    gh_token = os.environ.get("DINO_GH_TOKEN") or None
    reload_secret = os.environ.get("DINO_RELOAD_SECRET") or None
    return create_app(
        mode=mode,
        model_path=model_path,
        retrain_every=retrain_every,
        fps=fps,
        hf_repo=hf_repo,
        cooldown_base_min=cooldown_base_min,
        cooldown_max_min=cooldown_max_min,
        gh_repo=gh_repo,
        gh_token=gh_token,
        reload_secret=reload_secret,
    )


if __name__ != "__main__":
    app = create_app_from_env()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Dino RL FastAPI + WebSocket service")
    parser.add_argument(
        "--mode",
        choices=list(VALID_MODES),
        default=os.environ.get("DINO_MODE", "both"),
        help="Serving mode: both, ai, or human (default: both)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port (default: 8000)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("DINO_MODEL_PATH", str(DEFAULT_MODEL_PATH)),
        help="Path to NumPy .npz policy model (default: models/best_model.npz)",
    )
    parser.add_argument(
        "--retrain-every",
        type=int,
        default=int(os.environ.get("DINO_RETRAIN_EVERY", "50")),
        help="AI runs before signaling retrain_ready (default: 50)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=int(os.environ.get("DINO_FPS", "60")),
        help="Simulation and broadcast FPS (default: 60)",
    )
    parser.add_argument(
        "--hf-repo",
        default=os.environ.get("DINO_HF_REPO", ""),
        help="Optional Hugging Face Model repo ID for remote champion sync (e.g. user/dino-rl-ppo)",
    )
    args = parser.parse_args()

    import uvicorn

    application = create_app(
        mode=args.mode,
        model_path=Path(args.model) if args.model else None,
        retrain_every=args.retrain_every,
        fps=args.fps,
        hf_repo=args.hf_repo or None,
    )
    uvicorn.run(application, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
