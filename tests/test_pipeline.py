"""End-to-end tests for RL policy I/O, incremental training, and unified web service."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_serving_imports_without_torch_or_gymnasium():
    """Ensure serving layer stays lightweight with zero torch, gymnasium, hf_hub, or mlflow imports."""
    code = (
        "import sys\n"
        "import rl.policy_io\n"
        "import rl.registry\n"
        "import service.app\n"
        "for bad in ('torch', 'gymnasium', 'huggingface_hub', 'mlflow'):\n"
        "    assert bad not in sys.modules, f'{bad} was unexpectedly imported'\n"
        "print('LIGHTWEIGHT_OK')\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LIGHTWEIGHT_OK" in res.stdout


def test_numpy_policy_matches_sb3_pytorch(tmp_path: Path):
    """Exported .npz NumpyActorCritic must match SB3 PyTorch Actor & Critic outputs."""
    import torch
    from stable_baselines3 import PPO
    from rl.env import DinoEnv
    from rl.policy_io import NumpyActorCritic, export_sb3_to_npz

    env = DinoEnv()
    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])),
        device="cpu",
        seed=7,
    )
    npz_path = tmp_path / "test_gen1.npz"
    export_sb3_to_npz(model, npz_path, generation=1, timesteps=1024, mean_score=250.0)

    loaded = NumpyActorCritic.load(npz_path)
    assert loaded.metadata["generation"] == 1
    assert loaded.metadata["timesteps"] == 1024

    rng = np.random.default_rng(123)
    for _ in range(25):
        obs = rng.uniform(-1.0, 1.5, size=(24,)).astype(np.float32)
        np_action, np_probs, np_val = loaded.predict(obs, deterministic=True)

        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            pt_probs = model.policy.get_distribution(obs_t).distribution.probs.squeeze(0).cpu().numpy()
            pt_val = float(model.policy.predict_values(obs_t).item())
        pt_action = int(np.argmax(pt_probs))

        assert np_action == pt_action
        assert np.allclose(np_probs, pt_probs, atol=1e-5)
        assert abs(np_val - pt_val) < 1e-5


def test_incremental_training_and_eval_gate(tmp_path: Path):
    """Verify Gen 1 -> Gen 2 incremental resume training, .npz export, and eval JSON gate."""
    models_g1 = tmp_path / "g1"
    models_g2 = tmp_path / "g2"
    logs_dir = tmp_path / "logs"

    # Gen 1 short training run
    subprocess.run(
        [
            sys.executable, "-m", "rl.train",
            "--timesteps", "2048",
            "--n-envs", "2",
            "--n-steps", "512",
            "--batch-size", "128",
            "--n-epochs", "2",
            "--generation", "1",
            "--no-early-stop",
            "--models-dir", str(models_g1),
            "--logs-dir", str(logs_dir / "g1"),
        ],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    assert (models_g1 / "final_model.zip").exists()
    assert (models_g1 / "final_model.npz").exists()

    # Gen 2 resume training from Gen 1
    subprocess.run(
        [
            sys.executable, "-m", "rl.train",
            "--resume-from", str(models_g1 / "final_model.zip"),
            "--timesteps", "2048",
            "--n-envs", "2",
            "--n-steps", "512",
            "--batch-size", "128",
            "--n-epochs", "2",
            "--generation", "2",
            "--no-early-stop",
            "--models-dir", str(models_g2),
            "--logs-dir", str(logs_dir / "g2"),
        ],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    assert (models_g2 / "final_model.npz").exists()

    # Evaluate Gen 2 .npz against Gen 1 .npz with JSON output
    eval_json = tmp_path / "eval.json"
    eval_res = subprocess.run(
        [
            sys.executable, "-m", "rl.evaluate",
            "--model", str(models_g2 / "final_model.npz"),
            "--compare-against", str(models_g1 / "final_model.npz"),
            "--episodes", "2",
            "--max-ticks", "300",
            "--json-out", str(eval_json),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    # Exit code is 0 (PROMOTED) or 1 (REJECTED), never a crash
    assert eval_res.returncode in (0, 1), eval_res.stderr
    report = json.loads(eval_json.read_text())
    assert "mean_score" in report
    assert "champion" in report
    assert isinstance(report["promoted"], bool)


def test_unified_web_service_ai_human_and_hot_reload(tmp_path: Path):
    """Test FastAPI endpoints, /ws/ai, /ws/human keyboard jump, and live POST /api/reload."""
    from rl.policy_io import NumpyActorCritic
    from service.app import create_app

    missing_model = tmp_path / "nonexistent.npz"
    app = create_app(mode="both", model_path=missing_model, retrain_every=25, fps=60)

    with TestClient(app) as client:
        # 1. Static & health endpoints
        assert client.get("/").status_code == 200
        assert client.get("/static/renderer.js").status_code == 200
        assert client.get("/assets/dino_run1.png").status_code == 200

        health = client.get("/health").json()
        assert health["status"] == "ok"
        assert health["generation"] == 0
        assert health["ai_running"] is True

        cfg = client.get("/api/config").json()
        assert cfg["mode"] == "both"
        assert cfg["screen_width"] == 800
        assert cfg["retrain_every"] == 25

        # 2. WebSocket AI stream
        with client.websocket_connect("/ws/ai") as ws_ai:
            frame = ws_ai.receive_json()
            assert frame["mode"] == "ai"
            assert frame["gen"] == 0
            assert len(frame["probs"]) == 3
            assert isinstance(frame["v"], float)
            assert isinstance(frame["obs"], list)

        # 3. WebSocket Human interactive jump test
        with client.websocket_connect("/ws/human") as ws_human:
            first = ws_human.receive_json()
            assert first["mode"] == "human"
            assert first["probs"] is None

            ws_human.send_json({"type": "input", "action": 1})  # JUMP
            jumped = False
            for _ in range(15):
                f = ws_human.receive_json()
                if f["y"] > 0.0:
                    jumped = True
                    break
            assert jumped, "Human JUMP input did not make Dino jump!"

        # 4. Hot-reload Gen 0 -> Gen 3 without restarting server
        gen3_path = tmp_path / "gen3.npz"
        NumpyActorCritic.random_init(seed=99, generation=3).save(gen3_path)

        resp = client.post("/api/reload", json={"model_path": str(gen3_path)})
        assert resp.status_code == 200
        body = resp.json()
        assert body["reloaded"] is True
        assert body["generation"] == 3

        stats = client.get("/api/stats").json()
        assert stats["generation"] == 3
        assert stats["runs_since_retrain"] == 0

        # 5. Missing model reload returns 404
        resp_404 = client.post("/api/reload", json={"model_path": str(tmp_path / "nope.npz")})
        assert resp_404.status_code == 404


def test_mode_enforcement(tmp_path: Path):
    """Ensure --mode ai rejects /ws/human and --mode human rejects /ws/ai."""
    from starlette.websockets import WebSocketDisconnect
    from service.app import create_app

    ai_only = create_app(mode="ai", model_path=tmp_path / "none.npz")
    with TestClient(ai_only) as client:
        with pytest.raises(WebSocketDisconnect) as exc:
            with client.websocket_connect("/ws/human") as ws:
                ws.receive_json()
        assert exc.value.code == 1008

    human_only = create_app(mode="human", model_path=tmp_path / "none.npz")
    with TestClient(human_only) as client:
        assert client.get("/health").json()["ai_running"] is False
        with pytest.raises(WebSocketDisconnect) as exc:
            with client.websocket_connect("/ws/ai") as ws:
                ws.receive_json()
        assert exc.value.code == 1008


def test_remote_hf_sync_and_hot_reload(tmp_path: Path):
    """Verify stdlib fetch_remote_npz, 404 Gen-0 fallback, remote hot-reload, and Model Card."""
    from unittest.mock import patch
    from urllib.error import HTTPError

    from rl.policy_io import NumpyActorCritic
    from rl.registry import build_model_card, fetch_remote_npz
    from service.app import create_app

    # Simulated public HF Hub store: url -> raw bytes (no local TCP port needed)
    remote_files: dict[str, bytes] = {}
    expected_url = "https://huggingface.co/testuser/dino-rl-ppo/resolve/main/champion.npz"

    class _FakeResp:
        def __init__(self, data: bytes) -> None:
            self.status = 200
            self._data = data

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    def _fake_urlopen(req, timeout=10.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url not in remote_files:
            raise HTTPError(url, 404, "Not Found", {}, None)
        return _FakeResp(remote_files[url])

    local_npz = tmp_path / "models" / "best_model.npz"

    with patch("rl.registry.urlopen", side_effect=_fake_urlopen):
        # 1. Empty remote repo (404) returns None cleanly and app boots on Gen 0
        assert fetch_remote_npz("testuser/dino-rl-ppo", local_npz) is None

        app = create_app(
            mode="both",
            model_path=local_npz,
            hf_repo="testuser/dino-rl-ppo",
        )
        with TestClient(app) as client:
            assert client.get("/health").json()["generation"] == 0

            # 2. Publish Gen 4 to mocked HF repo, then trigger remote hot-reload
            staged_npz = tmp_path / "staged_gen4.npz"
            NumpyActorCritic.random_init(seed=44, generation=4).save(staged_npz)
            remote_files[expected_url] = staged_npz.read_bytes()

            resp = client.post("/api/reload", json={"pull_remote": True})
            assert resp.status_code == 200
            body = resp.json()
            assert body["reloaded"] is True
            assert body["generation"] == 4
            assert body["model_source"] == "hf:testuser/dino-rl-ppo"
            assert local_npz.is_file()

    # 3. Verify Hugging Face Model Card generation
    card = build_model_card(
        "AyaanSanadi1234/dino-rl-ppo",
        [
            {
                "generation": 1,
                "mean_score": 1250.5,
                "std_score": 140.2,
                "timesteps": 200000,
                "hyperparams": {"lr": 3e-4, "ent_coef": 0.01, "seed": 42},
                "promoted_at": "2026-12-24T00:00:00+00:00",
            }
        ],
    )
    assert "license: mit" in card
    assert "Gen 1" in card
    assert "1250.5" in card


def test_retrain_scheduler_backoff_and_webhook():
    """Verify exponential backoff curve, anti-spam lock, safety valve, and webhook dispatch."""
    from service.scheduler import RetrainScheduler, compute_cooldown_seconds

    # 1. Exact exponential backoff: min(15 * 2^(gen // 2), 360) minutes
    assert compute_cooldown_seconds(0, 15, 360) == 15 * 60
    assert compute_cooldown_seconds(1, 15, 360) == 15 * 60
    assert compute_cooldown_seconds(2, 15, 360) == 30 * 60
    assert compute_cooldown_seconds(3, 15, 360) == 30 * 60
    assert compute_cooldown_seconds(4, 15, 360) == 60 * 60
    assert compute_cooldown_seconds(6, 15, 360) == 120 * 60
    assert compute_cooldown_seconds(8, 15, 360) == 240 * 60
    assert compute_cooldown_seconds(10, 15, 360) == 360 * 60
    assert compute_cooldown_seconds(20, 15, 360) == 360 * 60

    # 2. Fake clock trigger lifecycle
    now = [1000.0]
    dispatches: list[dict] = []

    def fake_dispatch(repo, token, *, event_type, payload, api_base):
        dispatches.append({"repo": repo, "event_type": event_type, "payload": payload})
        return 204

    sched = RetrainScheduler(
        retrain_every=50,
        base_cooldown_min=15.0,
        max_cooldown_min=360.0,
        in_progress_timeout_min=20.0,
        gh_repo="AyaanSanadi123/dino-rl",
        gh_token="ghp_test_token",
        clock=lambda: now[0],
        dispatch_fn=fake_dispatch,
    )

    # Not ready: enough runs, but cooldown hasn't elapsed
    assert sched.maybe_trigger(0, 60, background=False) is False
    assert len(dispatches) == 0

    # Advance 15 min -> triggers!
    now[0] += 15 * 60
    assert sched.maybe_trigger(0, 50, background=False) is True
    assert len(dispatches) == 1
    assert dispatches[0]["event_type"] == "retrain-dino"
    assert dispatches[0]["payload"]["reason"] == "runs_and_cooldown"

    # Anti-spam lock prevents double firing while in progress
    assert sched.maybe_trigger(0, 55, background=False) is False
    assert len(dispatches) == 1

    # Reload to Gen 2 unlocks scheduler and sets next cooldown to 30 min
    sched.on_model_reloaded(2)
    status = sched.get_status(2, 0)
    assert status["retrain_in_progress"] is False
    assert status["cooldown_sec"] == 30 * 60

    # Timer-only safety valve at 2 * cooldown (60 min) even with 0 crashes
    now[0] += 60 * 60
    assert sched.maybe_trigger(2, 0, background=False) is True
    assert len(dispatches) == 2
    assert dispatches[1]["payload"]["reason"] == "max_wait_override"


def test_reload_secret_auth(tmp_path: Path):
    """Verify X-Reload-Secret protects POST /api/reload when configured."""
    from rl.policy_io import NumpyActorCritic
    from service.app import create_app

    gen2_path = tmp_path / "gen2.npz"
    NumpyActorCritic.random_init(seed=11, generation=2).save(gen2_path)

    app = create_app(
        mode="both",
        model_path=tmp_path / "missing.npz",
        reload_secret="super-secret-token",
    )
    with TestClient(app) as client:
        # Missing header -> 401
        r1 = client.post("/api/reload", json={"model_path": str(gen2_path)})
        assert r1.status_code == 401

        # Wrong header -> 401
        r2 = client.post(
            "/api/reload",
            json={"model_path": str(gen2_path)},
            headers={"X-Reload-Secret": "wrong"},
        )
        assert r2.status_code == 401

        # Valid header -> 200
        r3 = client.post(
            "/api/reload",
            json={"model_path": str(gen2_path)},
            headers={"X-Reload-Secret": "super-secret-token"},
        )
        assert r3.status_code == 200
        assert r3.json()["generation"] == 2


def test_grid_search_winner_selector(tmp_path: Path):
    """Verify 2x2 Grid Search ranking, Champion-vs-Challenger gate, and Markdown summary."""
    from rl.select_winner import (
        load_candidates_from_dir,
        render_summary_markdown,
        select_best_candidate,
    )

    specs = [
        ("fast-explore", 0.0003, 0.015, 201, 1450.0),
        ("fast-sharp", 0.0003, 0.005, 202, 1120.0),
        ("steady-explore", 0.0001, 0.015, 203, 1890.0),
        ("steady-polish", 0.0001, 0.005, 204, 1620.0),
    ]
    for name, lr, ent, seed, score in specs:
        cdir = tmp_path / f"candidate-{name}"
        cdir.mkdir()
        (cdir / "best_model.zip").write_bytes(b"zip")
        (cdir / "best_model.npz").write_bytes(b"npz")
        (cdir / "eval.json").write_text(
            json.dumps({"mean_score": score, "std_score": 50.0, "max_score": int(score + 100), "mean_ticks": 1200.0, "mean_return": 25.0}),
            encoding="utf-8",
        )
        (cdir / "candidate.json").write_text(
            json.dumps({"name": name, "lr": lr, "ent_coef": ent, "seed": seed, "timesteps": 300000}),
            encoding="utf-8",
        )

    candidates = load_candidates_from_dir(tmp_path)
    assert len(candidates) == 4

    # Challenger (1890) beats Champion (1500) -> PROMOTED
    win_dec = select_best_candidate(
        candidates, champion_score=1500.0, champion_gen=1, next_gen=2, min_improvement=0.05
    )
    assert win_dec["promoted"] is True
    assert win_dec["winner"]["name"] == "steady-explore"
    md = render_summary_markdown(win_dec)
    assert "PROMOTED" in md and "steady-explore" in md

    # Challenger (1890) fails to beat strong Champion (2500) -> REJECTED
    lose_dec = select_best_candidate(
        candidates, champion_score=2500.0, champion_gen=3, next_gen=4, min_improvement=0.0
    )
    assert lose_dec["promoted"] is False
    assert "REJECTED" in render_summary_markdown(lose_dec)
