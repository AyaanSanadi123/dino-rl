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
    """Ensure serving layer stays lightweight with zero torch or gymnasium imports."""
    code = (
        "import sys; "
        "import rl.policy_io; "
        "import service.app; "
        "assert 'torch' not in sys.modules, 'torch was unexpectedly imported'; "
        "assert 'gymnasium' not in sys.modules, 'gymnasium was unexpectedly imported'; "
        "print('LIGHTWEIGHT_OK')"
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
