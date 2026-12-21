"""Pure-NumPy Actor-Critic policy I/O and inference (zero PyTorch/SB3 top-level imports).

Mirrors Stable-Baselines3 ``ActorCriticPolicy`` with ``net_arch=dict(pi=[64, 64], vf=[64, 64])``
and ``Tanh`` activations so the cloud serving container can run exact policy inference using
only NumPy.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

OBS_DIM = 24
HIDDEN_DIM = 64
NUM_ACTIONS = 3

WEIGHT_SHAPES: dict[str, tuple[int, ...]] = {
    "pi_w0": (HIDDEN_DIM, OBS_DIM),
    "pi_b0": (HIDDEN_DIM,),
    "pi_w2": (HIDDEN_DIM, HIDDEN_DIM),
    "pi_b2": (HIDDEN_DIM,),
    "act_w": (NUM_ACTIONS, HIDDEN_DIM),
    "act_b": (NUM_ACTIONS,),
    "vf_w0": (HIDDEN_DIM, OBS_DIM),
    "vf_b0": (HIDDEN_DIM,),
    "vf_w2": (HIDDEN_DIM, HIDDEN_DIM),
    "vf_b2": (HIDDEN_DIM,),
    "val_w": (1, HIDDEN_DIM),
    "val_b": (1,),
}

SB3_STATE_DICT_MAP: dict[str, str] = {
    "pi_w0": "mlp_extractor.policy_net.0.weight",
    "pi_b0": "mlp_extractor.policy_net.0.bias",
    "pi_w2": "mlp_extractor.policy_net.2.weight",
    "pi_b2": "mlp_extractor.policy_net.2.bias",
    "act_w": "action_net.weight",
    "act_b": "action_net.bias",
    "vf_w0": "mlp_extractor.value_net.0.weight",
    "vf_b0": "mlp_extractor.value_net.0.bias",
    "vf_w2": "mlp_extractor.value_net.2.weight",
    "vf_b2": "mlp_extractor.value_net.2.bias",
    "val_w": "value_net.weight",
    "val_b": "value_net.bias",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _orthogonal_matrix(
    rng: np.random.Generator, shape: tuple[int, int], gain: float = 1.0
) -> np.ndarray:
    rows, cols = shape
    flat = rng.standard_normal((rows, cols))
    if rows < cols:
        flat = flat.T
    q, r = np.linalg.qr(flat)
    diag = np.diag(r)
    q *= np.where(diag >= 0.0, 1.0, -1.0)
    if rows < cols:
        q = q.T
    return (gain * q).astype(np.float32)


def _normalize_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    raw = dict(metadata) if metadata else {}
    raw["generation"] = int(raw.get("generation", 0))
    raw["timesteps"] = int(raw.get("timesteps", 0))
    raw["mean_score"] = float(raw.get("mean_score", 0.0))
    raw["created_at"] = str(raw.get("created_at") or _utc_now_iso())
    raw["source"] = str(raw.get("source", ""))
    return raw


class NumpyActorCritic:
    """Exact NumPy forward-pass replica of SB3's 2x64 Tanh Actor-Critic MLP."""

    def __init__(
        self,
        *,
        pi_w0: np.ndarray,
        pi_b0: np.ndarray,
        pi_w2: np.ndarray,
        pi_b2: np.ndarray,
        act_w: np.ndarray,
        act_b: np.ndarray,
        vf_w0: np.ndarray,
        vf_b0: np.ndarray,
        vf_w2: np.ndarray,
        vf_b2: np.ndarray,
        val_w: np.ndarray,
        val_b: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        arrays = {
            "pi_w0": pi_w0,
            "pi_b0": pi_b0,
            "pi_w2": pi_w2,
            "pi_b2": pi_b2,
            "act_w": act_w,
            "act_b": act_b,
            "vf_w0": vf_w0,
            "vf_b0": vf_b0,
            "vf_w2": vf_w2,
            "vf_b2": vf_b2,
            "val_w": val_w,
            "val_b": val_b,
        }
        for name, expected_shape in WEIGHT_SHAPES.items():
            arr = np.asarray(arrays[name], dtype=np.float32)
            if arr.shape != expected_shape:
                raise ValueError(
                    f"Weight '{name}' has shape {arr.shape}, expected {expected_shape}."
                )
            setattr(self, name, arr)

        self.metadata: dict[str, Any] = _normalize_metadata(metadata)

    def predict(
        self, obs: np.ndarray, deterministic: bool = True
    ) -> tuple[int, np.ndarray, float]:
        """Run Actor & Critic forward pass and return ``(action, probs, value)``."""
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        if x.shape[0] != OBS_DIM:
            raise ValueError(f"Expected observation of length {OBS_DIM}, got {x.shape[0]}.")

        # Actor trunk: 24 -> 64 (tanh) -> 64 (tanh) -> 3 (logits)
        h = np.tanh(x @ self.pi_w0.T + self.pi_b0)
        h = np.tanh(h @ self.pi_w2.T + self.pi_b2)
        logits = h @ self.act_w.T + self.act_b

        # Numerically stable softmax
        shifted = logits - np.max(logits)
        exp_l = np.exp(shifted)
        probs = exp_l / np.sum(exp_l)

        if deterministic:
            action = int(np.argmax(probs))
        else:
            probs_f64 = probs.astype(np.float64)
            probs_f64 /= np.sum(probs_f64)
            action = int(np.random.default_rng().choice(len(probs), p=probs_f64))

        # Critic trunk: 24 -> 64 (tanh) -> 64 (tanh) -> 1 (V(s))
        vh = np.tanh(x @ self.vf_w0.T + self.vf_b0)
        vh = np.tanh(vh @ self.vf_w2.T + self.vf_b2)
        value = float((vh @ self.val_w.T + self.val_b).item())

        return action, probs.astype(np.float32), value

    @classmethod
    def random_init(cls, seed: int = 0, generation: int = 0) -> "NumpyActorCritic":
        """Create an orthogonal-initialized Generation-0 policy with near-uniform probs."""
        rng = np.random.default_rng(seed)
        hidden_gain = float(np.sqrt(2.0))
        return cls(
            pi_w0=_orthogonal_matrix(rng, WEIGHT_SHAPES["pi_w0"], gain=hidden_gain),
            pi_b0=np.zeros(WEIGHT_SHAPES["pi_b0"], dtype=np.float32),
            pi_w2=_orthogonal_matrix(rng, WEIGHT_SHAPES["pi_w2"], gain=hidden_gain),
            pi_b2=np.zeros(WEIGHT_SHAPES["pi_b2"], dtype=np.float32),
            act_w=_orthogonal_matrix(rng, WEIGHT_SHAPES["act_w"], gain=0.01),
            act_b=np.zeros(WEIGHT_SHAPES["act_b"], dtype=np.float32),
            vf_w0=_orthogonal_matrix(rng, WEIGHT_SHAPES["vf_w0"], gain=hidden_gain),
            vf_b0=np.zeros(WEIGHT_SHAPES["vf_b0"], dtype=np.float32),
            vf_w2=_orthogonal_matrix(rng, WEIGHT_SHAPES["vf_w2"], gain=hidden_gain),
            vf_b2=np.zeros(WEIGHT_SHAPES["vf_b2"], dtype=np.float32),
            val_w=_orthogonal_matrix(rng, WEIGHT_SHAPES["val_w"], gain=0.1),
            val_b=np.zeros(WEIGHT_SHAPES["val_b"], dtype=np.float32),
            metadata={
                "generation": int(generation),
                "timesteps": 0,
                "mean_score": 0.0,
                "created_at": _utc_now_iso(),
                "source": "random_init",
            },
        )

    def save(self, path: str | Path) -> None:
        """Atomically save weights and JSON metadata to a compressed ``.npz`` archive."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        payload: dict[str, Any] = {name: getattr(self, name) for name in WEIGHT_SHAPES}
        payload["meta_json"] = np.array(json.dumps(self.metadata), dtype=np.str_)

        tmp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=out_path.parent,
                prefix=f".{out_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_name = tmp_file.name
                np.savez_compressed(tmp_file, **payload)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_name, out_path)
            tmp_name = None
        finally:
            if tmp_name is not None and os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    @classmethod
    def load(cls, path: str | Path) -> "NumpyActorCritic":
        """Load weights and metadata from a ``.npz`` policy archive."""
        src_path = Path(path)
        if not src_path.exists():
            raise FileNotFoundError(f"Policy archive not found at {src_path}")

        with np.load(src_path, allow_pickle=False) as data:
            weights = {}
            for name in WEIGHT_SHAPES:
                if name not in data.files:
                    raise KeyError(f"Missing weight '{name}' in policy archive {src_path}")
                weights[name] = data[name]

            metadata: dict[str, Any] = {}
            if "meta_json" in data.files:
                raw_meta = data["meta_json"]
                meta_str = raw_meta.item() if isinstance(raw_meta, np.ndarray) else str(raw_meta)
                parsed = json.loads(meta_str)
                if isinstance(parsed, dict):
                    metadata = parsed

        metadata["source"] = str(src_path)
        return cls(**weights, metadata=metadata)


def export_sb3_to_npz(
    model_or_path: Any,
    out_path: str | Path,
    *,
    generation: int = 1,
    timesteps: int = 0,
    mean_score: float = 0.0,
) -> Path:
    """Export an SB3 PPO model (instance or ``.zip`` path) to a NumPy ``.npz`` policy file."""
    if isinstance(model_or_path, (str, Path)):
        from stable_baselines3 import PPO

        src_path = Path(model_or_path)
        if not src_path.exists():
            raise FileNotFoundError(f"SB3 checkpoint not found at {src_path}")
        model = PPO.load(str(src_path), device="cpu")
        source_str = str(src_path)
    else:
        model = model_or_path
        source_str = "sb3_model"

    resolved_timesteps = int(timesteps)
    if resolved_timesteps == 0:
        resolved_timesteps = int(getattr(model, "num_timesteps", 0) or 0)

    state_dict = model.policy.state_dict()
    weights: dict[str, np.ndarray] = {}
    for target_key, sb3_key in SB3_STATE_DICT_MAP.items():
        if sb3_key not in state_dict:
            raise KeyError(
                f"Expected tensor '{sb3_key}' not found in SB3 policy state_dict. "
                f"Available keys: {sorted(state_dict.keys())}"
            )
        weights[target_key] = state_dict[sb3_key].detach().cpu().numpy().astype(np.float32)

    policy = NumpyActorCritic(
        **weights,
        metadata={
            "generation": int(generation),
            "timesteps": resolved_timesteps,
            "mean_score": float(mean_score),
            "created_at": _utc_now_iso(),
            "source": source_str,
        },
    )
    target = Path(out_path)
    policy.save(target)
    return target


def _parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Initialize a Generation-0 NumPy policy or export an SB3 PPO .zip to .npz."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--init-gen0",
        type=Path,
        metavar="OUT_NPZ",
        help="Write a randomly initialized Generation-0 policy to OUT_NPZ.",
    )
    mode.add_argument(
        "--export",
        type=Path,
        metavar="SB3_ZIP",
        help="Export an SB3 PPO .zip checkpoint to a NumPy .npz archive (requires --out).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output .npz path when using --export.",
    )
    parser.add_argument(
        "--generation",
        type=int,
        default=None,
        help="Generation number to store in metadata (defaults to 0 for --init-gen0, 1 for --export).",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=0,
        help="Timesteps metadata override for --export (0 = read from SB3 checkpoint).",
    )
    parser.add_argument(
        "--mean-score",
        type=float,
        default=0.0,
        help="Mean evaluation score metadata for --export.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for --init-gen0.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_cli_args()
    if args.init_gen0 is not None:
        generation = 0 if args.generation is None else args.generation
        policy = NumpyActorCritic.random_init(seed=args.seed, generation=generation)
        policy.save(args.init_gen0)
        print(
            f"Initialized Generation-{generation} NumPy policy at {args.init_gen0} "
            f"(seed={args.seed})"
        )
        return

    if args.out is None:
        raise SystemExit("--export requires --out OUT_NPZ")
    generation = 1 if args.generation is None else args.generation
    out = export_sb3_to_npz(
        args.export,
        args.out,
        generation=generation,
        timesteps=args.timesteps,
        mean_score=args.mean_score,
    )
    loaded = NumpyActorCritic.load(out)
    print(
        f"Exported {args.export} -> {out} "
        f"(generation={loaded.metadata['generation']}, "
        f"timesteps={loaded.metadata['timesteps']:,})"
    )


if __name__ == "__main__":
    main()
