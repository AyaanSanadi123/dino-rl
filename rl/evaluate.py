import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rl.env import DinoEnv, DEFAULT_MODEL_PATH
from rl.policy_io import NumpyActorCritic


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained Actor-Critic Dino policy (.zip SB3 or .npz NumPy)."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to saved PPO .zip checkpoint or NumPy .npz policy archive.",
    )
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation episodes.")
    parser.add_argument(
        "--max-ticks",
        type=int,
        default=18_000,
        help="Max ticks per episode (0 = unlimited).",
    )
    parser.add_argument("--seed", type=int, default=100, help="Base evaluation seed.")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write evaluation summary JSON.",
    )
    parser.add_argument(
        "--compare-against",
        type=Path,
        default=None,
        help="Optional champion model (.zip or .npz) to evaluate on identical seeds for promotion gating.",
    )
    parser.add_argument(
        "--min-improvement",
        type=float,
        default=0.0,
        help="Minimum relative mean_score margin required over champion (e.g. 0.05 for +5%%).",
    )
    return parser.parse_args()


def load_policy_predictor(model_path: Path) -> Callable[[np.ndarray], int]:
    """Load either a pure-NumPy ``.npz`` policy (without torch) or an SB3 ``.zip`` checkpoint."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {model_path}. Run rl/train.py first."
        )

    suffix = model_path.suffix.lower()
    if suffix == ".npz":
        policy = NumpyActorCritic.load(model_path)

        def _predict_npz(obs: np.ndarray) -> int:
            action, _, _ = policy.predict(obs, deterministic=True)
            return int(action)

        return _predict_npz

    if suffix == ".zip":
        from stable_baselines3 import PPO

        model = PPO.load(str(model_path), device="cpu")

        def _predict_zip(obs: np.ndarray) -> int:
            action, _ = model.predict(obs, deterministic=True)
            return int(action)

        return _predict_zip

    raise ValueError(
        f"Unsupported model extension '{model_path.suffix}' for {model_path}; expected '.npz' or '.zip'."
    )


def evaluate_model(
    model_path: Path,
    *,
    episodes: int,
    max_ticks: int,
    seed: int,
    header_prefix: str = "",
) -> dict[str, Any]:
    if episodes <= 0:
        raise ValueError(f"episodes must be >= 1, got {episodes}")

    predict_fn = load_policy_predictor(model_path)
    env = DinoEnv(max_ticks=max_ticks)

    scores: list[int] = []
    lengths: list[int] = []
    returns: list[float] = []

    prefix = f"[{header_prefix}] " if header_prefix else ""
    print(f"{prefix}Evaluating {model_path} across {episodes} episodes...\n")
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        truncated = False
        ep_return = 0.0
        info: dict[str, Any] = {"score": 0, "ticks_alive": 0}

        while not done:
            action = predict_fn(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            done = terminated or truncated

        scores.append(int(info["score"]))
        lengths.append(int(info["ticks_alive"]))
        returns.append(float(ep_return))
        status = "TRUNCATED" if truncated else "CRASHED"
        print(
            f"Episode {ep + 1:2d} [{status:9s}] | "
            f"Score: {info['score']:6d} | Ticks: {info['ticks_alive']:6d} | Return: {ep_return:8.2f}"
        )

    summary: dict[str, Any] = {
        "model": str(model_path),
        "episodes": int(episodes),
        "mean_score": float(np.mean(scores)),
        "std_score": float(np.std(scores)),
        "max_score": int(np.max(scores)),
        "min_score": int(np.min(scores)),
        "mean_ticks": float(np.mean(lengths)),
        "mean_return": float(np.mean(returns)),
        "scores": scores,
    }

    print(f"\n=== {prefix}Summary ===")
    print(
        f"Mean Score : {summary['mean_score']:.1f} +/- {summary['std_score']:.1f} "
        f"(Min: {summary['min_score']}, Max: {summary['max_score']})"
    )
    print(f"Mean Ticks : {summary['mean_ticks']:.1f}")
    print(f"Mean Return: {summary['mean_return']:.2f}")
    return summary


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()

    if args.compare_against is not None:
        challenger = evaluate_model(
            args.model,
            episodes=args.episodes,
            max_ticks=args.max_ticks,
            seed=args.seed,
            header_prefix="Challenger",
        )
        print()
        champion = evaluate_model(
            args.compare_against,
            episodes=args.episodes,
            max_ticks=args.max_ticks,
            seed=args.seed,
            header_prefix="Champion",
        )

        threshold = champion["mean_score"] * (1.0 + args.min_improvement)
        promoted = challenger["mean_score"] >= threshold
        delta = challenger["mean_score"] - champion["mean_score"]
        verdict = "PROMOTED" if promoted else "REJECTED"

        print("\n=== Champion vs Challenger ===")
        print(
            f"Champion   ({champion['model']}): "
            f"mean={champion['mean_score']:.1f} +/- {champion['std_score']:.1f} "
            f"(max={champion['max_score']})"
        )
        print(
            f"Challenger ({challenger['model']}): "
            f"mean={challenger['mean_score']:.1f} +/- {challenger['std_score']:.1f} "
            f"(max={challenger['max_score']})"
        )
        print(
            f"Delta: {delta:+.1f} | Required >= {threshold:.1f} "
            f"(min_improvement={args.min_improvement:.2%}) -> {verdict}"
        )

        result = dict(challenger)
        result["champion"] = champion
        result["min_improvement"] = float(args.min_improvement)
        result["promoted"] = bool(promoted)

        if args.json_out is not None:
            _write_json(args.json_out, result)

        sys.exit(0 if promoted else 1)

    summary = evaluate_model(
        args.model,
        episodes=args.episodes,
        max_ticks=args.max_ticks,
        seed=args.seed,
    )
    if args.json_out is not None:
        _write_json(args.json_out, summary)


if __name__ == "__main__":
    main()
