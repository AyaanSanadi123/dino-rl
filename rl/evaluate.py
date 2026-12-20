import argparse
from pathlib import Path
import sys
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stable_baselines3 import PPO
from rl.env import DinoEnv, DEFAULT_MODEL_PATH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained Actor-Critic PPO Dino agent.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to saved PPO .zip model.")
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation episodes.")
    parser.add_argument("--max-ticks", type=int, default=18_000, help="Max ticks per episode (0 = unlimited).")
    parser.add_argument("--seed", type=int, default=100, help="Base evaluation seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {args.model}. Run rl/train.py first.")

    env = DinoEnv(max_ticks=args.max_ticks)
    model = PPO.load(str(args.model), device="cpu")

    scores: list[int] = []
    lengths: list[int] = []
    returns: list[float] = []

    print(f"Evaluating {args.model} across {args.episodes} episodes...\n")
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done = False
        ep_return = 0.0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            ep_return += reward
            done = terminated or truncated

        scores.append(int(info["score"]))
        lengths.append(int(info["ticks_alive"]))
        returns.append(ep_return)
        status = "TRUNCATED" if truncated else "CRASHED"
        print(
            f"Episode {ep + 1:2d} [{status:9s}] | "
            f"Score: {info['score']:6d} | Ticks: {info['ticks_alive']:6d} | Return: {ep_return:8.2f}"
        )

    print("\n=== Summary ===")
    print(f"Mean Score : {np.mean(scores):.1f} +/- {np.std(scores):.1f} (Max: {np.max(scores)})")
    print(f"Mean Ticks : {np.mean(lengths):.1f}")
    print(f"Mean Return: {np.mean(returns):.2f}")


if __name__ == "__main__":
    main()
