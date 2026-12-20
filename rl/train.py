import argparse
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from rl.env import DinoEnv, REPO_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Actor-Critic PPO on the C++ Dino engine.")
    parser.add_argument("--timesteps", type=int, default=5_000_000, help="Total training timesteps.")
    parser.add_argument("--n-envs", type=int, default=8, help="Number of parallel vectorized environments.")
    parser.add_argument("--n-steps", type=int, default=1024, help="Rollout steps per environment per update.")
    parser.add_argument("--batch-size", type=int, default=256, help="Minibatch size for PPO updates.")
    parser.add_argument("--n-epochs", type=int, default=10, help="Optimization epochs per rollout.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Adam learning rate.")
    parser.add_argument("--device", type=str, default="cpu", help="PyTorch device ('cpu', 'cuda', or 'auto').")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=REPO_ROOT / "models",
        help="Directory to save best and final model checkpoints.",
    )
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=REPO_ROOT / "logs",
        help="Directory to save evaluation logs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.logs_dir.mkdir(parents=True, exist_ok=True)

    # Vectorized C++ training environments + isolated deterministic eval environment
    vec_env = make_vec_env(DinoEnv, n_envs=args.n_envs, seed=args.seed)
    eval_env = Monitor(DinoEnv())

    stop_callback = StopTrainingOnNoModelImprovement(
        max_no_improvement_evals=40,
        min_evals=20,
        verbose=1,
    )

    # Evaluate every ~5 rollouts across all workers
    eval_freq = max((args.n_steps * 5), 4096)
    eval_callback = EvalCallback(
        eval_env=eval_env,
        best_model_save_path=str(args.models_dir),
        log_path=str(args.logs_dir),
        eval_freq=eval_freq,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
        callback_after_eval=stop_callback,
    )

    # Separate 2x64 Tanh MLP trunks for Actor (pi) and Critic (vf)
    policy_kwargs = dict(
        net_arch=dict(pi=[64, 64], vf=[64, 64]),
    )

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        policy_kwargs=policy_kwargs,
        device=args.device,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        seed=args.seed,
        verbose=1,
    )

    print(
        f"Starting Actor-Critic PPO training: {args.timesteps:,} timesteps | "
        f"{args.n_envs} parallel C++ envs | device={args.device}"
    )
    model.learn(total_timesteps=args.timesteps, callback=eval_callback)

    final_path = args.models_dir / "final_model.zip"
    model.save(str(final_path))
    print(f"\nTraining complete.")
    print(f"  Best model : {args.models_dir / 'best_model.zip'}")
    print(f"  Final model: {final_path}")


if __name__ == "__main__":
    main()
