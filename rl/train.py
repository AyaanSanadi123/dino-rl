import argparse
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    EvalCallback,
    StopTrainingOnNoModelImprovement,
)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from rl.env import DinoEnv, REPO_ROOT
from rl.policy_io import export_sb3_to_npz


class _MLflowRolloutCallback(BaseCallback):
    """Lightweight SB3 callback that logs rollout episode reward & length to MLflow."""

    def __init__(self, mlflow_mod) -> None:
        super().__init__()
        self._mlflow = mlflow_mod

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        ep_buf = self.model.ep_info_buffer
        if not ep_buf:
            return
        mean_rew = sum(ep["r"] for ep in ep_buf) / len(ep_buf)
        mean_len = sum(ep["l"] for ep in ep_buf) / len(ep_buf)
        self._mlflow.log_metrics(
            {"rollout/ep_rew_mean": float(mean_rew), "rollout/ep_len_mean": float(mean_len)},
            step=int(self.num_timesteps),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Actor-Critic PPO on the C++ Dino engine.")
    parser.add_argument("--timesteps", type=int, default=5_000_000, help="Total training timesteps.")
    parser.add_argument("--n-envs", type=int, default=8, help="Number of parallel vectorized environments.")
    parser.add_argument("--n-steps", type=int, default=1024, help="Rollout steps per environment per update.")
    parser.add_argument("--batch-size", type=int, default=256, help="Minibatch size for PPO updates.")
    parser.add_argument("--n-epochs", type=int, default=10, help="Optimization epochs per rollout.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Adam learning rate.")
    parser.add_argument("--ent-coef", type=float, default=0.01, help="PPO entropy bonus coefficient.")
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
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Optional path to an existing SB3 PPO .zip checkpoint to resume training from.",
    )
    parser.add_argument(
        "--generation",
        type=int,
        default=1,
        help="Generation number stored in exported .npz policy metadata.",
    )
    parser.add_argument(
        "--no-early-stop",
        action="store_true",
        help="Disable StopTrainingOnNoModelImprovement callback.",
    )
    parser.add_argument(
        "--mlflow",
        action="store_true",
        help="Log hyperparameters, rollout metrics, and artifacts to MLflow.",
    )
    parser.add_argument(
        "--mlflow-experiment",
        type=str,
        default="dino-rl",
        help="MLflow experiment name (used with --mlflow).",
    )
    parser.add_argument(
        "--mlflow-run-name",
        type=str,
        default=None,
        help="Optional MLflow run name (defaults to gen-<N>-seed-<S>).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.logs_dir.mkdir(parents=True, exist_ok=True)

    # Vectorized C++ training environments + isolated deterministic eval environment
    vec_env = make_vec_env(DinoEnv, n_envs=args.n_envs, seed=args.seed)
    eval_env = Monitor(DinoEnv())

    stop_callback = (
        None
        if args.no_early_stop
        else StopTrainingOnNoModelImprovement(
            max_no_improvement_evals=40,
            min_evals=20,
            verbose=1,
        )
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

    callbacks: list[BaseCallback] = [eval_callback]
    mlflow_mod = None
    mlflow_run = None
    if args.mlflow:
        import os
        import mlflow as mlflow_mod  # Lazy import so training works without mlflow

        if not os.environ.get("MLFLOW_TRACKING_URI"):
            mlflow_mod.set_tracking_uri(f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}")
        mlflow_mod.set_experiment(args.mlflow_experiment)
        run_name = args.mlflow_run_name or f"gen-{args.generation}-lr-{args.lr}-seed-{args.seed}"
        mlflow_run = mlflow_mod.start_run(run_name=run_name)
        mlflow_mod.log_params(
            {
                "generation": args.generation,
                "timesteps": args.timesteps,
                "n_envs": args.n_envs,
                "n_steps": args.n_steps,
                "batch_size": args.batch_size,
                "n_epochs": args.n_epochs,
                "lr": args.lr,
                "ent_coef": args.ent_coef,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "seed": args.seed,
                "resumed_from": str(args.resume_from) if args.resume_from else "scratch",
            }
        )
        callbacks.append(_MLflowRolloutCallback(mlflow_mod))

    callback_list = CallbackList(callbacks)

    try:
        if args.resume_from is not None:
            if not args.resume_from.exists():
                raise FileNotFoundError(f"Resume checkpoint not found at {args.resume_from}")
            model = PPO.load(str(args.resume_from), env=vec_env, device=args.device)
            model.learning_rate = args.lr
            model.ent_coef = args.ent_coef
            model._setup_lr_schedule()
            print(
                f"Resuming Actor-Critic PPO (Gen {args.generation}) from {args.resume_from}: "
                f"+{args.timesteps:,} timesteps (starting at {model.num_timesteps:,}) | "
                f"{args.n_envs} parallel C++ envs | lr={args.lr} | ent_coef={args.ent_coef} | device={args.device}"
            )
            model.learn(
                total_timesteps=args.timesteps,
                callback=callback_list,
                reset_num_timesteps=False,
            )
        else:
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
                ent_coef=args.ent_coef,
                seed=args.seed,
                verbose=1,
            )

            print(
                f"Starting Actor-Critic PPO training (Gen {args.generation}): "
                f"{args.timesteps:,} timesteps | {args.n_envs} parallel C++ envs | "
                f"lr={args.lr} | ent_coef={args.ent_coef} | device={args.device}"
            )
            model.learn(total_timesteps=args.timesteps, callback=callback_list)

        final_zip_path = args.models_dir / "final_model.zip"
        model.save(str(final_zip_path))

        final_npz_path = args.models_dir / "final_model.npz"
        export_sb3_to_npz(
            model,
            final_npz_path,
            generation=args.generation,
            timesteps=int(model.num_timesteps),
        )

        best_zip_path = args.models_dir / "best_model.zip"
        best_npz_path: Path | None = None
        if best_zip_path.exists():
            best_npz_path = args.models_dir / "best_model.npz"
            export_sb3_to_npz(
                best_zip_path,
                best_npz_path,
                generation=args.generation,
                timesteps=int(model.num_timesteps),
            )

        if mlflow_mod is not None:
            mlflow_mod.log_metric("final/total_timesteps", int(model.num_timesteps))
            if eval_callback.best_mean_reward != float("-inf"):
                mlflow_mod.log_metric("eval/best_mean_reward", float(eval_callback.best_mean_reward))
            mlflow_mod.log_artifact(str(final_npz_path))
            if best_npz_path is not None:
                mlflow_mod.log_artifact(str(best_npz_path))
    finally:
        if mlflow_run is not None and mlflow_mod is not None:
            mlflow_mod.end_run()

    print("\nTraining complete.")
    print(f"  Best model (.zip) : {best_zip_path}")
    if best_npz_path is not None:
        print(f"  Best model (.npz) : {best_npz_path}")
    print(f"  Final model (.zip): {final_zip_path}")
    print(f"  Final model (.npz): {final_npz_path}")


if __name__ == "__main__":
    main()
