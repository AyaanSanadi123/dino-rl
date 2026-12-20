import argparse
from pathlib import Path
import sys
import torch
from stable_baselines3 import PPO

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rl.env import DinoEnv, DEFAULT_MODEL_PATH

ACTION_NAMES = {0: "RUN", 1: "JUMP", 2: "DUCK"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect the Actor-Critic PPO policy architecture and forward pass.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to saved PPO .zip model.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = DinoEnv()

    if args.model.exists():
        print(f"Loading trained checkpoint: {args.model}")
        model = PPO.load(str(args.model), device="cpu")
    else:
        print(f"No checkpoint at {args.model}; inspecting freshly initialized Actor-Critic policy.")
        model = PPO(
            "MlpPolicy",
            env,
            policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])),
            device="cpu",
        )

    print("\n=== ACTOR-CRITIC POLICY ARCHITECTURE ===")
    print(model.policy)

    print("\n=== PARAMETER TENSORS ===")
    total_params = 0
    for name, param in model.policy.state_dict().items():
        total_params += param.numel()
        print(f"  {name:38s} | shape={str(tuple(param.shape)):12s} | params={param.numel()}")
    print(f"  Total learnable parameters: {total_params:,}")

    obs, _ = env.reset(seed=42)
    obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        dist = model.policy.get_distribution(obs_tensor)
        probs = dist.distribution.probs.squeeze(0).cpu().numpy()
        value = model.policy.predict_values(obs_tensor).item()

    chosen_action = int(probs.argmax())
    print("\n=== LIVE STATE -> ACTOR-CRITIC FORWARD PASS ===")
    print(f"  State observation (24 floats): {obs.round(3)}")
    print(
        f"  Actor action probabilities   : "
        f"RUN={probs[0]:.3f}, JUMP={probs[1]:.3f}, DUCK={probs[2]:.3f} -> {ACTION_NAMES[chosen_action]}"
    )
    print(f"  Critic state value V(s)      : {value:.4f}")


if __name__ == "__main__":
    main()
