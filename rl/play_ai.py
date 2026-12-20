import argparse
from pathlib import Path
import sys
import time
import torch
from stable_baselines3 import PPO

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import raylib
except ImportError:
    print("Python 'raylib' package not found. Install it with: pip install raylib")
    sys.exit(1)

from rl.env import DinoEnv, REPO_ROOT, DEFAULT_MODEL_PATH, dino_cpp

ACTION_NAMES = {0: "RUN", 1: "JUMP", 2: "DUCK"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch the trained Actor-Critic PPO agent play Dino live.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to saved PPO .zip model.")
    parser.add_argument("--fps", type=int, default=60, help="Target rendering FPS.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {args.model}. Run rl/train.py first.")

    model = PPO.load(str(args.model), device="cpu")

    # Endless episode mode (max_ticks=0) driven by the single C++ DinoState
    env = DinoEnv(max_ticks=0)
    obs, _ = env.reset(seed=int(time.time()) & 0x7FFFFFFF)

    width = int(dino_cpp.SCREEN_WIDTH)
    height = int(dino_cpp.SCREEN_HEIGHT)
    ground_y = float(dino_cpp.GROUND_Y)
    player_x = float(dino_cpp.PLAYER_X)
    player_w = float(dino_cpp.PLAYER_W)

    raylib.InitWindow(width, height, b"Dino RL - Actor-Critic PPO Agent")
    raylib.SetTargetFPS(args.fps)

    assets_dir = REPO_ROOT / "assets"

    def load_tex(name: str):
        return raylib.LoadTexture(str(assets_dir / name).encode("utf-8"))

    dino_run1 = load_tex("dino_run1.png")
    dino_run2 = load_tex("dino_run2.png")
    dino_duck1 = load_tex("dino_duck1.png")
    dino_duck2 = load_tex("dino_duck2.png")
    cactus_small = load_tex("cactus_small.png")
    cactus_large = load_tex("cactus_large.png")
    bird1 = load_tex("bird1.png")
    bird2 = load_tex("bird2.png")

    all_textures = [
        dino_run1, dino_run2, dino_duck1, dino_duck2,
        cactus_small, cactus_large, bird1, bird2,
    ]

    is_game_over = False
    game_over_timer = 0
    action_int = 0
    value_est = 0.0

    while not raylib.WindowShouldClose():
        if is_game_over:
            game_over_timer -= 1
            if game_over_timer <= 0 or raylib.IsKeyPressed(raylib.KEY_SPACE):
                obs, _ = env.reset()
                is_game_over = False
        else:
            # Query both Actor (deterministic action) and Critic V(s) from the same state observation
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                value_est = model.policy.predict_values(obs_tensor).item()
            action, _ = model.predict(obs, deterministic=True)
            action_int = int(action)

            obs, _reward, terminated, _truncated, _info = env.step(action_int)
            if terminated:
                is_game_over = True
                game_over_timer = int(args.fps * 0.75)  # Show crash frame for 0.75s before auto-reset

        state = env.state
        anim_frame = (state.ticks_alive // 5) % 2

        raylib.BeginDrawing()
        raylib.ClearBackground(raylib.RAYWHITE)
        raylib.DrawLine(0, int(ground_y), width, int(ground_y), raylib.BLACK)

        # 1. Draw Dino using exact C++ engine dimensions
        player_h = float(dino_cpp.PLAYER_H_DUCK if state.is_ducking else dino_cpp.PLAYER_H_STAND)
        screen_player_y = ground_y - state.player_y - player_h

        if state.player_y > 0.0:
            dino_tex = dino_run1
        elif state.is_ducking:
            dino_tex = dino_duck1 if anim_frame == 0 else dino_duck2
        else:
            dino_tex = dino_run1 if anim_frame == 0 else dino_run2

        if dino_tex.id > 0:
            src = (0.0, 0.0, float(dino_tex.width), float(dino_tex.height))
            dst = (player_x, screen_player_y, player_w, player_h)
            raylib.DrawTexturePro(dino_tex, src, dst, (0.0, 0.0), 0.0, raylib.WHITE)
        else:
            raylib.DrawRectangle(int(player_x), int(screen_player_y), int(player_w), int(player_h), raylib.DARKBLUE)

        # 2. Draw active obstacles from C++ DinoState
        for obs_item in state.obstacles:
            screen_obs_y = ground_y - obs_item.y - obs_item.height
            if obs_item.y > 0.0:
                obs_tex = bird1 if anim_frame == 0 else bird2
            elif obs_item.width > 30.0:
                obs_tex = cactus_large
            else:
                obs_tex = cactus_small

            if obs_tex.id > 0:
                src = (0.0, 0.0, float(obs_tex.width), float(obs_tex.height))
                dst = (obs_item.x, screen_obs_y, obs_item.width, obs_item.height)
                raylib.DrawTexturePro(obs_tex, src, dst, (0.0, 0.0), 0.0, raylib.WHITE)
            else:
                raylib.DrawRectangle(
                    int(obs_item.x), int(screen_obs_y), int(obs_item.width), int(obs_item.height), raylib.MAROON
                )

        # 3. HUD & Actor-Critic telemetry
        hud_main = f"SCORE: {state.score}  |  SPEED: {state.game_speed:.2f}"
        hud_ac = f"ACTOR: {ACTION_NAMES[action_int]}  |  CRITIC V(s): {value_est:+.2f}"
        raylib.DrawText(hud_main.encode("utf-8"), 20, 20, 20, raylib.DARKGRAY)
        raylib.DrawText(hud_ac.encode("utf-8"), 20, 48, 16, raylib.DARKGREEN)

        if is_game_over:
            msg = b"GAME OVER"
            over_w = raylib.MeasureText(msg, 36)
            raylib.DrawText(msg, (width - over_w) // 2, height // 2 - 30, 36, raylib.MAROON)

        raylib.EndDrawing()

    for tex in all_textures:
        if tex.id > 0:
            raylib.UnloadTexture(tex)
    raylib.CloseWindow()


if __name__ == "__main__":
    main()
