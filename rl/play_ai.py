import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import random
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


@dataclass(frozen=True)
class BiomePalette:
    sky_top: tuple[int, int, int, int]
    sky_bottom: tuple[int, int, int, int]
    celestial_core: tuple[int, int, int, int]
    celestial_glow: tuple[int, int, int, int]
    cloud: tuple[int, int, int, int]
    mesa: tuple[int, int, int, int]
    dune_far: tuple[int, int, int, int]
    dune_near: tuple[int, int, int, int]
    ground_rim: tuple[int, int, int, int]
    ground_top: tuple[int, int, int, int]
    ground_deep: tuple[int, int, int, int]
    pebble: tuple[int, int, int, int]
    dust: tuple[int, int, int, int]


PALETTE_DAY = BiomePalette(
    sky_top=(74, 182, 232, 255),
    sky_bottom=(252, 234, 182, 255),
    celestial_core=(255, 242, 148, 255),
    celestial_glow=(255, 220, 120, 75),
    cloud=(255, 252, 242, 210),
    mesa=(210, 142, 110, 255),
    dune_far=(230, 172, 108, 255),
    dune_near=(214, 148, 84, 255),
    ground_rim=(92, 58, 36, 255),
    ground_top=(234, 188, 120, 255),
    ground_deep=(192, 136, 78, 255),
    pebble=(148, 98, 54, 255),
    dust=(242, 212, 158, 210),
)

PALETTE_DUSK = BiomePalette(
    sky_top=(56, 30, 94, 255),
    sky_bottom=(255, 118, 72, 255),
    celestial_core=(255, 196, 92, 255),
    celestial_glow=(255, 110, 68, 95),
    cloud=(255, 174, 148, 185),
    mesa=(118, 54, 92, 255),
    dune_far=(164, 78, 96, 255),
    dune_near=(132, 58, 78, 255),
    ground_rim=(58, 24, 44, 255),
    ground_top=(178, 98, 88, 255),
    ground_deep=(124, 58, 64, 255),
    pebble=(88, 38, 48, 255),
    dust=(238, 156, 132, 205),
)

PALETTE_NIGHT = BiomePalette(
    sky_top=(10, 14, 34, 255),
    sky_bottom=(40, 62, 114, 255),
    celestial_core=(232, 244, 255, 255),
    celestial_glow=(130, 195, 255, 65),
    cloud=(84, 110, 164, 135),
    mesa=(20, 30, 58, 255),
    dune_far=(32, 48, 84, 255),
    dune_near=(25, 38, 68, 255),
    ground_rim=(15, 22, 40, 255),
    ground_top=(54, 74, 112, 255),
    ground_deep=(36, 50, 80, 255),
    pebble=(24, 34, 58, 255),
    dust=(148, 176, 218, 190),
)


def smoothstep01(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def lerp_color(a: tuple[int, int, int, int], b: tuple[int, int, int, int], t: float) -> tuple[int, int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
        int(a[3] + (b[3] - a[3]) * t),
    )


def blend_palette(a: BiomePalette, b: BiomePalette, raw_t: float) -> BiomePalette:
    t = smoothstep01(raw_t)
    return BiomePalette(
        sky_top=lerp_color(a.sky_top, b.sky_top, t),
        sky_bottom=lerp_color(a.sky_bottom, b.sky_bottom, t),
        celestial_core=lerp_color(a.celestial_core, b.celestial_core, t),
        celestial_glow=lerp_color(a.celestial_glow, b.celestial_glow, t),
        cloud=lerp_color(a.cloud, b.cloud, t),
        mesa=lerp_color(a.mesa, b.mesa, t),
        dune_far=lerp_color(a.dune_far, b.dune_far, t),
        dune_near=lerp_color(a.dune_near, b.dune_near, t),
        ground_rim=lerp_color(a.ground_rim, b.ground_rim, t),
        ground_top=lerp_color(a.ground_top, b.ground_top, t),
        ground_deep=lerp_color(a.ground_deep, b.ground_deep, t),
        pebble=lerp_color(a.pebble, b.pebble, t),
        dust=lerp_color(a.dust, b.dust, t),
    )


def sample_biome(score: int) -> tuple[BiomePalette, float, str]:
    cycle = (score / 2400.0) % 1.0
    if cycle < 0.333:
        local = cycle / 0.333
        return blend_palette(PALETTE_DAY, PALETTE_DUSK, local), 0.0, ("DAY" if local < 0.65 else "DUSK")
    if cycle < 0.666:
        local = (cycle - 0.333) / 0.333
        return blend_palette(PALETTE_DUSK, PALETTE_NIGHT, local), smoothstep01(local), ("DUSK" if local < 0.45 else "NIGHT")
    local = (cycle - 0.666) / 0.334
    return blend_palette(PALETTE_NIGHT, PALETTE_DAY, local), 1.0 - smoothstep01(local), ("NIGHT" if local < 0.55 else "DAWN")


def draw_cloud_cluster(x: float, y: float, scale: float, col: tuple[int, int, int, int]) -> None:
    raylib.DrawRectangleRounded((x, y + 8.0 * scale, 68.0 * scale, 16.0 * scale), 0.8, 6, col)
    raylib.DrawCircleV((x + 20.0 * scale, y + 10.0 * scale), 13.0 * scale, col)
    raylib.DrawCircleV((x + 38.0 * scale, y + 7.0 * scale), 16.0 * scale, col)
    raylib.DrawCircleV((x + 54.0 * scale, y + 12.0 * scale), 11.0 * scale, col)


def draw_mesa_tile(base_x: float, horizon_y: float, col: tuple[int, int, int, int]) -> None:
    raylib.DrawRectangle(int(base_x + 40), int(horizon_y - 68), 110, 68, col)
    raylib.DrawRectangle(int(base_x + 62), int(horizon_y - 92), 66, 24, col)
    raylib.DrawTriangle((base_x + 40.0, horizon_y - 68.0), (base_x + 4.0, horizon_y), (base_x + 40.0, horizon_y), col)
    raylib.DrawTriangle((base_x + 150.0, horizon_y - 68.0), (base_x + 150.0, horizon_y), (base_x + 192.0, horizon_y), col)

    raylib.DrawRectangle(int(base_x + 330), int(horizon_y - 54), 76, 54, col)
    raylib.DrawRectangle(int(base_x + 356), int(horizon_y - 84), 24, 30, col)
    raylib.DrawTriangle((base_x + 330.0, horizon_y - 54.0), (base_x + 298.0, horizon_y), (base_x + 330.0, horizon_y), col)
    raylib.DrawTriangle((base_x + 406.0, horizon_y - 54.0), (base_x + 406.0, horizon_y), (base_x + 440.0, horizon_y), col)

    raylib.DrawRectangle(int(base_x + 575), int(horizon_y - 60), 145, 60, col)
    raylib.DrawTriangle((base_x + 575.0, horizon_y - 60.0), (base_x + 538.0, horizon_y), (base_x + 575.0, horizon_y), col)
    raylib.DrawTriangle((base_x + 720.0, horizon_y - 60.0), (base_x + 720.0, horizon_y), (base_x + 758.0, horizon_y), col)


def draw_dune_layer(
    screen_w: int,
    ground_y: float,
    base_y: float,
    amplitude: float,
    wavelength: float,
    scroll: float,
    col: tuple[int, int, int, int],
) -> None:
    step = 8
    for x in range(0, screen_w, step):
        wx1 = x + scroll
        wx2 = x + step + scroll
        h1 = math.sin(wx1 / wavelength) * amplitude + math.cos(wx1 / (wavelength * 0.53)) * (amplitude * 0.35)
        h2 = math.sin(wx2 / wavelength) * amplitude + math.cos(wx2 / (wavelength * 0.53)) * (amplitude * 0.35)
        y_top = base_y - amplitude * 0.6 - 0.5 * (h1 + h2)
        raylib.DrawRectangle(x, int(y_top), step + 1, int(ground_y - y_top) + 2, col)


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

    env = DinoEnv(max_ticks=0)
    obs, _ = env.reset(seed=int(time.time()) & 0x7FFFFFFF)

    width = int(dino_cpp.SCREEN_WIDTH)
    height = int(dino_cpp.SCREEN_HEIGHT)
    ground_y = float(dino_cpp.GROUND_Y)
    player_x = float(dino_cpp.PLAYER_X)
    player_w = float(dino_cpp.PLAYER_W)
    init_speed = float(dino_cpp.INITIAL_SPEED)
    max_speed = float(dino_cpp.MAX_SPEED)

    raylib.InitWindow(width, height, b"Dino RL - Actor-Critic PPO Agent")
    raylib.SetTargetFPS(args.fps)

    assets_dir = REPO_ROOT / "assets"

    def load_crisp_tex(name: str):
        tex = raylib.LoadTexture(str(assets_dir / name).encode("utf-8"))
        if tex.id > 0:
            raylib.SetTextureFilter(tex, raylib.TEXTURE_FILTER_POINT)
        return tex

    dino_run1 = load_crisp_tex("dino_run1.png")
    dino_run2 = load_crisp_tex("dino_run2.png")
    dino_jump = load_crisp_tex("dino_jump.png")
    dino_hurt = load_crisp_tex("dino_hurt.png")
    dino_duck1 = load_crisp_tex("dino_duck1.png")
    dino_duck2 = load_crisp_tex("dino_duck2.png")
    cactus_small = load_crisp_tex("cactus_small.png")
    cactus_large = load_crisp_tex("cactus_large.png")
    bird1 = load_crisp_tex("bird1.png")
    bird2 = load_crisp_tex("bird2.png")

    all_textures = [
        dino_run1, dino_run2, dino_jump, dino_hurt, dino_duck1, dino_duck2,
        cactus_small, cactus_large, bird1, bird2,
    ]

    # Purely cosmetic visualizer FX state (never touches env.state)
    high_score = 0
    new_high_record = False
    scroll_px = 0.0
    cloud_px = 0.0
    prev_player_y = 0.0
    squash_x = 1.0
    squash_y = 1.0
    shake_timer = 0
    flash_timer = 0
    particles: list[list[float]] = []  # [x, y, vx, vy, size, life, max_life]
    fx_rng = random.Random(42)

    def spawn_dust(x: float, y: float, vx: float, vy: float, size: float, life: int) -> None:
        if len(particles) < 64:
            particles.append([x, y, vx, vy, size, float(life), float(life)])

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
                new_high_record = False
                prev_player_y = 0.0
                squash_x, squash_y = 1.0, 1.0
                particles.clear()
        else:
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                value_est = model.policy.predict_values(obs_tensor).item()
            action, _ = model.predict(obs, deterministic=True)
            action_int = int(action)

            obs, _reward, terminated, _truncated, _info = env.step(action_int)
            state = env.state

            if state.score > high_score:
                high_score = state.score
                new_high_record = state.score > 0

            scroll_px += state.game_speed
            cloud_px += 0.45 + state.game_speed * 0.04

            if prev_player_y == 0.0 and state.player_y > 0.0:
                squash_x, squash_y = 0.86, 1.16
                for _ in range(7):
                    spawn_dust(
                        player_x + 12.0,
                        ground_y - 2.0,
                        -state.game_speed * 0.35 - fx_rng.random() * 2.0,
                        -0.6 - fx_rng.random() * 1.6,
                        4.5,
                        16,
                    )
            elif prev_player_y > 0.0 and state.player_y == 0.0:
                squash_x, squash_y = 1.18, 0.84
                for _ in range(11):
                    spawn_dust(
                        player_x + 18.0,
                        ground_y - 2.0,
                        -3.2 + fx_rng.random() * 5.2,
                        -0.8 - fx_rng.random() * 2.1,
                        5.0,
                        18,
                    )

            if state.player_y == 0.0:
                cadence = 2 if state.is_ducking else 5
                if state.ticks_alive % cadence == 0:
                    spawn_dust(
                        player_x + 6.0,
                        ground_y - 2.0,
                        -state.game_speed * 0.42 - fx_rng.random() * 1.2,
                        -0.4 - fx_rng.random() * (1.5 if state.is_ducking else 0.9),
                        4.8 if state.is_ducking else 3.4,
                        14,
                    )

            prev_player_y = state.player_y

            if terminated:
                is_game_over = True
                game_over_timer = int(args.fps * 0.9)
                shake_timer = 10
                flash_timer = 6
                for _ in range(14):
                    spawn_dust(
                        player_x + player_w * 0.5,
                        ground_y - state.player_y - 12.0,
                        -2.5 + fx_rng.random() * 5.0,
                        -3.8 + fx_rng.random() * 2.5,
                        5.0,
                        22,
                    )

        squash_x += (1.0 - squash_x) * 0.24
        squash_y += (1.0 - squash_y) * 0.24
        if shake_timer > 0:
            shake_timer -= 1
        if flash_timer > 0:
            flash_timer -= 1

        alive_particles = []
        for p in particles:
            p[0] += p[2]
            p[1] += p[3]
            p[3] += 0.08
            p[5] -= 1.0
            if p[5] > 0:
                alive_particles.append(p)
        particles = alive_particles

        state = env.state
        pal, night_alpha, phase_name = sample_biome(state.score)
        anim_frame = (state.ticks_alive // 5) % 2

        cam_dx = (fx_rng.random() * 2.0 - 1.0) * (shake_timer * 0.65) if shake_timer > 0 else 0.0
        cam_dy = (fx_rng.random() * 2.0 - 1.0) * (shake_timer * 0.65) if shake_timer > 0 else 0.0

        raylib.BeginDrawing()

        # 1. Sky gradient & nocturnal stars
        raylib.DrawRectangleGradientV(0, 0, width, int(ground_y), pal.sky_top, pal.sky_bottom)
        if night_alpha > 0.02:
            for i in range(42):
                h1 = ((i + 1) * 2654435761) & 0xFFFFFFFF
                h1 ^= h1 >> 15
                h2 = ((i + 17) * 2246822519) & 0xFFFFFFFF
                h2 ^= h2 >> 13
                sx = (h1 % (width - 24)) + 12
                sy = (h2 % 215) + 16
                twinkle = 0.55 + 0.45 * math.sin(state.ticks_alive * 0.09 + i * 1.3)
                sz = 3 if (i % 6 == 0) else 2
                raylib.DrawRectangle(sx, sy, sz, sz, (235, 244, 255, int(235 * night_alpha * twinkle)))

        # 2. Sun / Crescent Moon
        cel_x = width * 0.56
        cel_y = 86.0 + (1.0 - abs(night_alpha * 2.0 - 1.0)) * 52.0
        raylib.DrawCircleV((cel_x, cel_y), 46.0, pal.celestial_glow)
        raylib.DrawCircleV((cel_x, cel_y), 24.0, pal.celestial_core)
        if night_alpha > 0.45:
            cut_a = int(240 * smoothstep01((night_alpha - 0.45) / 0.45))
            raylib.DrawCircleV((cel_x + 9.0, cel_y - 5.0), 20.0, (pal.sky_top[0], pal.sky_top[1], pal.sky_top[2], cut_a))

        # 3. Drifting Clouds, Mesas, and Sand Dunes
        cloud_wrap = width + 220.0
        for i, (cy, cscale) in enumerate(((58.0, 1.0), (108.0, 0.75), (74.0, 0.9), (132.0, 0.68))):
            cx = (i * 260.0 - cloud_px * (0.7 + 0.12 * i)) % cloud_wrap - 140.0
            draw_cloud_cluster(cx + cam_dx * 0.2, cy + cam_dy * 0.2, cscale, pal.cloud)

        mesa_offset = (scroll_px * 0.16) % 800.0
        draw_mesa_tile(-mesa_offset + cam_dx * 0.4, ground_y + cam_dy * 0.4, pal.mesa)
        draw_mesa_tile(-mesa_offset + 800.0 + cam_dx * 0.4, ground_y + cam_dy * 0.4, pal.mesa)

        draw_dune_layer(width, ground_y, ground_y - 26.0 + cam_dy * 0.6, 18.0, 135.0, scroll_px * 0.30, pal.dune_far)
        draw_dune_layer(width, ground_y, ground_y - 10.0 + cam_dy * 0.8, 12.0, 88.0, scroll_px * 0.52, pal.dune_near)

        # 4. Foreground Desert Track & Strata
        gy = int(ground_y + cam_dy)
        raylib.DrawRectangle(0, gy, width, height - gy, pal.ground_top)
        raylib.DrawRectangle(0, gy + 24, width, height - (gy + 24), pal.ground_deep)
        raylib.DrawRectangle(0, gy, width, 3, pal.ground_rim)

        track_scroll = int(scroll_px)
        for i in range(26):
            px = ((i * 73) - track_scroll) % (width + 40) - 20
            py = gy + 8 + ((i * 19) % 44)
            raylib.DrawRectangle(px, py, 3 + (i % 4) * 2, 2, pal.pebble)

        # 5. Wind Streaks at High Speed
        if state.game_speed > 10.5:
            wind_a = int(95 * smoothstep01((state.game_speed - 10.5) / (max_speed - 10.5)))
            for i in range(6):
                wx = ((i * 181) - int(scroll_px * 1.65)) % (width + 120) - 100
                wy = 80 + (i * 47) % 250
                raylib.DrawRectangle(wx, wy, 42 + (i % 3) * 22, 1, (255, 255, 255, wind_a))

        # 6. Contact Drop Shadows
        alt_factor = 1.0 / (1.0 + state.player_y / 75.0)
        raylib.DrawEllipse(
            int(player_x + player_w * 0.5 + cam_dx),
            int(ground_y + 3.0 + cam_dy),
            (24.0 if state.is_ducking else 18.0) * alt_factor,
            4.5 * alt_factor,
            (15, 18, 28, int(85 * alt_factor)),
        )
        for obs_item in state.obstacles:
            obs_alt = 1.0 / (1.0 + obs_item.y / 70.0)
            raylib.DrawEllipse(
                int(obs_item.x + obs_item.width * 0.5 + cam_dx),
                int(ground_y + 3.0 + cam_dy),
                (obs_item.width * 0.46) * obs_alt,
                4.0 * obs_alt,
                (15, 18, 28, int(78 * obs_alt)),
            )

        # 7. Draw Obstacles
        for obs_item in state.obstacles:
            sx = obs_item.x + cam_dx
            sy = ground_y - obs_item.y - obs_item.height + cam_dy
            if obs_item.y > 0.0:
                obs_tex = bird1 if anim_frame == 0 else bird2
            elif obs_item.width > 30.0:
                obs_tex = cactus_large
            else:
                obs_tex = cactus_small

            if obs_tex.id > 0:
                src = (0.0, 0.0, float(obs_tex.width), float(obs_tex.height))
                dst = (sx, sy, obs_item.width, obs_item.height)
                raylib.DrawTexturePro(obs_tex, src, dst, (0.0, 0.0), 0.0, raylib.WHITE)
            else:
                raylib.DrawRectangle(int(sx), int(sy), int(obs_item.width), int(obs_item.height), raylib.MAROON)

        # 8. Draw Dino with Squash & Stretch
        base_h = float(dino_cpp.PLAYER_H_DUCK if state.is_ducking else dino_cpp.PLAYER_H_STAND)
        base_w = 50.0 if state.is_ducking else player_w

        if is_game_over and dino_hurt.id > 0:
            dino_tex = dino_hurt
        elif state.player_y > 0.0:
            dino_tex = dino_jump if dino_jump.id > 0 else dino_run1
        elif state.is_ducking:
            dino_tex = dino_duck1 if anim_frame == 0 else dino_duck2
        else:
            dino_tex = dino_run1 if anim_frame == 0 else dino_run2

        draw_w = base_w * squash_x
        draw_h = base_h * squash_y
        feet_y = ground_y - state.player_y + cam_dy
        draw_x = player_x + (player_w - draw_w) * 0.5 + cam_dx
        draw_y = feet_y - draw_h

        if dino_tex.id > 0:
            src = (0.0, 0.0, float(dino_tex.width), float(dino_tex.height))
            if not is_game_over and state.game_speed > 13.0:
                ghost_a = int(85 * smoothstep01((state.game_speed - 13.0) / (max_speed - 13.0)))
                raylib.DrawTexturePro(
                    dino_tex, src, (draw_x - 11.0, draw_y, draw_w, draw_h), (0.0, 0.0), 0.0, (92, 214, 245, ghost_a)
                )
            raylib.DrawTexturePro(dino_tex, src, (draw_x, draw_y, draw_w, draw_h), (0.0, 0.0), 0.0, raylib.WHITE)
        else:
            raylib.DrawRectangle(int(draw_x), int(draw_y), int(draw_w), int(draw_h), raylib.DARKBLUE)

        # 9. Dust Particles & Crash Flash
        for p in particles:
            ratio = p[5] / p[6]
            c = (pal.dust[0], pal.dust[1], pal.dust[2], int(pal.dust[3] * ratio))
            raylib.DrawCircleV((p[0] + cam_dx, p[1] + cam_dy), p[4] * (0.45 + 0.55 * ratio), c)

        if flash_timer > 0:
            raylib.DrawRectangle(0, 0, width, height, (255, 92, 82, flash_timer * 18))

        # 10. Sleek Translucent Arcade HUD + Actor-Critic Telemetry
        hud_extra = f"ACTOR: {ACTION_NAMES[action_int]}   |   CRITIC V(s): {value_est:+.2f}"
        raylib.DrawRectangleRounded((13.0, 11.0, 307.0, 76.0), 0.32, 8, (255, 255, 255, 52))
        raylib.DrawRectangleRounded((14.0, 12.0, 305.0, 74.0), 0.32, 8, (16, 22, 36, 192))

        speed_label = f"SPEED  {state.game_speed / init_speed:.1f}x".encode("utf-8")
        raylib.DrawText(speed_label, 26, 20, 16, (232, 240, 250, 255))

        speed_t = smoothstep01((state.game_speed - init_speed) / (max_speed - init_speed))
        bar_col = (
            lerp_color((72, 214, 152, 255), (255, 206, 86, 255), speed_t * 2.0)
            if speed_t < 0.5
            else lerp_color((255, 206, 86, 255), (255, 94, 88, 255), (speed_t - 0.5) * 2.0)
        )
        raylib.DrawRectangleRounded((26.0, 43.0, 180.0, 9.0), 0.5, 4, (255, 255, 255, 36))
        raylib.DrawRectangleRounded((26.0, 43.0, 18.0 + 162.0 * speed_t, 9.0), 0.5, 4, bar_col)
        raylib.DrawText(hud_extra.encode("utf-8"), 26, 60, 14, (116, 236, 186, 255))

        right_w = 248.0
        right_x = width - right_w - 14.0
        raylib.DrawRectangleRounded((right_x - 1.0, 11.0, right_w + 2.0, 54.0), 0.32, 8, (255, 255, 255, 52))
        raylib.DrawRectangleRounded((right_x, 12.0, right_w, 52.0), 0.32, 8, (16, 22, 36, 192))
        raylib.DrawText(phase_name.encode("utf-8"), int(right_x + 14), 20, 13, (255, 214, 102, 235))
        raylib.DrawText(f"HI {high_score:05d}".encode("utf-8"), int(right_x + 14), 38, 15, (176, 192, 214, 240))
        score_bytes = f"{state.score:05d}".encode("utf-8")
        score_w = raylib.MeasureText(score_bytes, 26)
        raylib.DrawText(score_bytes, int(right_x + right_w - score_w - 14), 25, 26, raylib.WHITE)

        if is_game_over:
            raylib.DrawRectangle(0, 0, width, height, (10, 14, 24, 120))
            card_w, card_h = 360.0, 126.0
            card_x = (width - card_w) * 0.5
            card_y = (height - card_h) * 0.5 - 12.0
            raylib.DrawRectangleRounded((card_x - 2.0, card_y - 2.0, card_w + 4.0, card_h + 4.0), 0.16, 10, (242, 95, 92, 225))
            raylib.DrawRectangleRounded((card_x, card_y, card_w, card_h), 0.16, 10, (18, 24, 40, 242))

            over_txt = b"GAME OVER"
            over_w = raylib.MeasureText(over_txt, 32)
            raylib.DrawText(over_txt, (width - over_w) // 2, int(card_y + 20), 32, (255, 112, 102, 255))

            sub_str = f"NEW BEST SCORE: {state.score}!" if new_high_record else f"SCORE: {state.score}   |   BEST: {high_score}"
            sub_bytes = sub_str.encode("utf-8")
            sub_w = raylib.MeasureText(sub_bytes, 17)
            sub_col = (255, 220, 96, 255) if new_high_record else (214, 226, 242, 255)
            raylib.DrawText(sub_bytes, (width - sub_w) // 2, int(card_y + 72), 17, sub_col)

        raylib.EndDrawing()

    for tex in all_textures:
        if tex.id > 0:
            raylib.UnloadTexture(tex)
    raylib.CloseWindow()


if __name__ == "__main__":
    main()
