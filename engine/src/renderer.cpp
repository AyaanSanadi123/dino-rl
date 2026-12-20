#include "renderer.hpp"
#include <filesystem>

namespace dino {

namespace {

std::filesystem::path resolve_assets_dir(const char* explicit_dir) {
    namespace fs = std::filesystem;
    if (explicit_dir != nullptr && explicit_dir[0] != '\0') {
        return fs::path(explicit_dir);
    }
    const fs::path candidates[] = {
        fs::path("assets"),
        fs::path("../assets"),
        fs::path("../../assets")
    };
    for (const auto& candidate : candidates) {
        std::error_code ec;
        if (fs::exists(candidate / "dino_run1.png", ec)) {
            return candidate;
        }
    }
    return fs::path("assets");
}

Texture2D load_sprite(const std::filesystem::path& dir, const char* filename) {
    const std::string full_path = (dir / filename).string();
    return LoadTexture(full_path.c_str());
}

void unload_if_valid(Texture2D& tex) {
    if (tex.id > 0) {
        UnloadTexture(tex);
        tex.id = 0;
    }
}

} // namespace

Renderer::Renderer(int width, int height, const char* title, const char* assets_dir)
    : width_(width), height_(height) {
    InitWindow(width, height, title);
    SetTargetFPS(60);

    const auto dir     = resolve_assets_dir(assets_dir);
    tex_dino_run1_     = load_sprite(dir, "dino_run1.png");
    tex_dino_run2_     = load_sprite(dir, "dino_run2.png");
    tex_dino_duck1_    = load_sprite(dir, "dino_duck1.png");
    tex_dino_duck2_    = load_sprite(dir, "dino_duck2.png");
    tex_cactus_small_  = load_sprite(dir, "cactus_small.png");
    tex_cactus_large_  = load_sprite(dir, "cactus_large.png");
    tex_bird1_         = load_sprite(dir, "bird1.png");
    tex_bird2_         = load_sprite(dir, "bird2.png");
}

Renderer::~Renderer() {
    unload_if_valid(tex_dino_run1_);
    unload_if_valid(tex_dino_run2_);
    unload_if_valid(tex_dino_duck1_);
    unload_if_valid(tex_dino_duck2_);
    unload_if_valid(tex_cactus_small_);
    unload_if_valid(tex_cactus_large_);
    unload_if_valid(tex_bird1_);
    unload_if_valid(tex_bird2_);
    CloseWindow();
}

bool Renderer::should_close() const {
    return WindowShouldClose();
}

void Renderer::draw_state(const DinoState& state, bool is_game_over, const char* hud_extra) const {
    BeginDrawing();
    ClearBackground(RAYWHITE);

    DrawLine(0, static_cast<int>(GROUND_Y), width_, static_cast<int>(GROUND_Y), BLACK);

    const int anim_frame = (state.ticks_alive / 5) % 2;

    // 1. Draw Dino aligned with physics hitbox
    const float player_h        = state.is_ducking ? PLAYER_H_DUCK : PLAYER_H_STAND;
    const float screen_player_y = GROUND_Y - state.player_y - player_h;

    Texture2D dino_tex{};
    if (state.player_y > 0.0f) {
        dino_tex = tex_dino_run1_;
    } else if (state.is_ducking) {
        dino_tex = (anim_frame == 0) ? tex_dino_duck1_ : tex_dino_duck2_;
    } else {
        dino_tex = (anim_frame == 0) ? tex_dino_run1_ : tex_dino_run2_;
    }

    const Vector2 origin{0.0f, 0.0f};
    if (dino_tex.id > 0) {
        const Rectangle src{0.0f, 0.0f, static_cast<float>(dino_tex.width), static_cast<float>(dino_tex.height)};
        const Rectangle dst{PLAYER_X, screen_player_y, PLAYER_W, player_h};
        DrawTexturePro(dino_tex, src, dst, origin, 0.0f, WHITE);
    } else {
        DrawRectangle(
            static_cast<int>(PLAYER_X),
            static_cast<int>(screen_player_y),
            static_cast<int>(PLAYER_W),
            static_cast<int>(player_h),
            DARKBLUE
        );
    }

    // 2. Draw active obstacles from circular ring buffer
    for (int i = 0; i < state.obstacles.count; ++i) {
        const Obstacle* obs      = queue_get_const(&state.obstacles, i);
        const float screen_obs_y = GROUND_Y - obs->y - obs->height;

        Texture2D obs_tex{};
        if (obs->y > 0.0f) {
            obs_tex = (anim_frame == 0) ? tex_bird1_ : tex_bird2_;
        } else if (obs->width > 30.0f) {
            obs_tex = tex_cactus_large_;
        } else {
            obs_tex = tex_cactus_small_;
        }

        if (obs_tex.id > 0) {
            const Rectangle src{0.0f, 0.0f, static_cast<float>(obs_tex.width), static_cast<float>(obs_tex.height)};
            const Rectangle dst{obs->x, screen_obs_y, obs->width, obs->height};
            DrawTexturePro(obs_tex, src, dst, origin, 0.0f, WHITE);
        } else {
            DrawRectangle(
                static_cast<int>(obs->x),
                static_cast<int>(screen_obs_y),
                static_cast<int>(obs->width),
                static_cast<int>(obs->height),
                MAROON
            );
        }
    }

    // 3. HUD
    DrawText(TextFormat("SCORE: %d", state.score), 20, 20, 20, DARKGRAY);
    DrawText(TextFormat("SPEED: %.2f", state.game_speed), 20, 48, 16, GRAY);
    if (hud_extra != nullptr && hud_extra[0] != '\0') {
        DrawText(hud_extra, 20, 72, 16, DARKGREEN);
    }

    if (is_game_over) {
        const int over_w = MeasureText("GAME OVER - PRESS SPACE", 30);
        DrawText("GAME OVER - PRESS SPACE", (width_ - over_w) / 2, height_ / 2 - 30, 30, MAROON);
    }

    EndDrawing();
}

} // namespace dino
