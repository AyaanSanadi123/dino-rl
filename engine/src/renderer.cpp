#include "renderer.hpp"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

namespace dino {

namespace {

struct BiomePalette {
    Color sky_top;
    Color sky_bottom;
    Color celestial_core;
    Color celestial_glow;
    Color cloud;
    Color mesa;
    Color dune_far;
    Color dune_near;
    Color ground_rim;
    Color ground_top;
    Color ground_deep;
    Color pebble;
    Color dust;
};

constexpr BiomePalette PALETTE_DAY = {
    {  74, 182, 232, 255 }, // sky_top (vibrant canyon cyan)
    { 252, 234, 182, 255 }, // sky_bottom (warm desert horizon)
    { 255, 242, 148, 255 }, // celestial_core (sun)
    { 255, 220, 120,  75 }, // celestial_glow
    { 255, 252, 242, 210 }, // cloud
    { 210, 142, 110, 255 }, // mesa (distant terracotta plateaus)
    { 230, 172, 108, 255 }, // dune_far
    { 214, 148,  84, 255 }, // dune_near
    {  92,  58,  36, 255 }, // ground_rim
    { 234, 188, 120, 255 }, // ground_top
    { 192, 136,  78, 255 }, // ground_deep
    { 148,  98,  54, 255 }, // pebble
    { 242, 212, 158, 210 }, // dust
};

constexpr BiomePalette PALETTE_DUSK = {
    {  56,  30,  94, 255 }, // sky_top (deep twilight violet)
    { 255, 118,  72, 255 }, // sky_bottom (fiery sunset coral)
    { 255, 196,  92, 255 }, // celestial_core (setting sun)
    { 255, 110,  68,  95 }, // celestial_glow
    { 255, 174, 148, 185 }, // cloud (rose-tinted clouds)
    { 118,  54,  92, 255 }, // mesa (plum canyon silhouettes)
    { 164,  78,  96, 255 }, // dune_far
    { 132,  58,  78, 255 }, // dune_near
    {  58,  24,  44, 255 }, // ground_rim
    { 178,  98,  88, 255 }, // ground_top
    { 124,  58,  64, 255 }, // ground_deep
    {  88,  38,  48, 255 }, // pebble
    { 238, 156, 132, 205 }, // dust
};

constexpr BiomePalette PALETTE_NIGHT = {
    {  10,  14,  34, 255 }, // sky_top (midnight navy)
    {  40,  62, 114, 255 }, // sky_bottom (moonlit indigo horizon glow)
    { 232, 244, 255, 255 }, // celestial_core (crescent moon)
    { 130, 195, 255,  65 }, // celestial_glow
    {  84, 110, 164, 135 }, // cloud (nocturnal mist)
    {  20,  30,  58, 255 }, // mesa (crisp dark nocturnal silhouettes)
    {  32,  48,  84, 255 }, // dune_far
    {  25,  38,  68, 255 }, // dune_near
    {  15,  22,  40, 255 }, // ground_rim
    {  54,  74, 112, 255 }, // ground_top
    {  36,  50,  80, 255 }, // ground_deep
    {  24,  34,  58, 255 }, // pebble
    { 148, 176, 218, 190 }, // dust
};

uint8_t lerp_u8(uint8_t a, uint8_t b, float t) {
    return static_cast<uint8_t>(static_cast<float>(a) + (static_cast<float>(b) - static_cast<float>(a)) * t);
}

Color lerp_color(Color a, Color b, float t) {
    if (t <= 0.0f) return a;
    if (t >= 1.0f) return b;
    return Color{
        lerp_u8(a.r, b.r, t),
        lerp_u8(a.g, b.g, t),
        lerp_u8(a.b, b.b, t),
        lerp_u8(a.a, b.a, t)
    };
}

float smoothstep01(float t) {
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    return t * t * (3.0f - 2.0f * t);
}

BiomePalette blend_palette(const BiomePalette& a, const BiomePalette& b, float raw_t) {
    const float t = smoothstep01(raw_t);
    return BiomePalette{
        lerp_color(a.sky_top, b.sky_top, t),
        lerp_color(a.sky_bottom, b.sky_bottom, t),
        lerp_color(a.celestial_core, b.celestial_core, t),
        lerp_color(a.celestial_glow, b.celestial_glow, t),
        lerp_color(a.cloud, b.cloud, t),
        lerp_color(a.mesa, b.mesa, t),
        lerp_color(a.dune_far, b.dune_far, t),
        lerp_color(a.dune_near, b.dune_near, t),
        lerp_color(a.ground_rim, b.ground_rim, t),
        lerp_color(a.ground_top, b.ground_top, t),
        lerp_color(a.ground_deep, b.ground_deep, t),
        lerp_color(a.pebble, b.pebble, t),
        lerp_color(a.dust, b.dust, t),
    };
}

BiomePalette sample_biome(int score, float& out_night_alpha, const char*& out_phase_name) {
    // Full Day -> Dusk -> Night -> Day loop every 2400 score points
    const float cycle = std::fmod(static_cast<float>(score) / 2400.0f, 1.0f);
    if (cycle < 0.333f) {
        const float local = cycle / 0.333f;
        out_night_alpha   = 0.0f;
        out_phase_name    = (local < 0.65f) ? "DAY" : "DUSK";
        return blend_palette(PALETTE_DAY, PALETTE_DUSK, local);
    } else if (cycle < 0.666f) {
        const float local = (cycle - 0.333f) / 0.333f;
        out_night_alpha   = smoothstep01(local);
        out_phase_name    = (local < 0.45f) ? "DUSK" : "NIGHT";
        return blend_palette(PALETTE_DUSK, PALETTE_NIGHT, local);
    } else {
        const float local = (cycle - 0.666f) / 0.334f;
        out_night_alpha   = 1.0f - smoothstep01(local);
        out_phase_name    = (local < 0.55f) ? "NIGHT" : "DAWN";
        return blend_palette(PALETTE_NIGHT, PALETTE_DAY, local);
    }
}

float fx_rand_float(uint32_t* rng) {
    uint32_t x = *rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *rng = x;
    return static_cast<float>(x & 0xFFFFu) / 65535.0f;
}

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

Texture2D load_crisp_sprite(const std::filesystem::path& dir, const char* filename) {
    const std::string full_path = (dir / filename).string();
    Texture2D tex = LoadTexture(full_path.c_str());
    if (tex.id > 0) {
        SetTextureFilter(tex, TEXTURE_FILTER_POINT);
    }
    return tex;
}

void unload_if_valid(Texture2D& tex) {
    if (tex.id > 0) {
        UnloadTexture(tex);
        tex.id = 0;
    }
}

void draw_cloud_cluster(float x, float y, float scale, Color col) {
    DrawRectangleRounded(Rectangle{x, y + 8.0f * scale, 68.0f * scale, 16.0f * scale}, 0.8f, 6, col);
    DrawCircleV(Vector2{x + 20.0f * scale, y + 10.0f * scale}, 13.0f * scale, col);
    DrawCircleV(Vector2{x + 38.0f * scale, y +  7.0f * scale}, 16.0f * scale, col);
    DrawCircleV(Vector2{x + 54.0f * scale, y + 12.0f * scale}, 11.0f * scale, col);
}

void draw_mesa_tile(float base_x, float horizon_y, Color col) {
    // Stepped Monument-Valley canyon mesas across an 800px repeating tile
    DrawRectangle(static_cast<int>(base_x +  40), static_cast<int>(horizon_y - 68), 110, 68, col);
    DrawRectangle(static_cast<int>(base_x +  62), static_cast<int>(horizon_y - 92),  66, 24, col);
    DrawTriangle(
        Vector2{base_x + 40.0f, horizon_y - 68.0f},
        Vector2{base_x +  4.0f, horizon_y},
        Vector2{base_x + 40.0f, horizon_y},
        col
    );
    DrawTriangle(
        Vector2{base_x + 150.0f, horizon_y - 68.0f},
        Vector2{base_x + 150.0f, horizon_y},
        Vector2{base_x + 192.0f, horizon_y},
        col
    );

    // Spire formation
    DrawRectangle(static_cast<int>(base_x + 330), static_cast<int>(horizon_y - 54), 76, 54, col);
    DrawRectangle(static_cast<int>(base_x + 356), static_cast<int>(horizon_y - 84), 24, 30, col);
    DrawTriangle(
        Vector2{base_x + 330.0f, horizon_y - 54.0f},
        Vector2{base_x + 298.0f, horizon_y},
        Vector2{base_x + 330.0f, horizon_y},
        col
    );
    DrawTriangle(
        Vector2{base_x + 406.0f, horizon_y - 54.0f},
        Vector2{base_x + 406.0f, horizon_y},
        Vector2{base_x + 440.0f, horizon_y},
        col
    );

    // Broad flat tabletop butte
    DrawRectangle(static_cast<int>(base_x + 575), static_cast<int>(horizon_y - 60), 145, 60, col);
    DrawTriangle(
        Vector2{base_x + 575.0f, horizon_y - 60.0f},
        Vector2{base_x + 538.0f, horizon_y},
        Vector2{base_x + 575.0f, horizon_y},
        col
    );
    DrawTriangle(
        Vector2{base_x + 720.0f, horizon_y - 60.0f},
        Vector2{base_x + 720.0f, horizon_y},
        Vector2{base_x + 758.0f, horizon_y},
        col
    );
}

void draw_dune_layer(int screen_w, float base_y, float amplitude, float wavelength, float scroll, Color col) {
    constexpr int STEP = 8;
    for (int x = 0; x < screen_w; x += STEP) {
        const float wx1 = static_cast<float>(x) + scroll;
        const float wx2 = static_cast<float>(x + STEP) + scroll;
        const float h1  = std::sin(wx1 / wavelength) * amplitude
                        + std::cos(wx1 / (wavelength * 0.53f)) * (amplitude * 0.35f);
        const float h2  = std::sin(wx2 / wavelength) * amplitude
                        + std::cos(wx2 / (wavelength * 0.53f)) * (amplitude * 0.35f);
        const float y_top = base_y - amplitude * 0.6f - 0.5f * (h1 + h2);
        DrawRectangle(x, static_cast<int>(y_top), STEP + 1, static_cast<int>(GROUND_Y - y_top) + 2, col);
    }
}

} // namespace

Renderer::Renderer(int width, int height, const char* title, const char* assets_dir)
    : width_(width), height_(height) {
    InitWindow(width, height, title);
    SetTargetFPS(60);

    const auto dir     = resolve_assets_dir(assets_dir);
    tex_dino_run1_     = load_crisp_sprite(dir, "dino_run1.png");
    tex_dino_run2_     = load_crisp_sprite(dir, "dino_run2.png");
    tex_dino_jump_     = load_crisp_sprite(dir, "dino_jump.png");
    tex_dino_hurt_     = load_crisp_sprite(dir, "dino_hurt.png");
    tex_dino_duck1_    = load_crisp_sprite(dir, "dino_duck1.png");
    tex_dino_duck2_    = load_crisp_sprite(dir, "dino_duck2.png");
    tex_cactus_small_  = load_crisp_sprite(dir, "cactus_small.png");
    tex_cactus_large_  = load_crisp_sprite(dir, "cactus_large.png");
    tex_bird1_         = load_crisp_sprite(dir, "bird1.png");
    tex_bird2_         = load_crisp_sprite(dir, "bird2.png");
}

Renderer::~Renderer() {
    unload_if_valid(tex_dino_run1_);
    unload_if_valid(tex_dino_run2_);
    unload_if_valid(tex_dino_jump_);
    unload_if_valid(tex_dino_hurt_);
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

void Renderer::spawn_dust(float x, float y, float vx, float vy, float size, int life) const {
    for (int i = 0; i < MAX_PARTICLES; ++i) {
        if (!particles_[i].active) {
            particles_[i] = DustParticle{x, y, vx, vy, size, life, life, true};
            return;
        }
    }
}

void Renderer::update_visual_fx(const DinoState& state, bool is_game_over) const {
    // Detect fresh episode reset
    if (prev_ticks_ < 0 || state.ticks_alive < prev_ticks_) {
        prev_player_y_   = state.player_y;
        prev_score_      = state.score;
        prev_game_over_  = false;
        new_high_record_ = false;
        squash_x_        = 1.0f;
        squash_y_        = 1.0f;
        shake_timer_     = 0;
        flash_timer_     = 0;
        milestone_timer_ = 0;
        for (auto& p : particles_) p.active = false;
    }

    if (state.score > high_score_) {
        high_score_      = state.score;
        new_high_record_ = (state.score > 0);
    }

    // Crash impact trigger
    if (is_game_over && !prev_game_over_) {
        shake_timer_ = 10;
        flash_timer_ = 6;
        for (int i = 0; i < 14; ++i) {
            const float vx = -2.5f + fx_rand_float(&fx_rng_) * 5.0f;
            const float vy = -3.8f + fx_rand_float(&fx_rng_) * 2.5f;
            spawn_dust(PLAYER_X + PLAYER_W * 0.5f, GROUND_Y - state.player_y - 12.0f, vx, vy, 5.0f, 22);
        }
    }

    // Advance parallax & dust only when episode is running and ticks advance
    if (!is_game_over && state.ticks_alive != prev_ticks_) {
        scroll_px_ += state.game_speed;
        cloud_px_  += 0.45f + state.game_speed * 0.04f;

        // Jump takeoff stretch + puff
        if (prev_player_y_ == 0.0f && state.player_y > 0.0f) {
            squash_x_ = 0.86f;
            squash_y_ = 1.16f;
            for (int i = 0; i < 7; ++i) {
                const float vx = -state.game_speed * 0.35f - fx_rand_float(&fx_rng_) * 2.0f;
                const float vy = -0.6f - fx_rand_float(&fx_rng_) * 1.6f;
                spawn_dust(PLAYER_X + 12.0f, GROUND_Y - 2.0f, vx, vy, 4.5f, 16);
            }
        }
        // Landing squash + radial sand burst
        else if (prev_player_y_ > 0.0f && state.player_y == 0.0f) {
            squash_x_ = 1.18f;
            squash_y_ = 0.84f;
            for (int i = 0; i < 11; ++i) {
                const float vx = -3.2f + fx_rand_float(&fx_rng_) * 5.2f;
                const float vy = -0.8f - fx_rand_float(&fx_rng_) * 2.1f;
                spawn_dust(PLAYER_X + 18.0f, GROUND_Y - 2.0f, vx, vy, 5.0f, 18);
            }
        }

        // Running footstep sand puffs & heavier duck-slide plumes
        if (state.player_y == 0.0f) {
            const int cadence = state.is_ducking ? 2 : 5;
            if (state.ticks_alive % cadence == 0) {
                const float vx   = -state.game_speed * 0.42f - fx_rand_float(&fx_rng_) * 1.2f;
                const float vy   = -0.4f - fx_rand_float(&fx_rng_) * (state.is_ducking ? 1.5f : 0.9f);
                const float size = state.is_ducking ? 4.8f : 3.4f;
                spawn_dust(PLAYER_X + 6.0f, GROUND_Y - 2.0f, vx, vy, size, 14);
            }
        }

        // Score milestone callout every 500 points
        if (state.score > 0 && (state.score / 500) > (prev_score_ / 500)) {
            milestone_score_ = (state.score / 500) * 500;
            milestone_timer_ = 55;
        }
    }

    // Spring squash/stretch smoothly back to neutral (1, 1)
    squash_x_ += (1.0f - squash_x_) * 0.24f;
    squash_y_ += (1.0f - squash_y_) * 0.24f;

    if (shake_timer_ > 0) shake_timer_--;
    if (flash_timer_ > 0) flash_timer_--;
    if (milestone_timer_ > 0) milestone_timer_--;

    for (auto& p : particles_) {
        if (!p.active) continue;
        p.x  += p.vx;
        p.y  += p.vy;
        p.vy += 0.08f;
        p.life--;
        if (p.life <= 0) p.active = false;
    }

    prev_player_y_  = state.player_y;
    prev_ticks_     = state.ticks_alive;
    prev_score_     = state.score;
    prev_game_over_ = is_game_over;
}

void Renderer::draw_state(const DinoState& state, bool is_game_over, const char* hud_extra) const {
    update_visual_fx(state, is_game_over);

    float night_alpha = 0.0f;
    const char* phase_name = "DAY";
    const BiomePalette pal = sample_biome(state.score, night_alpha, phase_name);

    // Subtle camera shake offset on crash
    float cam_dx = 0.0f;
    float cam_dy = 0.0f;
    if (shake_timer_ > 0) {
        const float mag = static_cast<float>(shake_timer_) * 0.65f;
        cam_dx = (fx_rand_float(&fx_rng_) * 2.0f - 1.0f) * mag;
        cam_dy = (fx_rand_float(&fx_rng_) * 2.0f - 1.0f) * mag;
    }

    BeginDrawing();

    // 1. Vertical Desert Sky Gradient
    DrawRectangleGradientV(0, 0, width_, static_cast<int>(GROUND_Y), pal.sky_top, pal.sky_bottom);

    // 2. Twinkling Nocturnal Starfield (organic hash scatter, fades in during dusk/night)
    if (night_alpha > 0.02f) {
        for (uint32_t i = 0; i < 42u; ++i) {
            uint32_t h1 = (i + 1u) * 2654435761u;
            h1 ^= (h1 >> 15);
            uint32_t h2 = (i + 17u) * 2246822519u;
            h2 ^= (h2 >> 13);
            const float sx = static_cast<float>((h1 % static_cast<uint32_t>(width_ - 24)) + 12u);
            const float sy = static_cast<float>((h2 % 215u) + 16u);
            const float twinkle = 0.55f + 0.45f * std::sin(static_cast<float>(state.ticks_alive) * 0.09f + static_cast<float>(i) * 1.3f);
            const auto alpha = static_cast<uint8_t>(235.0f * night_alpha * twinkle);
            const int sz = (i % 6u == 0u) ? 3 : 2;
            DrawRectangle(static_cast<int>(sx), static_cast<int>(sy), sz, sz, Color{235, 244, 255, alpha});
        }
    }

    // 3. Sun / Crescent Moon centered in open sky vista between HUD cards
    const float celestial_x = static_cast<float>(width_) * 0.56f;
    const float celestial_y = 86.0f + (1.0f - std::fabs(night_alpha * 2.0f - 1.0f)) * 52.0f;
    DrawCircleV(Vector2{celestial_x, celestial_y}, 46.0f, pal.celestial_glow);
    DrawCircleV(Vector2{celestial_x, celestial_y}, 24.0f, pal.celestial_core);
    if (night_alpha > 0.45f) {
        // Carve crescent shadow on the moon
        const float cut_alpha = smoothstep01((night_alpha - 0.45f) / 0.45f);
        Color mask = pal.sky_top;
        mask.a = static_cast<uint8_t>(240.0f * cut_alpha);
        DrawCircleV(Vector2{celestial_x + 9.0f, celestial_y - 5.0f}, 20.0f, mask);
    }

    // 4. Parallax Layer 1: Drifting Desert Clouds
    const float cloud_wrap = static_cast<float>(width_) + 220.0f;
    const float cloud_ys[4]     = { 58.0f, 108.0f, 74.0f, 132.0f };
    const float cloud_scales[4] = { 1.00f,  0.75f, 0.90f,  0.68f };
    for (int i = 0; i < 4; ++i) {
        float cx = std::fmod(static_cast<float>(i) * 260.0f - cloud_px_ * (0.7f + 0.12f * i), cloud_wrap);
        if (cx < -140.0f) cx += cloud_wrap;
        draw_cloud_cluster(cx + cam_dx * 0.2f, cloud_ys[i] + cam_dy * 0.2f, cloud_scales[i], pal.cloud);
    }

    // 5. Parallax Layer 2: Distant Monument-Valley Mesas (0.16x speed)
    const float mesa_offset = std::fmod(scroll_px_ * 0.16f, 800.0f);
    draw_mesa_tile(-mesa_offset + cam_dx * 0.4f, GROUND_Y + cam_dy * 0.4f, pal.mesa);
    draw_mesa_tile(-mesa_offset + 800.0f + cam_dx * 0.4f, GROUND_Y + cam_dy * 0.4f, pal.mesa);

    // 6. Parallax Layer 3 & 4: Rolling Far & Near Sand Dunes
    draw_dune_layer(width_, GROUND_Y - 26.0f + cam_dy * 0.6f, 18.0f, 135.0f, scroll_px_ * 0.30f, pal.dune_far);
    draw_dune_layer(width_, GROUND_Y - 10.0f + cam_dy * 0.8f, 12.0f,  88.0f, scroll_px_ * 0.52f, pal.dune_near);

    // 7. Foreground Desert Floor & Scrolling Geological Strata (1.0x speed)
    const int gy = static_cast<int>(GROUND_Y + cam_dy);
    DrawRectangle(0, gy, width_, height_ - gy, pal.ground_top);
    DrawRectangle(0, gy + 24, width_, height_ - (gy + 24), pal.ground_deep);
    DrawRectangle(0, gy, width_, 3, pal.ground_rim);

    // Scrolling desert pebbles, track dashes, and scrub tufts
    const int track_scroll = static_cast<int>(scroll_px_);
    for (int i = 0; i < 26; ++i) {
        int px = ((i * 73) - track_scroll) % (width_ + 40);
        if (px < -20) px += (width_ + 40);
        const int py = gy + 8 + ((i * 19) % 44);
        const int pw = 3 + (i % 4) * 2;
        DrawRectangle(px, py, pw, 2, pal.pebble);
    }

    // 8. High-Speed Wind Streaks (appear above speed 10.5)
    if (state.game_speed > 10.5f) {
        const float intensity = smoothstep01((state.game_speed - 10.5f) / (MAX_SPEED - 10.5f));
        const auto wind_a = static_cast<uint8_t>(95.0f * intensity);
        for (int i = 0; i < 6; ++i) {
            int wx = ((i * 181) - static_cast<int>(scroll_px_ * 1.65f)) % (width_ + 120);
            if (wx < -100) wx += (width_ + 120);
            const int wy = 80 + (i * 47) % 250;
            DrawRectangle(wx, wy, 42 + (i % 3) * 22, 1, Color{255, 255, 255, wind_a});
        }
    }

    // 9. Contact Shadows on the Ground Plane (huge depth & jump-height cue!)
    {
        const float alt_factor = 1.0f / (1.0f + state.player_y / 75.0f);
        const float base_rx    = (state.is_ducking ? 24.0f : 18.0f) * alt_factor;
        const float base_ry    = 4.5f * alt_factor;
        const auto  shadow_a   = static_cast<uint8_t>(85.0f * alt_factor);
        DrawEllipse(
            static_cast<int>(PLAYER_X + PLAYER_W * 0.5f + cam_dx),
            static_cast<int>(GROUND_Y + 3.0f + cam_dy),
            base_rx,
            base_ry,
            Color{15, 18, 28, shadow_a}
        );

        for (int i = 0; i < state.obstacles.count; ++i) {
            const Obstacle* obs = queue_get_const(&state.obstacles, i);
            const float obs_alt = 1.0f / (1.0f + obs->y / 70.0f);
            DrawEllipse(
                static_cast<int>(obs->x + obs->width * 0.5f + cam_dx),
                static_cast<int>(GROUND_Y + 3.0f + cam_dy),
                (obs->width * 0.46f) * obs_alt,
                4.0f * obs_alt,
                Color{15, 18, 28, static_cast<uint8_t>(78.0f * obs_alt)}
            );
        }
    }

    const int anim_frame = (state.ticks_alive / 5) % 2;
    const Vector2 origin{0.0f, 0.0f};

    // 10. Draw Active Obstacles
    for (int i = 0; i < state.obstacles.count; ++i) {
        const Obstacle* obs      = queue_get_const(&state.obstacles, i);
        const float screen_obs_y = GROUND_Y - obs->y - obs->height + cam_dy;
        const float screen_obs_x = obs->x + cam_dx;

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
            const Rectangle dst{screen_obs_x, screen_obs_y, obs->width, obs->height};
            DrawTexturePro(obs_tex, src, dst, origin, 0.0f, WHITE);
        } else {
            DrawRectangle(
                static_cast<int>(screen_obs_x),
                static_cast<int>(screen_obs_y),
                static_cast<int>(obs->width),
                static_cast<int>(obs->height),
                MAROON
            );
        }
    }

    // 11. Draw Dino with Squash & Stretch + High-Speed Motion Afterimage
    {
        const float base_h = state.is_ducking ? PLAYER_H_DUCK : PLAYER_H_STAND;
        // Duck sprite is 50x30 wide-profile; center visually over the 40px physics footprint
        const float base_w = state.is_ducking ? 50.0f : PLAYER_W;

        Texture2D dino_tex{};
        if (is_game_over && tex_dino_hurt_.id > 0) {
            dino_tex = tex_dino_hurt_;
        } else if (state.player_y > 0.0f) {
            dino_tex = (tex_dino_jump_.id > 0) ? tex_dino_jump_ : tex_dino_run1_;
        } else if (state.is_ducking) {
            dino_tex = (anim_frame == 0) ? tex_dino_duck1_ : tex_dino_duck2_;
        } else {
            dino_tex = (anim_frame == 0) ? tex_dino_run1_ : tex_dino_run2_;
        }

        const float draw_w = base_w * squash_x_;
        const float draw_h = base_h * squash_y_;
        const float feet_y = GROUND_Y - state.player_y + cam_dy;
        const float draw_x = PLAYER_X + (PLAYER_W - draw_w) * 0.5f + cam_dx;
        const float draw_y = feet_y - draw_h;

        if (dino_tex.id > 0) {
            const Rectangle src{0.0f, 0.0f, static_cast<float>(dino_tex.width), static_cast<float>(dino_tex.height)};
            if (!is_game_over && state.game_speed > 13.0f) {
                const float ghost_t = smoothstep01((state.game_speed - 13.0f) / (MAX_SPEED - 13.0f));
                const Rectangle ghost_dst{draw_x - 11.0f, draw_y, draw_w, draw_h};
                DrawTexturePro(dino_tex, src, ghost_dst, origin, 0.0f, Color{92, 214, 245, static_cast<uint8_t>(85.0f * ghost_t)});
            }
            const Rectangle dst{draw_x, draw_y, draw_w, draw_h};
            DrawTexturePro(dino_tex, src, dst, origin, 0.0f, WHITE);
        } else {
            DrawRectangle(
                static_cast<int>(draw_x),
                static_cast<int>(draw_y),
                static_cast<int>(draw_w),
                static_cast<int>(draw_h),
                DARKBLUE
            );
        }
    }

    // 12. Foreground Sand & Dust Particles
    for (const auto& p : particles_) {
        if (!p.active) continue;
        const float life_ratio = static_cast<float>(p.life) / static_cast<float>(p.max_life);
        Color c = pal.dust;
        c.a = static_cast<uint8_t>(static_cast<float>(c.a) * life_ratio);
        const float r = p.size * (0.45f + 0.55f * life_ratio);
        DrawCircleV(Vector2{p.x + cam_dx, p.y + cam_dy}, r, c);
    }

    // Milestone floating banner (+500, +1000, ...)
    if (milestone_timer_ > 0) {
        const float progress = 1.0f - (static_cast<float>(milestone_timer_) / 55.0f);
        const float float_y  = GROUND_Y - 105.0f - progress * 28.0f;
        const auto  alpha    = static_cast<uint8_t>(255.0f * (1.0f - progress));
        const char* txt      = TextFormat("+%d!", milestone_score_);
        DrawText(txt, static_cast<int>(PLAYER_X + 2), static_cast<int>(float_y + 2), 20, Color{15, 20, 32, alpha});
        DrawText(txt, static_cast<int>(PLAYER_X), static_cast<int>(float_y), 20, Color{255, 220, 92, alpha});
    }

    // Crash flash overlay
    if (flash_timer_ > 0) {
        const auto fa = static_cast<uint8_t>(flash_timer_ * 18);
        DrawRectangle(0, 0, width_, height_, Color{255, 92, 82, fa});
    }

    // 13. Sleek Translucent Arcade HUD Cards
    {
        const bool has_extra = (hud_extra != nullptr && hud_extra[0] != '\0');
        const float left_h   = has_extra ? 74.0f : 52.0f;
        const float left_w   = has_extra ? 305.0f : 210.0f;

        // Top-left Speed & Telemetry pill
        DrawRectangleRounded(Rectangle{13.0f, 11.0f, left_w + 2.0f, left_h + 2.0f}, 0.32f, 8, Color{255, 255, 255, 52});
        DrawRectangleRounded(Rectangle{14.0f, 12.0f, left_w, left_h}, 0.32f, 8, Color{16, 22, 36, 192});

        DrawText(TextFormat("SPEED  %.1fx", state.game_speed / INITIAL_SPEED), 26, 20, 16, Color{232, 240, 250, 255});

        const float speed_t = smoothstep01((state.game_speed - INITIAL_SPEED) / (MAX_SPEED - INITIAL_SPEED));
        const Color bar_col = (speed_t < 0.5f)
            ? lerp_color(Color{72, 214, 152, 255}, Color{255, 206, 86, 255}, speed_t * 2.0f)
            : lerp_color(Color{255, 206, 86, 255}, Color{255, 94, 88, 255}, (speed_t - 0.5f) * 2.0f);

        DrawRectangleRounded(Rectangle{26.0f, 43.0f, 180.0f, 9.0f}, 0.5f, 4, Color{255, 255, 255, 36});
        DrawRectangleRounded(Rectangle{26.0f, 43.0f, 18.0f + 162.0f * speed_t, 9.0f}, 0.5f, 4, bar_col);

        if (has_extra) {
            DrawText(hud_extra, 26, 60, 14, Color{116, 236, 186, 255});
        }

        // Top-right Biome & High-Score / Score pill
        const float right_w = 248.0f;
        const float right_x = static_cast<float>(width_) - right_w - 14.0f;
        DrawRectangleRounded(Rectangle{right_x - 1.0f, 11.0f, right_w + 2.0f, 54.0f}, 0.32f, 8, Color{255, 255, 255, 52});
        DrawRectangleRounded(Rectangle{right_x, 12.0f, right_w, 52.0f}, 0.32f, 8, Color{16, 22, 36, 192});

        DrawText(phase_name, static_cast<int>(right_x + 14.0f), 20, 13, Color{255, 214, 102, 235});
        DrawText(TextFormat("HI %05d", high_score_), static_cast<int>(right_x + 14.0f), 38, 15, Color{176, 192, 214, 240});
        const char* score_str = TextFormat("%05d", state.score);
        const int score_w = MeasureText(score_str, 26);
        DrawText(score_str, static_cast<int>(right_x + right_w - score_w - 14.0f), 25, 26, WHITE);
    }

    // 14. Polished Game Over Modal Card
    if (is_game_over) {
        DrawRectangle(0, 0, width_, height_, Color{10, 14, 24, 120});

        const float card_w = 360.0f;
        const float card_h = 148.0f;
        const float card_x = (static_cast<float>(width_) - card_w) * 0.5f;
        const float card_y = (static_cast<float>(height_) - card_h) * 0.5f - 14.0f;

        DrawRectangleRounded(Rectangle{card_x - 2.0f, card_y - 2.0f, card_w + 4.0f, card_h + 4.0f}, 0.16f, 10, Color{242, 95, 92, 225});
        DrawRectangleRounded(Rectangle{card_x, card_y, card_w, card_h}, 0.16f, 10, Color{18, 24, 40, 242});

        const char* title_txt = "GAME OVER";
        const int title_w = MeasureText(title_txt, 32);
        DrawText(title_txt, (width_ - title_w) / 2, static_cast<int>(card_y + 20.0f), 32, Color{255, 112, 102, 255});

        const char* sub_txt = new_high_record_
            ? TextFormat("NEW BEST SCORE: %d!", state.score)
            : TextFormat("SCORE: %d   |   BEST: %d", state.score, high_score_);
        const int sub_w = MeasureText(sub_txt, 17);
        const Color sub_col = new_high_record_ ? Color{255, 220, 96, 255} : Color{214, 226, 242, 255};
        DrawText(sub_txt, (width_ - sub_w) / 2, static_cast<int>(card_y + 66.0f), 17, sub_col);

        const float pulse = 0.55f + 0.45f * std::sin(static_cast<float>(GetTime()) * 6.0f);
        const char* retry_txt = "PRESS SPACE TO PLAY AGAIN";
        const int retry_w = MeasureText(retry_txt, 15);
        DrawText(
            retry_txt,
            (width_ - retry_w) / 2,
            static_cast<int>(card_y + 106.0f),
            15,
            Color{136, 218, 242, static_cast<uint8_t>(255.0f * pulse)}
        );
    }

    EndDrawing();
}

} // namespace dino
