#pragma once

#include <raylib.h>
#include "dino_engine.hpp"

namespace dino {

class Renderer {
public:
    Renderer(
        int width = SCREEN_WIDTH,
        int height = SCREEN_HEIGHT,
        const char* title = "Dino RL",
        const char* assets_dir = nullptr
    );
    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    bool should_close() const;
    void draw_state(const DinoState& state, bool is_game_over, const char* hud_extra = nullptr) const;

private:
    struct DustParticle {
        float x;
        float y;
        float vx;
        float vy;
        float size;
        int   life;
        int   max_life;
        bool  active;
    };

    static constexpr int MAX_PARTICLES = 64;

    void spawn_dust(float x, float y, float vx, float vy, float size, int life) const;
    void update_visual_fx(const DinoState& state, bool is_game_over) const;

    int width_;
    int height_;

    // Sprite textures (nearest-neighbor pixel crisp)
    Texture2D tex_dino_run1_{};
    Texture2D tex_dino_run2_{};
    Texture2D tex_dino_jump_{};
    Texture2D tex_dino_hurt_{};
    Texture2D tex_dino_duck1_{};
    Texture2D tex_dino_duck2_{};
    Texture2D tex_cactus_small_{};
    Texture2D tex_cactus_large_{};
    Texture2D tex_bird1_{};
    Texture2D tex_bird2_{};

    // Purely cosmetic renderer-local state (never touches DinoState or physics)
    mutable int          high_score_      = 0;
    mutable bool         new_high_record_ = false;
    mutable float        scroll_px_       = 0.0f;
    mutable float        cloud_px_        = 0.0f;
    mutable float        prev_player_y_   = 0.0f;
    mutable int          prev_ticks_      = -1;
    mutable int          prev_score_      = 0;
    mutable bool         prev_game_over_  = false;
    mutable float        squash_x_        = 1.0f;
    mutable float        squash_y_        = 1.0f;
    mutable int          shake_timer_     = 0;
    mutable int          flash_timer_     = 0;
    mutable int          milestone_timer_ = 0;
    mutable int          milestone_score_ = 0;
    mutable uint32_t     fx_rng_          = 0xA53C9E17u;
    mutable DustParticle particles_[MAX_PARTICLES]{};
};

} // namespace dino
