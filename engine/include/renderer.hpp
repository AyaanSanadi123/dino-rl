#pragma once

#include <string>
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
    int width_;
    int height_;

    Texture2D tex_dino_run1_{};
    Texture2D tex_dino_run2_{};
    Texture2D tex_dino_duck1_{};
    Texture2D tex_dino_duck2_{};
    Texture2D tex_cactus_small_{};
    Texture2D tex_cactus_large_{};
    Texture2D tex_bird1_{};
    Texture2D tex_bird2_{};
};

} // namespace dino
