#include <cstdint>
#include <ctime>
#include <raylib.h>
#include "dino_engine.hpp"
#include "renderer.hpp"

int main() {
    dino::Renderer renderer(dino::SCREEN_WIDTH, dino::SCREEN_HEIGHT, "Dino RL - Human Play");

    dino::DinoState state{};
    uint32_t seed = static_cast<uint32_t>(std::time(nullptr));
    if (seed == 0u) seed = 1u;
    dino::reset(state, seed);

    bool is_game_over = false;

    while (!renderer.should_close()) {
        if (is_game_over) {
            if (IsKeyPressed(KEY_SPACE) || IsKeyPressed(KEY_UP)) {
                seed++;
                dino::reset(state, seed);
                is_game_over = false;
            }
        } else {
            int action = dino::ACTION_RUN;
            if (IsKeyDown(KEY_DOWN)) {
                action = dino::ACTION_DUCK;
            } else if (IsKeyDown(KEY_SPACE) || IsKeyDown(KEY_UP)) {
                action = dino::ACTION_JUMP;
            }

            // max_ticks = 0 disables truncation for endless human play
            const dino::StepResult res = dino::step(state, action, 0);
            is_game_over = res.terminated;
        }

        renderer.draw_state(state, is_game_over);
    }

    return 0;
}
