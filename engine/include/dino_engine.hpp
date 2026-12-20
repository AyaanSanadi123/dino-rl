#pragma once

#include <cstdint>
#include "compat.hpp"
#include "obstacle_queue.hpp"

namespace dino {

// World & Window Layout Constants (single source of truth)
constexpr int   SCREEN_WIDTH         = 800;
constexpr int   SCREEN_HEIGHT        = 450;
constexpr float GROUND_Y             = 380.0f;

// Physics Constants
constexpr float GRAVITY              = -0.85f;
constexpr float JUMP_VELOCITY        = 14.5f;
constexpr float FAST_FALL_MULTIPLIER = 2.8f;
constexpr float INITIAL_SPEED        = 7.0f;
constexpr float MAX_SPEED            = 16.0f;
constexpr float SPEED_ACCEL          = 0.002f;

// Player Geometry & Hitbox Forgiveness
constexpr float PLAYER_X             = 80.0f;
constexpr float PLAYER_W             = 40.0f;
constexpr float PLAYER_H_STAND       = 60.0f;
constexpr float PLAYER_H_DUCK        = 30.0f;
constexpr float HITBOX_PADDING       = 4.0f;

// Action & Observation Space Specification for the Actor-Critic Model
enum Action : int {
    ACTION_RUN  = 0,
    ACTION_JUMP = 1,
    ACTION_DUCK = 2
};

constexpr int NUM_ACTIONS       = 3;
constexpr int OBS_DIM           = 4 + (MAX_OBSTACLES * 4); // 24 floats
constexpr int DEFAULT_MAX_TICKS = 18000;                   // 5 min @ 60 FPS (<= 0 disables truncation)

// Single Canonical Game State
struct DinoState {
    float player_y;
    float player_vy;
    bool  is_ducking;

    float game_speed;
    int   score;
    int   ticks_alive;

    uint32_t      rng_state;
    ObstacleQueue obstacles;
};

struct StepResult {
    float reward;
    bool  terminated;
    bool  truncated;
};

// Deterministic hardware-agnostic PRNG
HOST_DEVICE FORCE_INLINE uint32_t xorshift32(uint32_t* state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

HOST_DEVICE FORCE_INLINE float rand_float(uint32_t* state) {
    return static_cast<float>(xorshift32(state) & 0xFFFFFFu) / 16777216.0f;
}

// Reset state in O(1)
HOST_DEVICE FORCE_INLINE void reset(DinoState& state, uint32_t seed) {
    state.player_y    = 0.0f;
    state.player_vy   = 0.0f;
    state.is_ducking  = false;
    state.game_speed  = INITIAL_SPEED;
    state.score       = 0;
    state.ticks_alive = 0;
    state.rng_state   = (seed == 0u) ? 123456789u : seed;
    queue_clear(&state.obstacles);
}

// Symmetric hitbox check (keeps grounded feet at y = 0 while forgiving outer edges)
HOST_DEVICE FORCE_INLINE bool check_collision(const DinoState& state) {
    const float player_h    = state.is_ducking ? PLAYER_H_DUCK : PLAYER_H_STAND;
    const float p_left      = PLAYER_X + HITBOX_PADDING;
    const float p_right     = PLAYER_X + PLAYER_W - HITBOX_PADDING;
    const float p_bottom    = state.player_y;
    const float p_top       = state.player_y + player_h - HITBOX_PADDING;

    for (int i = 0; i < state.obstacles.count; ++i) {
        const Obstacle* obs = queue_get_const(&state.obstacles, i);
        if (!obs->is_danger) continue;

        const float o_left   = obs->x + HITBOX_PADDING;
        const float o_right  = obs->x + obs->width - HITBOX_PADDING;
        const float o_bottom = obs->y + HITBOX_PADDING;
        const float o_top    = obs->y + obs->height - HITBOX_PADDING;

        const bool overlap_x = (p_left < o_right) && (p_right > o_left);
        const bool overlap_y = (p_bottom < o_top) && (p_top > o_bottom);

        if (overlap_x && overlap_y) {
            return true;
        }
    }
    return false;
}

// Advance game state by 1 tick and compute RL transition signals
HOST_DEVICE FORCE_INLINE StepResult step(DinoState& state, int action, int max_ticks = DEFAULT_MAX_TICKS) {
    const int  prev_score   = state.score;
    const bool was_grounded = (state.player_y == 0.0f);

    state.ticks_alive++;

    // 1. Process discrete action
    state.is_ducking = (action == ACTION_DUCK && was_grounded);
    if (action == ACTION_JUMP && was_grounded) {
        state.player_vy = JUMP_VELOCITY;
    }

    // 2. Integrate vertical player physics (ducking airborne triggers fast-fall)
    const float grav_mult = (action == ACTION_DUCK && state.player_y > 0.0f)
                            ? FAST_FALL_MULTIPLIER
                            : 1.0f;
    state.player_y  += state.player_vy;
    state.player_vy += GRAVITY * grav_mult;

    if (state.player_y <= 0.0f) {
        state.player_y  = 0.0f;
        state.player_vy = 0.0f;
    }

    // 3. Move obstacles & score cleared threats
    for (int i = 0; i < state.obstacles.count; ++i) {
        Obstacle* obs = queue_get(&state.obstacles, i);
        obs->x -= state.game_speed;

        if (obs->is_danger && (obs->x + obs->width < PLAYER_X)) {
            obs->is_danger = false;
            state.score += 100;
        }
    }

    // 4. Despawn oldest off-screen obstacle in O(1)
    if (!queue_is_empty(&state.obstacles)) {
        const Obstacle* oldest = queue_front(&state.obstacles);
        if (oldest->x + oldest->width < 0.0f) {
            queue_pop(&state.obstacles);
        }
    }

    // 5. Speed ramp & procedural obstacle spawning
    if (state.game_speed < MAX_SPEED) {
        state.game_speed += SPEED_ACCEL;
        if (state.game_speed > MAX_SPEED) {
            state.game_speed = MAX_SPEED;
        }
    }

    const float min_gap = 200.0f + (state.game_speed * 12.0f);
    if (!queue_is_full(&state.obstacles)) {
        const float furthest_x = queue_is_empty(&state.obstacles)
                                 ? 0.0f
                                 : queue_back(&state.obstacles)->x;

        if (furthest_x < static_cast<float>(SCREEN_WIDTH) - min_gap) {
            Obstacle next_obs{};
            next_obs.x         = static_cast<float>(SCREEN_WIDTH) + rand_float(&state.rng_state) * 200.0f;
            next_obs.is_danger = true;

            const float r = rand_float(&state.rng_state);
            if (r < 0.25f) {
                // Small ground cactus
                next_obs.y      = 0.0f;
                next_obs.width  = 25.0f;
                next_obs.height = 45.0f;
            } else if (r < 0.50f) {
                // Large ground cactus cluster
                next_obs.y      = 0.0f;
                next_obs.width  = 50.0f;
                next_obs.height = 60.0f;
            } else if (r < 0.75f) {
                // High-altitude pterodactyl (walkable upright)
                next_obs.y      = 65.0f;
                next_obs.width  = 45.0f;
                next_obs.height = 25.0f;
            } else {
                // Mid-altitude pterodactyl (requires ducking)
                next_obs.y      = 35.0f;
                next_obs.width  = 45.0f;
                next_obs.height = 30.0f;
            }

            queue_push(&state.obstacles, next_obs);
        }
    }

    // 6. Terminal & truncation evaluation + shaped RL reward
    StepResult result{};
    result.terminated = check_collision(state);
    result.truncated  = (!result.terminated) && (max_ticks > 0) && (state.ticks_alive >= max_ticks);

    if (result.terminated) {
        result.reward = -1.0f;
    } else {
        result.reward = 0.01f; // Base survival reward per frame

        if (state.score > prev_score) {
            result.reward += 1.0f; // Obstacle cleared bonus
        }
        if (action == ACTION_JUMP && was_grounded) {
            result.reward -= 0.02f; // Anti-jump-spam tax
        }
        if (state.is_ducking) {
            result.reward -= 0.003f; // Micro-tax discouraging permanent ducking
        }
    }

    return result;
}

// Build the normalized 24-float observation vector directly from DinoState
HOST_DEVICE FORCE_INLINE void extract_obs(const DinoState& state, float* out_obs) {
    // 1. Player features (4 floats)
    out_obs[0] = state.player_y / 150.0f;
    out_obs[1] = state.player_vy / 15.0f;
    out_obs[2] = state.is_ducking ? 1.0f : 0.0f;
    out_obs[3] = (state.game_speed - INITIAL_SPEED) / (MAX_SPEED - INITIAL_SPEED);

    // 2. Up to MAX_OBSTACLES active threats in FIFO order (20 floats)
    int slot = 0;
    for (int i = 0; i < state.obstacles.count && slot < MAX_OBSTACLES; ++i) {
        const Obstacle* obs = queue_get_const(&state.obstacles, i);
        if (!obs->is_danger) continue;

        const int base    = 4 + slot * 4;
        out_obs[base + 0] = (obs->x - PLAYER_X) / static_cast<float>(SCREEN_WIDTH);
        out_obs[base + 1] = obs->y / 100.0f;
        out_obs[base + 2] = obs->width / 60.0f;
        out_obs[base + 3] = obs->height / 60.0f;
        slot++;
    }

    // Pad unused threat slots as far-away empty entries
    for (; slot < MAX_OBSTACLES; ++slot) {
        const int base    = 4 + slot * 4;
        out_obs[base + 0] = 1.5f;
        out_obs[base + 1] = 0.0f;
        out_obs[base + 2] = 0.0f;
        out_obs[base + 3] = 0.0f;
    }
}

} // namespace dino
