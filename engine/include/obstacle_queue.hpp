#pragma once

#include "compat.hpp"

namespace dino {

constexpr int MAX_OBSTACLES = 5;

struct Obstacle {
    float x;
    float y;
    float width;
    float height;
    bool is_danger; // true while ahead of/overlapping the Dino; false once cleared
};

struct ObstacleQueue {
    Obstacle buffer[MAX_OBSTACLES];
    int head;  // Index of the oldest (leftmost) obstacle
    int tail;  // Index where the next new obstacle will be written
    int count; // Current number of obstacles on screen (0..MAX_OBSTACLES)
};

HOST_DEVICE FORCE_INLINE void queue_clear(ObstacleQueue* q) {
    q->head = 0;
    q->tail = 0;
    q->count = 0;
}

HOST_DEVICE FORCE_INLINE bool queue_is_empty(const ObstacleQueue* q) {
    return q->count == 0;
}

HOST_DEVICE FORCE_INLINE bool queue_is_full(const ObstacleQueue* q) {
    return q->count >= MAX_OBSTACLES;
}

HOST_DEVICE FORCE_INLINE bool queue_push(ObstacleQueue* q, const Obstacle& obs) {
    if (q->count >= MAX_OBSTACLES) {
        return false;
    }
    q->buffer[q->tail] = obs;
    q->tail = (q->tail + 1) % MAX_OBSTACLES;
    q->count++;
    return true;
}

HOST_DEVICE FORCE_INLINE void queue_pop(ObstacleQueue* q) {
    if (q->count <= 0) {
        return;
    }
    q->head = (q->head + 1) % MAX_OBSTACLES;
    q->count--;
}

HOST_DEVICE FORCE_INLINE Obstacle* queue_get(ObstacleQueue* q, int i) {
    int physical_idx = (q->head + i) % MAX_OBSTACLES;
    return &q->buffer[physical_idx];
}

HOST_DEVICE FORCE_INLINE const Obstacle* queue_get_const(const ObstacleQueue* q, int i) {
    int physical_idx = (q->head + i) % MAX_OBSTACLES;
    return &q->buffer[physical_idx];
}

HOST_DEVICE FORCE_INLINE Obstacle* queue_front(ObstacleQueue* q) {
    return &q->buffer[q->head];
}

HOST_DEVICE FORCE_INLINE Obstacle* queue_back(ObstacleQueue* q) {
    int last_idx = (q->tail + MAX_OBSTACLES - 1) % MAX_OBSTACLES;
    return &q->buffer[last_idx];
}

} // namespace dino
