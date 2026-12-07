#include "reflex.h"

void reflex_init(reflex_state *s) {
    for (int i = 0; i < REFLEX_SENSORS; i++) { s->blocked[i] = 1; s->good[i] = 0; s->seen[i] = 0; s->reading_ms[i] = 0; }
    s->commanded = 0;
    s->command_ms = 0;
}

void reflex_reading(reflex_state *s, const reflex_config *c, int sensor, uint16_t mm, uint32_t now_ms) {
    if (sensor < 0 || sensor >= REFLEX_SENSORS) return;
    s->seen[sensor] = 1;
    s->reading_ms[sensor] = now_ms;
    if (mm == REFLEX_NO_RETURN || mm > (uint32_t)c->desk_mm + c->drop_mm) {
        s->blocked[sensor] = 1;                       // one bad reading is enough to block
        s->good[sensor] = 0;
    } else if (s->blocked[sensor]) {
        if (++s->good[sensor] >= c->clear_count) s->blocked[sensor] = 0;      // several good ones to let go again
    }
}

void reflex_command(reflex_state *s, uint32_t now_ms) {
    s->commanded = 1;
    s->command_ms = now_ms;
}

uint8_t reflex_apply(reflex_state *s, const reflex_config *c, uint32_t now_ms, float *left, float *right) {
    uint8_t why = 0;
    if (!s->commanded || now_ms - s->command_ms > c->link_ms) {
        *left = 0; *right = 0;
        return REFLEX_LINK_LOST;
    }
    for (int i = 0; i < REFLEX_SENSORS; i++)                        // a silent sensor is treated as "no desk"
        if (!s->seen[i] || now_ms - s->reading_ms[i] > c->stale_ms) { s->blocked[i] = 1; s->good[i] = 0; }
    float forward = (*left + *right) / 2;              // > 0: forward
    float turn = (*right - *left) / 2;                 // > 0: to the left
    if (s->blocked[REFLEX_FRONT_LEFT]) {
        if (forward > 0) { forward = 0; why |= REFLEX_EDGE_FRONT_LEFT; }
        if (turn > 0) { turn = 0; why |= REFLEX_EDGE_FRONT_LEFT; }
    }
    if (s->blocked[REFLEX_FRONT_RIGHT]) {
        if (forward > 0) { forward = 0; why |= REFLEX_EDGE_FRONT_RIGHT; }
        if (turn < 0) { turn = 0; why |= REFLEX_EDGE_FRONT_RIGHT; }
    }
    if (s->blocked[REFLEX_REAR_LEFT]) {
        if (forward < 0) { forward = 0; why |= REFLEX_EDGE_REAR_LEFT; }
        if (turn > 0) { turn = 0; why |= REFLEX_EDGE_REAR_LEFT; }
    }
    if (s->blocked[REFLEX_REAR_RIGHT]) {
        if (forward < 0) { forward = 0; why |= REFLEX_EDGE_REAR_RIGHT; }
        if (turn < 0) { turn = 0; why |= REFLEX_EDGE_REAR_RIGHT; }
    }
    *left = forward - turn;
    *right = forward + turn;
    return why;
}
