#include "board.h"

static int16_t word(const uint8_t *two) { return (int16_t)(two[0] | two[1] << 8); }
static void put(uint8_t *two, int value) { two[0] = (uint8_t)value; two[1] = (uint8_t)(value >> 8); }
static float cap(float v, float limit) { return v > limit ? limit : v < -limit ? -limit : v; }

void board_init(board *b, const board_config *config, const board_hardware *hardware) {
    b->config = *config;
    b->hardware = *hardware;
    link_reset(&b->parser);
    reflex_init(&b->reflex);
    b->want_left = b->want_right = b->out_left = b->out_right = 0;
    b->reasons = REFLEX_LINK_LOST;
    b->goal_new = 0; b->goal_speed = 0; b->servos_missing = 0; b->status_ms = 0;
    for (int i = 0; i < REFLEX_SENSORS; i++) b->sensor_mm[i] = REFLEX_NO_RETURN;
    for (int i = 0; i < BOARD_SERVOS; i++) b->goal[i] = 0;
}

int board_start_servos(board *b) {
    b->servos_missing = (uint8_t)ft_start(&b->hardware.servo_port, b->config.servos, b->config.servo_count, 0);
    return b->servos_missing;
}

void board_sensor(board *b, int sensor, uint16_t mm, uint32_t now_ms) {
    if (sensor < 0 || sensor >= REFLEX_SENSORS) return;
    b->sensor_mm[sensor] = mm;
    reflex_reading(&b->reflex, &b->config.reflex_config, sensor, mm, now_ms);
}

static void command(board *b, uint32_t now_ms) {
    const link_parser *p = &b->parser;
    switch (p->type) {
    case LINK_DRIVE:
        if (p->length != 4) return;                      // a frame of the wrong shape is not a sign of life either
        b->want_left = word(p->payload); b->want_right = word(p->payload + 2);
        break;
    case LINK_STOP:
        b->want_left = b->want_right = 0;
        break;
    case LINK_SERVOS:
        if (p->length < 2 || (p->length - 2) % 3) return;
        b->goal_speed = (uint16_t)word(p->payload);
        for (int i = 2; i < p->length; i += 3)
            if (p->payload[i] < b->config.servo_count) { b->goal[p->payload[i]] = word(p->payload + i + 1); b->goal_new = 1; }
        break;
    case LINK_ALIVE:
        break;
    case LINK_PING: {
        uint8_t frame[LINK_MAX_PAYLOAD + 4];
        b->hardware.to_phone(b->hardware.hw, frame, link_frame(frame, LINK_PONG, p->payload, p->length));
        break;
    }
    default:
        return;
    }
    reflex_command(&b->reflex, now_ms);
}

void board_byte(board *b, uint8_t byte, uint32_t now_ms) {
    if (link_byte(&b->parser, byte)) command(b, now_ms);
}

void board_tick(board *b, uint32_t now_ms) {
    float left = cap(b->want_left, b->config.speed_cap_mm_s), right = cap(b->want_right, b->config.speed_cap_mm_s);
    b->reasons = reflex_apply(&b->reflex, &b->config.reflex_config, now_ms, &left, &right);
    if (b->reasons & REFLEX_LINK_LOST) b->want_left = b->want_right = 0;      // an old command does not come back to life with the link
    b->out_left = left; b->out_right = right;
    b->hardware.wheels(b->hardware.hw, left, right);
    if (b->goal_new) {
        b->goal_new = 0;
        ft_move(&b->hardware.servo_port, b->config.servos, b->goal, b->goal_speed, b->config.servo_count);
    }
    if (now_ms - b->status_ms >= BOARD_STATUS_EVERY_MS) {
        uint8_t payload[18], frame[LINK_MAX_PAYLOAD + 4];
        b->status_ms = now_ms;
        payload[0] = b->reasons; payload[1] = b->servos_missing;
        put(payload + 2, (int)left); put(payload + 4, (int)right);
        for (int i = 0; i < REFLEX_SENSORS; i++) put(payload + 6 + 2 * i, b->sensor_mm[i]);
        put(payload + 14, (int)(b->parser.good & 0xFFFF)); put(payload + 16, (int)(b->parser.bad & 0xFFFF));
        b->hardware.to_phone(b->hardware.hw, frame, link_frame(frame, LINK_STATUS, payload, 18));
    }
}
