// The motor board's program without its hardware: every 10 ms board_tick() turns the newest command from the phone into wheel
// speeds (speed cap, then the reflex) and servo goals (range clamp, then the bus). The hardware layer of the real board, or a
// test, supplies the functions in board_hardware and feeds in link bytes and sensor readings.
#ifndef BOARD_H
#define BOARD_H
#include "link.h"
#include "../reflex/reflex.h"
#include "../bus/feetech.h"

#define BOARD_SERVOS 7
#define BOARD_STATUS_EVERY_MS 100

typedef struct {
    void (*wheels)(void *hw, float left_mm_s, float right_mm_s);
    void (*to_phone)(void *hw, const uint8_t *bytes, int count);
    ft_port servo_port;
    void *hw;
} board_hardware;

typedef struct {
    reflex_config reflex_config;
    float speed_cap_mm_s;                 // no wheel is ever asked to go faster than this
    ft_servo servos[BOARD_SERVOS];
    int servo_count;
} board_config;

typedef struct {
    board_config config;
    board_hardware hardware;
    link_parser parser;
    reflex_state reflex;
    float want_left, want_right;          // newest command from the phone, mm/s
    float out_left, out_right;            // what went to the wheels at the last tick
    uint8_t reasons;                      // why the reflex changed it (bits of reflex.h)
    uint16_t sensor_mm[REFLEX_SENSORS];
    int goal[BOARD_SERVOS];
    uint8_t goal_new;
    uint16_t goal_speed;
    uint8_t servos_missing;
    uint32_t status_ms;
} board;

void board_init(board *b, const board_config *config, const board_hardware *hardware);
int board_start_servos(board *b);                                     // returns how many did not answer
void board_sensor(board *b, int sensor, uint16_t mm, uint32_t now_ms);
void board_byte(board *b, uint8_t byte, uint32_t now_ms);            // one byte from the phone
void board_tick(board *b, uint32_t now_ms);
#endif
