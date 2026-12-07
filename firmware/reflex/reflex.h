// Reflex layer of the robot's body: runs on the ESP32, needs no phone, no Mac and no model.
// Plain C with no hardware calls, so the same file is compiled for the ESP32 and for the simulator test
// (sim/test_reflex.py loads it on the Mac). The board's own code only has to:
//   - call reflex_reading() whenever a look-down distance sensor delivers a value,
//   - call reflex_command() whenever a wheel command arrives from the phone,
//   - call reflex_apply() just before it sets the wheel speeds (every 10 ms).
// Rules (one rear sensor in the middle is not enough: a sensor behind each wheel is needed, see sim/test_reflex.py):
//   no desk under the front-left sensor  -> no forward motion, no turn to the left
//   no desk under the front-right sensor -> no forward motion, no turn to the right
//   no desk under the rear-left sensor   -> no backward motion, no turn to the left  (that turn drives the left wheel backward)
//   no desk under the rear-right sensor  -> no backward motion, no turn to the right
//   a sensor without a fresh reading counts as "no desk" (a broken or unplugged sensor must not let the robot fall)
//   no command from the phone for link_ms -> wheels stop
#ifndef REFLEX_H
#define REFLEX_H
#include <stdint.h>

#define REFLEX_FRONT_LEFT 0
#define REFLEX_FRONT_RIGHT 1
#define REFLEX_REAR_LEFT 2
#define REFLEX_REAR_RIGHT 3
#define REFLEX_SENSORS 4
#define REFLEX_NO_RETURN 0xFFFF        // the sensor saw nothing in its range

// reasons returned by reflex_apply (bits)
#define REFLEX_EDGE_FRONT_LEFT 1
#define REFLEX_EDGE_FRONT_RIGHT 2
#define REFLEX_EDGE_REAR_LEFT 4
#define REFLEX_EDGE_REAR_RIGHT 8
#define REFLEX_LINK_LOST 16

typedef struct {
    uint16_t desk_mm;       // what a sensor reads when the desk is under it (its mounting height)
    uint16_t drop_mm;       // this much more than desk_mm means: the desk has ended
    uint16_t stale_ms;      // a reading older than this is not trusted
    uint16_t link_ms;       // no command for this long: stop
    uint8_t clear_count;    // this many good readings in a row end a block
} reflex_config;

typedef struct {
    uint8_t blocked[REFLEX_SENSORS];
    uint8_t good[REFLEX_SENSORS];
    uint8_t seen[REFLEX_SENSORS];
    uint32_t reading_ms[REFLEX_SENSORS];
    uint8_t commanded;
    uint32_t command_ms;
} reflex_state;

void reflex_init(reflex_state *s);
void reflex_reading(reflex_state *s, const reflex_config *c, int sensor, uint16_t mm, uint32_t now_ms);
void reflex_command(reflex_state *s, uint32_t now_ms);
// left, right: wanted wheel speeds (same unit both, forward positive); changed in place. Returns the reasons (0 = nothing blocked).
uint8_t reflex_apply(reflex_state *s, const reflex_config *c, uint32_t now_ms, float *left, float *right);
#endif
