// The hardware layer of the motor board: wheels, look-down distance sensors and the servo serial port.
//
// Each part has its own switch and stays 0 until its pins have been checked against the board's schematic and the part has
// passed its own bench test. With a switch at 0 that part is never driven: no wheel power, no servo serial port, no sensor
// reading. With no sensor readings the reflex treats every side as an edge, so the wheels may only be enabled with the sensors.
#ifndef HARDWARE_H
#define HARDWARE_H
#include <stdint.h>

#define WHEELS_CONFIRMED 0
#define SERVO_BUS_CONFIRMED 0
#define SENSORS_CONFIRMED 0

#if WHEELS_CONFIRMED && !SENSORS_CONFIRMED
#error "The wheels need the look-down sensors: enable SENSORS_CONFIRMED first"
#endif

#define SERVO_UART_RX 18          // to be checked against the board's schematic
#define SERVO_UART_TX 19          // to be checked against the board's schematic
#define SERVO_BAUD 1000000
#define SERVO_REPLY_TIMEOUT_US 3000

// Called first in setup(): every output to its off state (motor driver disabled) before anything else starts.
void hardware_begin(void);
void hardware_wheels(void *hw, float left_mm_s, float right_mm_s);
void hardware_servo_send(void *bus, const uint8_t *bytes, int count);
int hardware_servo_receive(void *bus, uint8_t *byte);
// Calls deliver(sensor, mm) for every sensor that has a new reading since the last call. Must return within 1 ms.
void hardware_read_sensors(void (*deliver)(int sensor, uint16_t mm));
#endif
