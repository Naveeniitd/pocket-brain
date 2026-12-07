#include <Arduino.h>
#include "hardware.h"

void hardware_begin(void) {
    // Motor driver enable pin to its off level goes here first, once the pins are known (WHEELS_CONFIRMED).
#if SERVO_BUS_CONFIRMED
    Serial2.begin(SERVO_BAUD, SERIAL_8N1, SERVO_UART_RX, SERVO_UART_TX);
#endif
}

void hardware_wheels(void *hw, float left_mm_s, float right_mm_s) {
    (void)hw;
    (void)left_mm_s;
    (void)right_mm_s;
    // Motor driver and encoder speed control: added with the confirmed pins. Until then the wheels are never powered.
}

void hardware_servo_send(void *bus, const uint8_t *bytes, int count) {
    (void)bus;
#if SERVO_BUS_CONFIRMED
    while (Serial2.available()) Serial2.read();          // drop anything left from an earlier reply
    Serial2.write(bytes, count);
    Serial2.flush();
#else
    (void)bytes;
    (void)count;
#endif
}

int hardware_servo_receive(void *bus, uint8_t *byte) {
    (void)bus;
#if SERVO_BUS_CONFIRMED
    uint32_t start = micros();
    while (micros() - start < SERVO_REPLY_TIMEOUT_US) {
        if (Serial2.available()) {
            *byte = (uint8_t)Serial2.read();
            return 1;
        }
    }
#else
    (void)byte;
#endif
    return 0;
}

void hardware_read_sensors(void (*deliver)(int sensor, uint16_t mm)) {
    (void)deliver;
    // Distance sensors: added with the confirmed pins. No reading is delivered, so the reflex blocks every direction.
}
