// The byte link between the phone and the motor board (carried by Bluetooth later; the format does not depend on the radio).
// Frame: A5, type, length, payload (0-32 bytes), check byte (CRC-8, polynomial 0x07, over type, length and payload).
// Numbers are 16 bit, low byte first. A damaged frame is dropped and counted, never acted on.
#ifndef LINK_H
#define LINK_H
#include <stdint.h>

#define LINK_START 0xA5
#define LINK_MAX_PAYLOAD 32
enum {
    LINK_DRIVE = 0x01,      // phone -> board: int16 left, int16 right, in mm/s at the wheel rim (forward positive)
    LINK_SERVOS = 0x02,     // phone -> board: uint16 speed, then up to 10 x (uint8 servo index, int16 position in steps)
    LINK_STOP = 0x03,       // phone -> board: wheels to zero now
    LINK_ALIVE = 0x04,      // phone -> board: nothing new, I am still here
    LINK_STATUS = 0x81      // board -> phone: see board.c
};

typedef struct {
    uint8_t state, type, length, got, crc;
    uint8_t payload[LINK_MAX_PAYLOAD];
    uint32_t good, bad;     // frames accepted, frames dropped (bad check byte or bad length)
} link_parser;

uint8_t link_crc(uint8_t crc, uint8_t byte);
int link_frame(uint8_t *out, uint8_t type, const uint8_t *payload, int length);      // returns the number of bytes written
void link_reset(link_parser *p);
int link_byte(link_parser *p, uint8_t byte);       // 1 = a whole good frame is now in p->type, p->length, p->payload
#endif
