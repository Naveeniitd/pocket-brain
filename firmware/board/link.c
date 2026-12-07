#include "link.h"

uint8_t link_crc(uint8_t crc, uint8_t byte) {
    crc ^= byte;
    for (int i = 0; i < 8; i++) crc = (uint8_t)(crc & 0x80 ? (crc << 1) ^ 0x07 : crc << 1);
    return crc;
}

int link_frame(uint8_t *out, uint8_t type, const uint8_t *payload, int length) {
    uint8_t crc = 0;
    if (length < 0 || length > LINK_MAX_PAYLOAD) return 0;
    out[0] = LINK_START; out[1] = type; out[2] = (uint8_t)length;
    crc = link_crc(link_crc(crc, type), (uint8_t)length);
    for (int i = 0; i < length; i++) { out[3 + i] = payload[i]; crc = link_crc(crc, payload[i]); }
    out[3 + length] = crc;
    return length + 4;
}

void link_reset(link_parser *p) {
    p->state = 0; p->good = 0; p->bad = 0;
}

int link_byte(link_parser *p, uint8_t byte) {
    switch (p->state) {
    case 0:                                             // waiting for the start byte
        if (byte == LINK_START) p->state = 1;
        return 0;
    case 1:
        p->type = byte; p->crc = link_crc(0, byte); p->state = 2;
        return 0;
    case 2:
        if (byte > LINK_MAX_PAYLOAD) { p->bad++; p->state = 0; return 0; }
        p->length = byte; p->got = 0; p->crc = link_crc(p->crc, byte);
        p->state = byte ? 3 : 4;
        return 0;
    case 3:
        p->payload[p->got++] = byte; p->crc = link_crc(p->crc, byte);
        if (p->got == p->length) p->state = 4;
        return 0;
    default:
        p->state = 0;
        if (byte != p->crc) { p->bad++; return 0; }
        p->good++;
        return 1;
    }
}
