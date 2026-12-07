#include "feetech.h"

static uint8_t checksum(const uint8_t *from_id, int count) {
    uint8_t sum = 0;
    for (int i = 0; i < count; i++) sum += from_id[i];
    return (uint8_t)~sum;
}

int ft_packet(uint8_t *out, uint8_t id, uint8_t instruction, const uint8_t *params, int count) {
    if (count < 0 || count + 6 > FT_MAX_PACKET) return 0;
    out[0] = 0xFF; out[1] = 0xFF; out[2] = id; out[3] = (uint8_t)(count + 2); out[4] = instruction;
    for (int i = 0; i < count; i++) out[5 + i] = params[i];
    out[5 + count] = checksum(out + 2, count + 3);
    return count + 6;
}

int ft_sync_write(uint8_t *out, uint8_t address, uint8_t each, const uint8_t *ids, const uint8_t *data, int servos) {
    uint8_t params[FT_MAX_PACKET];
    int n = 0;
    if (servos < 1 || 2 + servos * (each + 1) + 6 > FT_MAX_PACKET) return 0;
    params[n++] = address; params[n++] = each;
    for (int s = 0; s < servos; s++) {
        params[n++] = ids[s];
        for (int i = 0; i < each; i++) params[n++] = data[s * each + i];
    }
    return ft_packet(out, FT_BROADCAST, FT_SYNC_WRITE, params, n);
}

int ft_sync_read(uint8_t *out, uint8_t address, uint8_t each, const uint8_t *ids, int servos) {
    uint8_t params[FT_MAX_PACKET];
    int n = 0;
    if (servos < 1 || 2 + servos + 6 > FT_MAX_PACKET) return 0;
    params[n++] = address; params[n++] = each;
    for (int s = 0; s < servos; s++) params[n++] = ids[s];
    return ft_packet(out, FT_BROADCAST, FT_SYNC_READ, params, n);
}

void ft_word(uint8_t family, uint16_t value, uint8_t *two) {
    if (family == FT_SC) { two[0] = (uint8_t)(value >> 8); two[1] = (uint8_t)value; }
    else { two[0] = (uint8_t)value; two[1] = (uint8_t)(value >> 8); }
}

uint16_t ft_unword(uint8_t family, const uint8_t *two) {
    return family == FT_SC ? (uint16_t)(two[0] << 8 | two[1]) : (uint16_t)(two[1] << 8 | two[0]);
}

uint16_t ft_signed(int value, int sign_bit) {
    uint16_t limit = (uint16_t)((1u << sign_bit) - 1);
    uint16_t size = (uint16_t)(value < 0 ? -value : value);
    if (size > limit) size = limit;
    return value < 0 ? (uint16_t)(size | 1u << sign_bit) : size;
}

int ft_unsigned(uint16_t raw, int sign_bit) {
    int size = raw & ((1u << sign_bit) - 1);
    return raw & (1u << sign_bit) ? -size : size;
}

void ft_goal(uint8_t family, int position, uint16_t speed, uint8_t *six) {
    // ST family: a negative position is its size with bit 15 set. SC family: positions are never negative.
    uint16_t raw = family == FT_ST ? ft_signed(position, 15) : (uint16_t)(position < 0 ? 0 : position);
    ft_word(family, raw, six);
    ft_word(family, 0, six + 2);
    ft_word(family, speed, six + 4);
}

static void drain(const ft_port *port) {                // throw away whatever is left of a bad reply
    uint8_t byte;
    for (int i = 0; i < FT_MAX_PACKET && port->receive(port->bus, &byte); i++) {}
}

int ft_reply(const ft_port *port, uint8_t id, uint8_t *data, int count, uint8_t *servo_error) {
    uint8_t byte, head[3], sum, got[FT_MAX_PACKET];
    int ones = 0;
    if (count < 0 || count > FT_MAX_PACKET) return FT_BAD_ARGUMENT;
    for (int looked = 0; ones < 2; looked++) {           // find FF FF
        if (looked > FT_MAX_PACKET || !port->receive(port->bus, &byte)) return FT_TIMEOUT;
        ones = byte == 0xFF ? ones + 1 : 0;
    }
    for (int i = 0; i < 3; i++)                          // ID, length, the servo's error byte
        if (!port->receive(port->bus, &head[i])) return FT_TIMEOUT;
    if (head[0] != id) { drain(port); return FT_WRONG_ID; }
    if (head[1] != count + 2) { drain(port); return FT_BAD_LENGTH; }
    sum = (uint8_t)(head[0] + head[1] + head[2]);
    for (int i = 0; i < count; i++) {
        if (!port->receive(port->bus, &got[i])) return FT_TIMEOUT;
        sum = (uint8_t)(sum + got[i]);
    }
    if (!port->receive(port->bus, &byte)) return FT_TIMEOUT;
    if (byte != (uint8_t)~sum) return FT_BAD_CHECKSUM;
    for (int i = 0; i < count; i++) data[i] = got[i];    // the caller's memory is touched only by a good reply
    if (servo_error) *servo_error = head[2];
    return FT_OK;
}

int ft_ping(const ft_port *port, uint8_t id, uint8_t *servo_error) {
    uint8_t out[FT_MAX_PACKET];
    port->send(port->bus, out, ft_packet(out, id, FT_PING, 0, 0));
    return ft_reply(port, id, 0, 0, servo_error);
}

int ft_read(const ft_port *port, uint8_t id, uint8_t address, uint8_t *data, int count) {
    uint8_t out[FT_MAX_PACKET], params[2] = {address, (uint8_t)count};
    if (id == FT_BROADCAST || count < 1 || count > 32) return FT_BAD_ARGUMENT;
    port->send(port->bus, out, ft_packet(out, id, FT_READ, params, 2));
    return ft_reply(port, id, data, count, 0);
}

int ft_write(const ft_port *port, uint8_t id, uint8_t address, const uint8_t *data, int count) {
    uint8_t out[FT_MAX_PACKET], params[33];
    if (count < 1 || count > 32) return FT_BAD_ARGUMENT;
    params[0] = address;
    for (int i = 0; i < count; i++) params[1 + i] = data[i];
    port->send(port->bus, out, ft_packet(out, id, FT_WRITE, params, count + 1));
    return id == FT_BROADCAST ? FT_OK : ft_reply(port, id, 0, 0, 0);
}

int ft_read_position(const ft_port *port, const ft_servo *servo, int *position) {
    uint8_t two[2];
    int status = ft_read(port, servo->id, FT_ADDR_POSITION, two, 2);
    if (status != FT_OK) return status;                  // no decoding of a reply that did not arrive
    uint16_t raw = ft_unword(servo->family, two);
    *position = servo->family == FT_ST ? ft_unsigned(raw, 15) : raw;
    return FT_OK;
}

int ft_clamp(const ft_servo *servo, int position) {
    return position < servo->low ? servo->low : position > servo->high ? servo->high : position;
}

int ft_start(const ft_port *port, const ft_servo *servos, int count, uint8_t *status) {
    int missing = 0;
    for (int s = 0; s < count; s++) {
        uint8_t two[2], on = 1;
        int result = ft_ping(port, servos[s].id, 0);
        uint16_t limit = servos[s].torque_limit > 1000 ? 1000 : servos[s].torque_limit;
        if (result == FT_OK && servos[s].family == FT_ST) {
            ft_word(FT_ST, limit, two);
            result = ft_write(port, servos[s].id, FT_ADDR_ST_TORQUE_LIMIT, two, 2);
        }
        if (result == FT_OK && servos[s].family == FT_SC) {
            // The SC family has no torque limit in its working memory, only "maximum torque" in the kept memory (address 16,
            // behind the write lock at 48). It is written only when it differs, to spare the kept memory.
            // NOT KNOWN from the documents: whether a new value acts before the servo is switched off and on again.
            result = ft_read(port, servos[s].id, FT_ADDR_SC_MAX_TORQUE, two, 2);
            if (result == FT_OK && ft_unword(FT_SC, two) != limit) {
                uint8_t open = 0, shut = 1;
                result = ft_write(port, servos[s].id, FT_ADDR_SC_LOCK, &open, 1);
                if (result == FT_OK) { ft_word(FT_SC, limit, two); result = ft_write(port, servos[s].id, FT_ADDR_SC_MAX_TORQUE, two, 2); }
                if (result == FT_OK) result = ft_write(port, servos[s].id, FT_ADDR_SC_LOCK, &shut, 1);
            }
        }
        if (result == FT_OK) result = ft_write(port, servos[s].id, FT_ADDR_TORQUE_ON, &on, 1);   // only after the limit is in
        if (status) status[s] = (uint8_t)result;
        if (result != FT_OK) missing++;
    }
    return missing;
}

void ft_move(const ft_port *port, const ft_servo *servos, const int *positions, uint16_t speed, int count) {
    for (int family = FT_ST; family <= FT_SC; family++) {
        uint8_t out[FT_MAX_PACKET], ids[12], data[72];
        int n = 0;
        for (int s = 0; s < count && n < 12; s++) {
            if (servos[s].family != family) continue;
            ids[n] = servos[s].id;
            ft_goal((uint8_t)family, ft_clamp(&servos[s], positions[s]), speed, data + 6 * n);
            n++;
        }
        if (n) port->send(port->bus, out, ft_sync_write(out, FT_ADDR_GOAL, 6, ids, data, n));
    }
}
