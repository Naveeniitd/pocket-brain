// Feetech serial-bus servos (ST3215 and SCS0009 families) for the robot's board. Plain C, no hardware calls:
// the board supplies two functions (send bytes, receive one byte or time out), the tests supply a fake bus.
// Protocol sources: the maker's library (github.com/ftservo/FTServo_Arduino) and docs.waveshare.com/Servo_Communication_Protocol.
// Tested by firmware/bus/test_bus.py.
#ifndef FEETECH_H
#define FEETECH_H
#include <stdint.h>

#define FT_BROADCAST 0xFE
enum { FT_PING = 0x01, FT_READ = 0x02, FT_WRITE = 0x03, FT_REG_WRITE = 0x04, FT_ACTION = 0x05, FT_SYNC_READ = 0x82, FT_SYNC_WRITE = 0x83 };
// what a transaction returns; anything but FT_OK means: no value was delivered
enum { FT_OK = 0, FT_TIMEOUT = 1, FT_BAD_CHECKSUM = 2, FT_WRONG_ID = 3, FT_BAD_LENGTH = 4, FT_BAD_ARGUMENT = 5 };
// the two families differ in byte order: ST (magnetic encoder) low byte first, SC high byte first
enum { FT_ST = 0, FT_SC = 1 };
// addresses that are the same in both families (maker's SMS_STS.h and SCSCL.h)
enum { FT_ADDR_ID = 5, FT_ADDR_TORQUE_ON = 40, FT_ADDR_GOAL = 42, FT_ADDR_POSITION = 56, FT_ADDR_SPEED = 58, FT_ADDR_LOAD = 60,
       FT_ADDR_VOLTAGE = 62, FT_ADDR_TEMPERATURE = 63, FT_ADDR_MOVING = 66, FT_ADDR_CURRENT = 69 };
#define FT_ADDR_ST_TORQUE_LIMIT 48      // ST family only (0-1000 = 0-100 %)
#define FT_ADDR_SC_MAX_TORQUE 16        // SC family: kept memory, 0-1000, behind the write lock
#define FT_ADDR_SC_LOCK 48              // SC family: 0 opens the kept memory for writing, 1 shuts it
#define FT_MAX_PACKET 96

typedef struct {
    void (*send)(void *bus, const uint8_t *bytes, int count);
    int (*receive)(void *bus, uint8_t *byte);      // 1 = one byte delivered, 0 = timed out
    void *bus;
} ft_port;

typedef struct {
    uint8_t id;
    uint8_t family;          // FT_ST or FT_SC
    int16_t low, high;       // allowed goal range in steps; a goal outside is pulled to the nearest end
    uint16_t torque_limit;   // 0-1000; written before torque is switched on (ST family; see ft_start)
} ft_servo;

// ---- packets (return the number of bytes written to out) ----
int ft_packet(uint8_t *out, uint8_t id, uint8_t instruction, const uint8_t *params, int count);
int ft_sync_write(uint8_t *out, uint8_t address, uint8_t each, const uint8_t *ids, const uint8_t *data, int servos);
int ft_sync_read(uint8_t *out, uint8_t address, uint8_t each, const uint8_t *ids, int servos);
void ft_word(uint8_t family, uint16_t value, uint8_t *two);
uint16_t ft_unword(uint8_t family, const uint8_t *two);
uint16_t ft_signed(int value, int sign_bit);            // magnitude plus a direction bit, as the servos want it
int ft_unsigned(uint16_t raw, int sign_bit);
// position, time 0, speed: the 6 bytes that go to FT_ADDR_GOAL
void ft_goal(uint8_t family, int position, uint16_t speed, uint8_t *six);

// ---- transactions ----
int ft_reply(const ft_port *port, uint8_t id, uint8_t *data, int count, uint8_t *servo_error);
int ft_ping(const ft_port *port, uint8_t id, uint8_t *servo_error);
int ft_read(const ft_port *port, uint8_t id, uint8_t address, uint8_t *data, int count);
int ft_write(const ft_port *port, uint8_t id, uint8_t address, const uint8_t *data, int count);
int ft_read_position(const ft_port *port, const ft_servo *servo, int *position);

// ---- the robot's use of them ----
int ft_clamp(const ft_servo *servo, int position);
// Every servo: is it there, torque limit (ST family), then torque on. Returns the number of servos that did not answer correctly.
int ft_start(const ft_port *port, const ft_servo *servos, int count, uint8_t *status);
// One sync write per family with the goals of all given servos, each pulled into its allowed range first.
void ft_move(const ft_port *port, const ft_servo *servos, const int *positions, uint16_t speed, int count);
#endif
