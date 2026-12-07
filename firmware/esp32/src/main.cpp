// The motor board's program: Bluetooth LE carries the command link (firmware/board/link.h) between the phone and the board loop
// (firmware/board/board.c), which runs every 10 ms. The board loop, the reflex and the servo bus are the same C files that the
// laptop tests run; this file adds only the radio, the timing and a watchdog.
//
// The phone writes frames (without response) to the command characteristic; the board sends its frames as notifications of the
// status characteristic. Bytes arrive in the Bluetooth task and are passed through a queue, so the board loop only ever runs in
// one task. Wheels stop on their own when frames stop coming (link_ms in the reflex), whatever the radio reports.
#include <Arduino.h>
#include <NimBLEDevice.h>
#include <esp_task_wdt.h>
extern "C" {
#include "../../board/board.h"
}
#include "hardware.h"

static const uint32_t TICK_MS = 10;
static const uint16_t PREFERRED_MTU = 185;     // only a wish: the phone decides the MTU in its exchange
static const int QUEUE_BYTES = 512;
static const uint32_t REPORT_MS = 1000;
static const uint32_t WATCHDOG_MS = 100;       // loop() stuck this long -> reset (hardware_begin puts the outputs off first)

static board brain;
static QueueHandle_t incoming;
static NimBLEServer *server = nullptr;
static NimBLECharacteristic *status_characteristic = nullptr;
// Written by the Bluetooth task, read by loop(); single aligned 32-bit words.
static volatile uint32_t dropped_bytes = 0;
static volatile uint32_t link_changes = 0;     // counts connects and disconnects
static volatile bool connected = false;
static volatile uint16_t subscriber = BLE_HS_CONN_HANDLE_NONE;
// loop() only.
static uint32_t frames_held = 0;               // board frames not sent: nobody subscribed, or the MTU too small for them

static void to_phone(void *hw, const uint8_t *bytes, int count) {
    (void)hw;
    uint16_t handle = subscriber;
    // A notification longer than MTU - 3 is cut short without an error, which would also spoil the next frame on the phone.
    if (handle == BLE_HS_CONN_HANDLE_NONE || server->getPeerMTU(handle) < count + 3) {
        frames_held++;
        return;
    }
    status_characteristic->notify(bytes, (size_t)count, handle);
}

class CommandCallbacks : public NimBLECharacteristicCallbacks {
    void onWrite(NimBLECharacteristic *characteristic, NimBLEConnInfo &info) override {
        (void)info;
        NimBLEAttValue value = characteristic->getValue();
        for (size_t i = 0; i < value.length(); i++) {
            uint8_t byte = value.data()[i];
            if (xQueueSend(incoming, &byte, 0) != pdTRUE) dropped_bytes = dropped_bytes + 1;
        }
    }
};

class StatusCallbacks : public NimBLECharacteristicCallbacks {
    void onSubscribe(NimBLECharacteristic *characteristic, NimBLEConnInfo &info, uint16_t value) override {
        (void)characteristic;
        subscriber = (value & 1) ? info.getConnHandle() : BLE_HS_CONN_HANDLE_NONE;
    }
};

class ServerCallbacks : public NimBLEServerCallbacks {
    void onConnect(NimBLEServer *s, NimBLEConnInfo &info) override {
        (void)s;
        (void)info;
        connected = true;
        link_changes = link_changes + 1;
    }
    void onDisconnect(NimBLEServer *s, NimBLEConnInfo &info, int reason) override {
        (void)s;
        (void)reason;
        if (subscriber == info.getConnHandle()) subscriber = BLE_HS_CONN_HANDLE_NONE;
        connected = false;
        link_changes = link_changes + 1;
    }
};

static void deliver_sensor(int sensor, uint16_t mm) { board_sensor(&brain, sensor, mm, millis()); }

static void start_radio(void) {
    NimBLEDevice::init("PBrain");                      // short: flags + 128-bit service UUID + name must fit 31 bytes
    NimBLEDevice::setMTU(PREFERRED_MTU);
    server = NimBLEDevice::createServer();
    server->setCallbacks(new ServerCallbacks());
    server->advertiseOnDisconnect(true);
    NimBLEService *service = server->createService(LINK_BLE_SERVICE);
    NimBLECharacteristic *command = service->createCharacteristic(LINK_BLE_COMMAND, NIMBLE_PROPERTY::WRITE_NR);
    command->setCallbacks(new CommandCallbacks());
    status_characteristic = service->createCharacteristic(LINK_BLE_STATUS, NIMBLE_PROPERTY::NOTIFY);
    status_characteristic->setCallbacks(new StatusCallbacks());
    NimBLEAdvertising *advertising = NimBLEDevice::getAdvertising();
    advertising->addServiceUUID(LINK_BLE_SERVICE);     // the phone scans for this service
    advertising->setName("PBrain");
    advertising->start();
}

static void start_watchdog(void) {
    esp_task_wdt_config_t config = {};
    config.timeout_ms = WATCHDOG_MS;
    config.idle_core_mask = 0;
    config.trigger_panic = true;                       // a panic resets the chip
    if (esp_task_wdt_reconfigure(&config) != ESP_OK) esp_task_wdt_init(&config);
    esp_task_wdt_add(NULL);                            // this task: loop()
}

void setup() {
    hardware_begin();                                  // first: every output to its off state
    Serial.begin(115200);
    incoming = xQueueCreate(QUEUE_BYTES, 1);

    board_config config = {};
    config.reflex_config = (reflex_config){20, 15, 100, 200, 3};   // desk_mm, drop_mm, stale_ms, link_ms, clear_count
    config.speed_cap_mm_s = 260.0f;
    config.servo_count = 0;                    // servo ids and joint ranges are added with the arm; none are driven until then
    board_hardware hardware = {};
    hardware.wheels = hardware_wheels;
    hardware.to_phone = to_phone;
    hardware.servo_port = (ft_port){hardware_servo_send, hardware_servo_receive, nullptr};
    board_init(&brain, &config, &hardware);
    board_start_servos(&brain);

    start_radio();
    Serial.printf("{\"event\":\"board_start\",\"wheels\":%d,\"servo_bus\":%d,\"sensors\":%d}\n", WHEELS_CONFIRMED,
                  SERVO_BUS_CONFIRMED, SENSORS_CONFIRMED);
    start_watchdog();
}

void loop() {
    static uint32_t next_tick = 0, next_report = 0, seen_changes = 0;
    esp_task_wdt_reset();
    uint32_t changes = link_changes;
    if (changes != seen_changes) {                     // new or lost connection: no half frame carries over
        seen_changes = changes;
        xQueueReset(incoming);
        brain.parser.state = 0;
    }
    uint32_t now = millis();
    uint8_t byte;
    while (xQueueReceive(incoming, &byte, 0) == pdTRUE) board_byte(&brain, byte, now);
    hardware_read_sensors(deliver_sensor);
    if ((int32_t)(now - next_tick) >= 0) {
        board_tick(&brain, now);
        next_tick = now + TICK_MS;
    }
    if ((int32_t)(now - next_report) >= 0) {
        uint16_t handle = subscriber;
        Serial.printf("{\"event\":\"board\",\"connected\":%d,\"mtu\":%u,\"good\":%lu,\"bad\":%lu,\"dropped\":%lu,\"held\":%lu,"
                      "\"left\":%.0f,\"right\":%.0f,\"reasons\":%u}\n",
                      connected ? 1 : 0, handle == BLE_HS_CONN_HANDLE_NONE ? 0 : server->getPeerMTU(handle),
                      (unsigned long)brain.parser.good, (unsigned long)brain.parser.bad, (unsigned long)dropped_bytes,
                      (unsigned long)frames_held, brain.out_left, brain.out_right, brain.reasons);
        next_report = now + REPORT_MS;
    }
    delay(1);
}
