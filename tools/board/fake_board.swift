// A stand-in for the motor board's radio, on the Mac: a Bluetooth LE peripheral with the board's service that passes every
// byte on. Bytes written by the phone go to UDP 127.0.0.1:47001; bytes arriving on UDP 47002 are sent to the phone as
// notifications. The board's program itself runs behind it (sim/test_board.py radio). Built and started by tools/board/fake_board.sh.
import CoreBluetooth
import Foundation

final class FakeBoard: NSObject, CBPeripheralManagerDelegate {
    let service = CBUUID(string: BoardFrame.service)
    lazy var command = CBMutableCharacteristic(type: CBUUID(string: BoardFrame.command), properties: [.writeWithoutResponse, .write], value: nil, permissions: [.writeable])
    lazy var status = CBMutableCharacteristic(type: CBUUID(string: BoardFrame.statusCharacteristic), properties: [.notify], value: nil, permissions: [.readable])
    var manager: CBPeripheralManager!
    let out = socket(AF_INET, SOCK_DGRAM, 0), inn = socket(AF_INET, SOCK_DGRAM, 0)
    var to = sockaddr_in()
    var source: DispatchSourceRead?
    var writes = 0, bytesIn = 0, notified = 0, notifyFull = 0, subscribers = 0
    let log: FileHandle

    init(logPath: String) {
        FileManager.default.createFile(atPath: logPath, contents: nil)
        log = FileHandle(forWritingAtPath: logPath)!
        super.init()
        to.sin_family = sa_family_t(AF_INET); to.sin_port = in_port_t(47001).bigEndian; to.sin_addr.s_addr = inet_addr("127.0.0.1")
        var me = sockaddr_in()
        me.sin_family = sa_family_t(AF_INET); me.sin_port = in_port_t(47002).bigEndian; me.sin_addr.s_addr = inet_addr("127.0.0.1")
        let bound = withUnsafePointer(to: &me) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(inn, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) } }
        say("start udp_bind \(bound)")
        let s = DispatchSource.makeReadSource(fileDescriptor: inn, queue: .main)
        s.setEventHandler { [weak self] in self?.fromBoard() }
        s.resume()
        source = s
        manager = CBPeripheralManager(delegate: self, queue: .main)
        Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            guard let self else { return }
            self.say("count writes \(self.writes) bytes_in \(self.bytesIn) notified \(self.notified) notify_queue_full \(self.notifyFull) subscribers \(self.subscribers)")
        }
    }

    func say(_ text: String) {
        log.write("\(String(format: "%.3f", Date().timeIntervalSince1970)) \(text)\n".data(using: .utf8)!)
    }

    func fromBoard() {
        var buffer = [UInt8](repeating: 0, count: 256)
        let n = recv(inn, &buffer, 256, 0)
        guard n > 0, subscribers > 0 else { return }
        if manager.updateValue(Data(buffer[0..<n]), for: status, onSubscribedCentrals: nil) { notified += 1 } else { notifyFull += 1 }   // a full queue drops the frame: status frames repeat
    }

    func peripheralManagerDidUpdateState(_ peripheral: CBPeripheralManager) {
        say("bluetooth_state \(peripheral.state.rawValue)")          // 5 = on, 3 = not allowed, 4 = off
        guard peripheral.state == .poweredOn else { return }
        let s = CBMutableService(type: service, primary: true)
        s.characteristics = [command, status]
        peripheral.add(s)
    }

    func peripheralManager(_ peripheral: CBPeripheralManager, didAdd service: CBService, error: Error?) {
        say("service_added error \(String(describing: error))")
        peripheral.startAdvertising([CBAdvertisementDataServiceUUIDsKey: [self.service], CBAdvertisementDataLocalNameKey: "PocketBrain"])
    }

    func peripheralManagerDidStartAdvertising(_ peripheral: CBPeripheralManager, error: Error?) {
        say("advertising error \(String(describing: error))")
    }

    func peripheralManager(_ peripheral: CBPeripheralManager, central: CBCentral, didSubscribeTo characteristic: CBCharacteristic) {
        subscribers += 1
        say("subscribed max_update \(central.maximumUpdateValueLength)")
    }

    func peripheralManager(_ peripheral: CBPeripheralManager, central: CBCentral, didUnsubscribeFrom characteristic: CBCharacteristic) {
        subscribers = max(0, subscribers - 1)
        say("unsubscribed")
    }

    func peripheralManager(_ peripheral: CBPeripheralManager, didReceiveWrite requests: [CBATTRequest]) {
        for request in requests {
            guard let value = request.value else { continue }
            writes += 1; bytesIn += value.count
            let bytes = [UInt8](value)
            _ = withUnsafePointer(to: &to) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { sendto(out, bytes, bytes.count, 0, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) } }
        }
        if let first = requests.first { peripheral.respond(to: first, withResult: .success) }
    }
}

@main
struct Main {
    static func main() {
        let path = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : NSTemporaryDirectory() + "fake_board.log"
        let board = FakeBoard(logPath: path)
        withExtendedLifetime(board) { RunLoop.main.run() }
    }
}
