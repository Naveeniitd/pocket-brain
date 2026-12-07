// Mac-side runner: reads tools/action_commands.json (path in argument 1),
// prints one JSON line per command.
import Foundation

struct Item: Decodable { let set: String; let command: String; let expected: String }

if #available(macOS 26.0, *) {
    let items = try JSONDecoder().decode(
        [Item].self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1])))
    print("AVAILABILITY \(ActionChooser.availability)")
    for item in items {
        var row: [String: Any] = ["set": item.set, "command": item.command, "expected": item.expected]
        do {
            let result = try await ActionChooser.choose(item.command)
            row["action"] = result.action
            row["ms"] = result.ms
        } catch {
            row["error"] = "\(error)"
        }
        let data = try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys])
        print("ROW " + String(data: data, encoding: .utf8)!)
    }
}
