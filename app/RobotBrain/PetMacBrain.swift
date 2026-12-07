// A bigger brain on the Mac. The phone sends the conversation over the local network to
// tools/pet/brain_server.py on the Mac; a large language model there answers; the answer
// streams back. No internet. If the Mac cannot be reached, the pet uses the phone's own model.
//
// BRAIN_PET_MAC=http://<mac name>.local:8765 and BRAIN_PET_MAC_TOKEN=<secret> switch it on
// (tools/pet/run_mac_brain.sh sets both). They are remembered on the phone, so later starts
// without the cable still find the Mac. BRAIN_PET_MAC=off forgets them.

import Foundation

struct MacBrainAnswer {
    var say = "", feeling = "neutral", job = "chat", target = ""
    var firstMs = 0        // phone: request sent -> first piece back
    var totalMs = 0        // phone: request sent -> whole answer
    var macMs = 0          // Mac: its own time for the whole answer
    var feelingMs = 0      // phone: request sent -> the feeling is known
    var sentenceMs = 0     // phone: request sent -> the first whole sentence is known
    var raw = ""           // the answer exactly as the model wrote it (kept for the conversation history)
}

/// Reads an answer that is still being written: {"feeling":"happy","job":"chat","target":"","say":"Hello th
enum HalfAnswer {
    static func feeling(_ raw: String) -> String? {
        guard let r = raw.range(of: #""feeling"\s*:\s*"([a-z_]+)""#, options: .regularExpression) else { return nil }
        return raw[r].split(separator: "\"").last.map(String.init)
    }

    /// The words of `say` so far, and whether its closing quote has arrived.
    static func say(_ raw: String) -> (text: String, closed: Bool) {
        guard let r = raw.range(of: #""say"\s*:\s*""#, options: .regularExpression) else { return ("", false) }
        var out = "", escaped = false
        for ch in raw[r.upperBound...] {
            if escaped {
                out.append(ch == "n" ? " " : ch)
                escaped = false
            } else if ch == "\\" {
                escaped = true
            } else if ch == "\"" {
                return (out, true)
            } else {
                out.append(ch)
            }
        }
        return (out, false)
    }

    /// How many characters of `text` form whole sentences (end mark followed by a space, or everything if closed).
    static func wholeSentences(_ text: String, closed: Bool) -> Int {
        if closed { return text.count }
        let chars = Array(text)
        var end = 0
        for i in chars.indices.dropLast() where ".!?।".contains(chars[i]) && chars[i + 1] == " " { end = i + 1 }   // । = Hindi full stop
        return end
    }
}

@MainActor
final class PetMacBrain {
    private let base: URL
    private let token: String
    private let session: URLSession
    /// The conversation so far, as the Mac model wants it.
    private var turns: [[String: String]] = []
    /// How old exchanges are dropped (experiments E7, E8). The Mac remembers the text it has already read; if the START of the
    /// text changes, it must read everything again (about 1.3 s). "sliding" (the old way, BRAIN_PET_HISTORY=sliding) sends the
    /// last 12 exchanges, so from the 13th on the start changes on every turn. "blocks" (default) sends everything, cuts to the
    /// last 12 exchanges only when 24 are reached, and then lets the Mac read the new text at once, while the pet is speaking.
    private let sliding = BrainLog.setting("BRAIN_PET_HISTORY") == "sliding"
    /// The standing text (who the pet is + its memories + the hour) as the Mac last read it (experiment E9). It ends with the
    /// memories, so a fact stored mid-talk would change it and make the Mac read everything again (2-5 s). It is therefore kept
    /// FIXED during a talk and renewed only at a history cut (everything is read again then anyway) or after 5 minutes without a
    /// turn. Facts said in this talk are in the history itself. `newest` is the latest text the pet wanted to send.
    private var lastInstructions = ""
    private var newest = ""
    private var lastTurnAt = Date.distantPast
    private var warming: Task<Void, Never>?        // the read-ahead after a cut; the next question waits for it (never races it)

    /// nil when no Mac was ever set up.
    init?() {
        let defaults = UserDefaults.standard
        if let given = BrainLog.setting("BRAIN_PET_MAC") {
            defaults.set(given == "off" ? nil : given, forKey: "petMacURL")
            if let token = BrainLog.setting("BRAIN_PET_MAC_TOKEN") { defaults.set(token, forKey: "petMacToken") }
        }
        guard let text = defaults.string(forKey: "petMacURL"), let url = URL(string: text),
              let token = defaults.string(forKey: "petMacToken") else { return nil }
        base = url
        self.token = token
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 4           // a silent Mac must not freeze the pet
        config.waitsForConnectivity = false
        session = URLSession(configuration: config)
    }

    private func request(_ path: String) -> URLRequest {
        var r = URLRequest(url: base.appendingPathComponent(path))
        r.setValue(token, forHTTPHeaderField: "X-Pet-Token")
        return r
    }

    /// Is the Mac there? Returns the round trip in ms (no model work), or nil.
    func ping() async -> Int? {
        let start = Date()
        var r = request("ping")
        r.timeoutInterval = 2
        guard let (_, response) = try? await session.data(for: r),
              (response as? HTTPURLResponse)?.statusCode == 200 else { return nil }
        return Int(Date().timeIntervalSince(start) * 1000)
    }

    /// Ask the Mac's model where a thing is in a picture. Returns its answer as written:
    /// [{"point": [y, x], "label": "pen"}] with y and x from 0 to 1000 (the format this model family was trained on).
    func point(at query: String, jpeg: Data) async throws -> (text: String, ms: Int, macMs: Int) {
        let start = Date()
        var r = request("point")
        r.httpMethod = "POST"
        r.setValue("application/json", forHTTPHeaderField: "Content-Type")
        r.httpBody = try JSONSerialization.data(withJSONObject: ["query": query, "picture": jpeg.base64EncodedString()])
        let config = URLSessionConfiguration.ephemeral       // looking takes seconds: its own, longer wait
        config.timeoutIntervalForRequest = 60
        let (data, response) = try await URLSession(configuration: config).data(for: r)
        guard (response as? HTTPURLResponse)?.statusCode == 200,
              let any = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let text = any["text"] as? String else { throw URLError(.badServerResponse) }
        return (text, Int(Date().timeIntervalSince(start) * 1000), any["mac_ms"] as? Int ?? 0)
    }

    func forget() { turns = []; lastInstructions = "" }

    /// After a failed try the Mac is left alone for 30 s, so a missing Mac costs one wait, not one per sentence.
    private var restUntil = Date.distantPast
    var resting: Bool { Date() < restUntil }
    func failed() { restUntil = Date().addingTimeInterval(30) }

    /// One turn. `instructions` = who the pet is + its memories (sent fresh each time).
    /// Puts a finished exchange into the conversation. Guesses made while the person was still
    /// talking are only kept when the person really ended there.
    func keep(_ heard: String, _ answer: MacBrainAnswer) {
        turns.append(["role": "user", "content": heard])
        turns.append(["role": "assistant", "content": answer.raw])
        if !sliding, turns.count >= 48 {
            turns.removeFirst(turns.count - 24)
            lastInstructions = newest                  // the Mac reads everything after a cut anyway: bring the memories up to date
            warming = Task { await warm() }
        }
    }

    /// After a cut: one throw-away question with the new history, so the Mac reads it now and not when the person next speaks.
    private func warm() async {
        let start = Date()
        var r = request("chat")
        r.httpMethod = "POST"
        r.timeoutInterval = 20
        r.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let messages = [["role": "system", "content": lastInstructions]] + turns + [["role": "user", "content": "."]]
        r.httpBody = try? JSONSerialization.data(withJSONObject: ["messages": messages, "predict": 1])
        let ok = ((try? await session.data(for: r))?.1 as? HTTPURLResponse)?.statusCode == 200
        BrainLog.event("pet_history_cut", ["kept_exchanges": turns.count / 2, "warm_ok": ok,
                                           "warm_ms": Int(Date().timeIntervalSince(start) * 1000)])
    }

    /// `pictures`: JPEGs of what the cameras see now ("back" = in front of the robot, "front" = the person at its face).
    func reply(to heard: String, instructions: String, remember: Bool = true, pictures: [(name: String, jpeg: Data)] = [],
               onFeeling: (String) -> Void = { _ in }, onSentence: (String) -> Void = { _ in }) async throws -> MacBrainAnswer {
        await warming?.value                            // usually long finished: it runs while the pet speaks
        warming = nil
        let start = Date()
        var messages = [["role": "system", "content": instructions]]
        newest = instructions
        if sliding || lastInstructions.isEmpty || Date().timeIntervalSince(lastTurnAt) > 300 { lastInstructions = instructions }
        lastTurnAt = Date()
        messages[0]["content"] = lastInstructions
        messages += sliding ? Array(turns.suffix(24)) : turns     // see `sliding` above
        var said = heard
        if !pictures.isEmpty {
            let what = pictures.enumerated().map { "picture \($0.offset + 1) = " + ($0.element.name == "back"
                ? "what is in front of you" : "the person looking at your face") }.joined(separator: ", ")
            said += "\n(Your cameras right now: \(what).)"
        }
        messages.append(["role": "user", "content": said])
        var r = request("chat")
        r.httpMethod = "POST"
        r.setValue("application/json", forHTTPHeaderField: "Content-Type")
        var body: [String: Any] = ["messages": messages]
        if !pictures.isEmpty {
            body["pictures"] = Dictionary(uniqueKeysWithValues: pictures.map { ($0.name, $0.jpeg.base64EncodedString()) })
        }
        r.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (bytes, response) = try await session.bytes(for: r)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw URLError(.badServerResponse) }
        var answer = MacBrainAnswer()
        var text = ""
        var given = 0                                   // characters of `say` already handed out
        func handOut() {
            if answer.feelingMs == 0, let feeling = HalfAnswer.feeling(text) {
                answer.feelingMs = Int(Date().timeIntervalSince(start) * 1000)
                onFeeling(feeling)
            }
            let say = HalfAnswer.say(text)
            let upTo = HalfAnswer.wholeSentences(say.text, closed: say.closed)
            guard upTo > given else { return }
            let piece = String(Array(say.text)[given..<upTo]).trimmingCharacters(in: .whitespaces)
            given = upTo
            guard !piece.isEmpty else { return }
            if answer.sentenceMs == 0 { answer.sentenceMs = Int(Date().timeIntervalSince(start) * 1000) }
            onSentence(piece)
        }
        do {
          for try await line in bytes.lines {
            guard let piece = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else { continue }
            if piece["error"] != nil { throw URLError(.cannotParseResponse) }
            if let part = (piece["message"] as? [String: Any])?["content"] as? String, !part.isEmpty {
                if answer.firstMs == 0 { answer.firstMs = Int(Date().timeIntervalSince(start) * 1000) }
                text += part
                handOut()
            }
            if let nanos = piece["total_duration"] as? Double { answer.macMs = Int(nanos / 1_000_000) }
          }
        } catch {
            // The link broke. If the pet has already started speaking, keep what was said; otherwise fall back.
            if given == 0 { throw error }
        }
        answer.totalMs = Int(Date().timeIntervalSince(start) * 1000)
        // The answer may come wrapped (```json ... ```) when its shape is not forced: take the part in braces.
        var inside = text
        if let a = text.firstIndex(of: "{"), let b = text.lastIndex(of: "}"), a < b { inside = String(text[a...b]) }
        let any = (try? JSONSerialization.jsonObject(with: Data(inside.utf8)) as? [String: Any]) ?? [:]
        let fields = any.compactMapValues { $0 as? String }
        answer.say = String(Array(HalfAnswer.say(text).text)[..<given])
        guard !answer.say.isEmpty else { throw URLError(.cannotParseResponse) }
        answer.feeling = fields["feeling"] ?? HalfAnswer.feeling(text) ?? "neutral"
        answer.job = fields["job"] ?? "chat"
        answer.target = answer.job == "chat" ? "" : (fields["target"] ?? "")
        answer.raw = text
        if remember { keep(heard, answer) }
        return answer
    }
}
