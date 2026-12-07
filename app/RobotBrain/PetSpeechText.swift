// Gets text ready for the voice (Kokoro reads sounds, not digits or scripts):
//   1. numbers, money, percent, clock times and sums become words ("17 x 6 = 102" -> "seventeen times six equals one hundred two")
//   2. the text is cut into English and Hindi (Devanagari) pieces, so each goes to the right sound rules
//   3. Hindi words get the vowel-dropping that spoken Hindi has (नाम = "naam", not "naama")
// Test on the phone: tools/run.sh --env 'BRAIN_PET_SPEAK=["I have 3 pens.","मेरा नाम बोल्ट है"]' (speaks, logs `pet_speak`, quits).

import Foundation

enum PetSpeechText {
    /// The text as pieces in speaking order, each "en" or "hi", numbers already in words.
    static func pieces(_ text: String) -> [(text: String, language: String)] {
        var runs: [(text: String, language: String)] = []
        var current = "", language = "", waiting = ""       // waiting = digits/punctuation not yet owned by a run
        for ch in text {
            let script: String
            if ch.unicodeScalars.contains(where: { (0x0900...0x097F).contains($0.value) }) { script = "hi" }
            else if ch.isLetter { script = "en" }
            else { script = "" }
            if script.isEmpty {
                if language.isEmpty { waiting.append(ch) } else { current.append(ch) }
            } else if language.isEmpty || script == language {
                current += waiting; waiting = ""
                current.append(ch)
                language = script
            } else {
                // The script changes: spaces and digits at the end stay with the older run.
                runs.append((current, language))
                current = String(ch)
                language = script
            }
        }
        current += waiting
        if !current.trimmingCharacters(in: .whitespaces).isEmpty { runs.append((current, language.isEmpty ? "en" : language)) }
        return runs.map { (spellNumbers($0.text, hindi: $0.language == "hi").trimmingCharacters(in: .whitespaces), $0.language) }
            .filter { !$0.0.isEmpty }
    }

    private static func words(_ n: NSNumber, _ hindi: Bool, ordinal: Bool = false) -> String {
        let f = NumberFormatter()
        f.numberStyle = ordinal ? .ordinal : .spellOut
        f.locale = Locale(identifier: hindi ? "hi" : "en_IN")       // en_IN: "one lakh", as said in India
        if ordinal {                                                // "3rd" -> "third"
            let spell = NumberFormatter()
            spell.locale = Locale(identifier: "en")
            spell.numberStyle = .spellOut
            let rules = RuleBasedNumberFormatterBridge.ordinal(n.intValue)
            return rules ?? (spell.string(from: n) ?? "\(n)")
        }
        return (f.string(from: n) ?? "\(n)").replacingOccurrences(of: "-", with: " ")
    }

    private static func digitsOneByOne(_ digits: String, _ hindi: Bool) -> String {
        digits.compactMap { $0.wholeNumberValue }.map { words(NSNumber(value: $0), hindi) }.joined(separator: " ")
    }

    private static func replace(_ text: String, _ pattern: String, _ make: ([String]) -> String) -> String {
        guard let regex = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) else { return text }
        let ns = text as NSString
        var out = "", last = 0
        for m in regex.matches(in: text, range: NSRange(location: 0, length: ns.length)) {
            out += ns.substring(with: NSRange(location: last, length: m.range.location - last))
            out += make((0..<m.numberOfRanges).map { m.range(at: $0).location == NSNotFound ? "" : ns.substring(with: m.range(at: $0)) })
            last = m.range.location + m.range.length
        }
        return out + ns.substring(from: last)
    }

    /// Whole number or decimal ("1,250", "3.14") in words.
    private static func number(_ raw: String, _ hindi: Bool) -> String {
        let clean = raw.replacingOccurrences(of: ",", with: "")
        let parts = clean.split(separator: ".", omittingEmptySubsequences: false).map(String.init)
        let whole = parts[0]
        var said = whole.count > 9 || (whole.count > 1 && whole.hasPrefix("0"))
            ? digitsOneByOne(whole, hindi)                                   // phone numbers, codes: digit by digit
            : words(NSNumber(value: Int(whole) ?? 0), hindi)
        if parts.count > 1, !parts[1].isEmpty { said += (hindi ? " दशमलव " : " point ") + digitsOneByOne(parts[1], hindi) }
        return said
    }

    static func spellNumbers(_ text: String, hindi: Bool) -> String {
        let num = #"(\d[\d,]*(?:\.\d+)?)"#
        var t = text
        t = replace(t, #"₹\s?"# + num) { number($0[1], hindi) + (hindi ? " रुपये" : " rupees") }
        t = replace(t, #"\$\s?"# + num) { number($0[1], hindi) + (hindi ? " डॉलर" : " dollars") }
        t = replace(t, num + #"\s?%"#) { number($0[1], hindi) + (hindi ? " प्रतिशत" : " percent") }
        t = replace(t, #"\b(\d{1,2}):(\d{2})\b"#) { g in                     // clock times
            let h = words(NSNumber(value: Int(g[1]) ?? 0), hindi), m = Int(g[2]) ?? 0
            if m == 0 { return hindi ? h + " बजे" : h + " o'clock" }
            return h + " " + (m < 10 && !hindi ? "oh " : "") + words(NSNumber(value: m), hindi)
        }
        if !hindi {
            t = replace(t, #"\b(\d+)(st|nd|rd|th)\b"#) { words(NSNumber(value: Int($0[1]) ?? 0), false, ordinal: true) }
        }
        // Sums: a sign between two numbers.
        for (sign, en, hi) in [(#"[×x\*]"#, "times", "गुणा"), (#"\+"#, "plus", "जमा"), (#"[÷/]"#, "divided by", "भाग"),
                               (#"[-−–]"#, "minus", "घटा"), ("=", "equals", "बराबर")] {
            t = replace(t, #"(?<=\d)\s*"# + sign + #"\s*(?=\d)"#) { _ in " " + (hindi ? hi : en) + " " }
        }
        t = replace(t, #"(?<=\d)\s*=\s*"#) { _ in hindi ? " बराबर " : " equals " }
        t = replace(t, num) { number($0[1], hindi) }
        return t
    }

    // MARK: Hindi sounds

    private static let vowels: Set<String> = ["a", "ā", "i", "ī", "u", "ū", "e", "ē", "o", "ō", "ai", "au", "r̥"]
    private static let pairs: Set<String> = ["kh", "gh", "ch", "jh", "ṭh", "ḍh", "th", "dh", "ph", "bh", "ṛh", "ai", "au"]

    /// Apple's Latin spelling of a Hindi word (नाम -> "nāma"), cut into sounds.
    private static func units(_ latin: String) -> [String] {
        let chars = Array(latin.precomposedStringWithCanonicalMapping)
        var out: [String] = []
        var i = 0
        while i < chars.count {
            if i + 1 < chars.count, pairs.contains(String(chars[i...i + 1])) {
                out.append(String(chars[i...i + 1])); i += 2
            } else {
                out.append(String(chars[i])); i += 1
            }
        }
        return out
    }

    /// Spoken Hindi drops the short "a" at the end of a word and between vowel-consonant ... consonant-vowel:
    /// nāma -> nām, karanā -> karnā, laṛakā -> laṛkā. (Rule from the Hindi schwa-deletion literature; not perfect.)
    static func dropSilentA(_ latin: String) -> String {
        var u = units(latin.lowercased())
        func isVowel(_ s: String) -> Bool { vowels.contains(s) }
        func isConsonant(_ s: String) -> Bool { !isVowel(s) && s != "ṁ" && s != "ṃ" && s != "m̐" && s.first?.isLetter == true }
        // word end: consonant + a, when the word has another vowel
        if u.count >= 3, u.last == "a", isConsonant(u[u.count - 2]), u.dropLast().contains(where: isVowel) { u.removeLast() }
        // inside, from the right: V C a C V -> V C C V
        var i = u.count - 3
        while i >= 2 {
            if u[i] == "a", isConsonant(u[i - 1]), isVowel(u[i - 2]), isConsonant(u[i + 1]), i + 2 < u.count, isVowel(u[i + 2]) {
                u.remove(at: i)
                i -= 2
            } else {
                i -= 1
            }
        }
        return u.joined()
    }

    /// Sounds (IPA) for one Hindi word, as Kokoro wants them.
    static func hindiSounds(_ word: String) -> String {
        let m = NSMutableString(string: word)
        CFStringTransform(m, nil, kCFStringTransformToLatin, false)
        var u = units(dropSilentA(m as String))
        // The nasal dot becomes the nasal that fits the next sound; at the end it makes the vowel nasal.
        for i in u.indices where u[i] == "ṁ" || u[i] == "ṃ" || u[i] == "m̐" {
            let next = i + 1 < u.count ? u[i + 1] : ""
            u[i] = next.isEmpty || next.first?.isLetter != true ? "~" : ("pbm".contains(next.first!) ? "m" : ("kg".contains(next.first!) ? "ṅ" : "n"))
        }
        // Symbols as in the model's own Hindi word list (dict_hi.json, espeak style): h, ʰ for every breathy
        // consonant, c / ɟ for च / ज. The model's symbol table has no ɦ or ʱ: they would be silently dropped.
        let map: [String: String] = [
            "kh": "kʰ", "gh": "ɡʰ", "ch": "cʰ", "jh": "ɟʰ", "ṭh": "ʈʰ", "ḍh": "ɖʰ", "th": "tʰ", "dh": "dʰ", "ph": "pʰ", "bh": "bʰ",
            "ṛh": "ɽʰ", "ṛ": "ɽ", "k": "k", "g": "ɡ", "ṅ": "ŋ", "c": "c", "j": "ɟ", "ñ": "ɲ", "ṭ": "ʈ", "ḍ": "ɖ", "ṇ": "ɳ",
            "t": "t", "d": "d", "n": "n", "p": "p", "b": "b", "m": "m", "y": "j", "r": "ɾ", "l": "l", "v": "ʋ", "ś": "ʃ", "ṣ": "ʃ",
            "s": "s", "h": "h", "f": "f", "z": "z", "q": "k", "ḵ": "kʰ", "ġ": "ɡ", "r̥": "ɾɪ", "~": "̃",
            "ā": "aː", "ī": "iː", "ū": "uː", "ē": "eː", "ō": "oː", "e": "eː", "o": "oː", "ai": "ɛː", "au": "ɔː", "a": "ə", "i": "ɪ", "u": "ʊ",
        ]
        var ipa = u.map { map[$0] ?? "" }.joined().replacingOccurrences(of: "ː̃", with: "̃")
        if let first = ipa.firstIndex(where: { "əaɪiʊueoɛɔ".contains($0) }), ipa[first] == "ə" {
            ipa.replaceSubrange(first...first, with: "ʌ")          // a stressed short a is written ʌ in that list
        }
        // Stress mark on the first vowel, as in the model's own Hindi word list (nəmˈʌsteː).
        guard let first = ipa.firstIndex(where: { "ʌəaɪiʊueoɛɔ".unicodeScalars.contains($0.unicodeScalars.first!) }) else { return ipa }
        return String(ipa[..<first]) + "ˈ" + String(ipa[first...])
    }
}

/// "3rd" -> "third" without a rules engine: small numbers by table, others "number + th".
enum RuleBasedNumberFormatterBridge {
    static func ordinal(_ n: Int) -> String? {
        let small = ["zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
                     "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth",
                     "nineteenth", "twentieth"]
        if n >= 0, n < small.count { return small[n] }
        let f = NumberFormatter()
        f.numberStyle = .spellOut
        f.locale = Locale(identifier: "en")
        guard n > 0, var said = f.string(from: NSNumber(value: n))?.replacingOccurrences(of: "-", with: " ") else { return nil }
        let last = n % 10, tens = n % 100
        if last != 0, tens > 20 || tens < 10, let cut = said.lastIndex(of: " ") {
            said = String(said[...cut]) + small[last]                       // twenty first
        } else if said.hasSuffix("y") {
            said = String(said.dropLast()) + "ieth"                         // thirty -> thirtieth
        } else {
            said += "th"
        }
        return said
    }
}
