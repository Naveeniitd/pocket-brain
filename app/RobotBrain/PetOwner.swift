// "Is this my owner?" answered by the phone's own Face ID.
//
// Apple lets an app ask Face ID one yes/no question (the LocalAuthentication
// framework). The app never sees the face data, and nothing leaves the phone.
// Limits: iOS shows its Face ID animation for a moment, the person must be looking
// at the phone from roughly arm's length, and it is one check, not continuous watching.
//
// BRAIN_PET_OWNER_CHECK=0 switches the check off (everyone is treated as the friend).

import Foundation
import LocalAuthentication

enum PetOwner {
    /// ok = Face ID says it is the owner. checked = false means Face ID could not be
    /// asked at all (not set up, switched off for this app); then nobody is locked out.
    static func check() async -> (ok: Bool, checked: Bool, why: String, ms: Int) {
        let start = Date()
        let context = LAContext()
        context.localizedFallbackTitle = ""        // no passcode button: face only
        var problem: NSError?
        guard context.canEvaluatePolicy(.deviceOwnerAuthenticationWithBiometrics, error: &problem) else {
            return (true, false, problem?.localizedDescription ?? "Face ID not available", 0)
        }
        do {
            try await context.evaluatePolicy(.deviceOwnerAuthenticationWithBiometrics,
                                             localizedReason: "Your pet wants to know if you are its friend")
            return (true, true, "owner", Int(Date().timeIntervalSince(start) * 1000))
        } catch {
            return (false, true, (error as NSError).localizedDescription, Int(Date().timeIntervalSince(start) * 1000))
        }
    }
}
