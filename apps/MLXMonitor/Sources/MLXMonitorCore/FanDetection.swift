import Foundation

// MARK: - Fan Detection

public enum FanDetection {
    /// Fanless Apple Silicon MacBook Air model identifiers (M1 … M4).
    public static let fanlessModelIdentifiers: Set<String> = [
        "MacBookAir10,1",          // M1
        "Mac14,2", "Mac14,15",     // M2 13" / 15"
        "Mac15,12", "Mac15,13",    // M3 13" / 15"
        "Mac16,12", "Mac16,13",    // M4 13" / 15"
    ]

    /// Prefer the SMC fan count (`FNum`); fall back to the product name, then the model identifier.
    /// Unknown hardware keeps the Fans row (old behaviour).
    public static func hasFans(smcFanCount: Int?, productName: String?, modelIdentifier: String?) -> Bool {
        if let n = smcFanCount { return n > 0 }
        if let p = productName?.trimmingCharacters(in: .whitespaces), !p.isEmpty {
            return p.range(of: "MacBook Air", options: .caseInsensitive) == nil
        }
        if let m = modelIdentifier?.trimmingCharacters(in: .whitespaces), !m.isEmpty {
            if m.hasPrefix("MacBookAir") || fanlessModelIdentifiers.contains(m) { return false }
            return true
        }
        return true
    }
}
