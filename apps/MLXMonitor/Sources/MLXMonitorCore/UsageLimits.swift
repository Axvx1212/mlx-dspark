import Foundation

// MARK: - Usage Limit Model ("% left", like T3 Code's Usage → Limits page)

/// Severity of a limit by how much is LEFT: neutral above 30 %, low at ≤ 30 %, near limit at ≤ 10 %.
public enum LimitSeverity: String, Equatable, Sendable {
    case normal
    case low
    case nearLimit

    public init(leftPercent: Int) {
        if leftPercent <= 10 {
            self = .nearLimit
        } else if leftPercent <= 30 {
            self = .low
        } else {
            self = .normal
        }
    }

    /// Text label that always accompanies the colour (colour never carries meaning alone).
    public var label: String? {
        switch self {
        case .normal: return nil
        case .low: return "▲ Low"
        case .nearLimit: return "● Near limit"
        }
    }

    /// Single-glyph form for tight compact lines.
    public var glyph: String? {
        switch self {
        case .normal: return nil
        case .low: return "▲"
        case .nearLimit: return "●"
        }
    }
}

public enum UsageWindow {
    public static let session: TimeInterval = 5 * 3600
    public static let week: TimeInterval = 7 * 86_400
}

public struct UsageLimit: Identifiable, Equatable, Sendable {
    public let id: String
    /// Short uppercase mono label for the label column, e.g. "WEEKLY", "CLAUDE+GPT · SESSION".
    public let label: String
    /// T3-style name, e.g. "Weekly", "Claude and GPT session" (tooltip).
    public let title: String
    /// Share of the limit still available, 0 ... 100.
    public let leftPercent: Int
    public let resetsAt: Date?
    /// Window length used for the pace marker (5 h session, 7 d week), if known.
    public let windowSeconds: TimeInterval?
    /// The window has not started (no reset time yet): nothing used, no pace, no countdown.
    public let notStarted: Bool
    /// Extra provider text kept for the tooltip, e.g. "day 4 of 7".
    public let note: String?

    public init(
        id: String,
        label: String,
        title: String,
        leftPercent: Int,
        resetsAt: Date?,
        windowSeconds: TimeInterval?,
        notStarted: Bool = false,
        note: String? = nil
    ) {
        self.id = id
        self.label = label
        self.title = title
        self.leftPercent = min(100, max(0, leftPercent))
        self.resetsAt = resetsAt
        self.windowSeconds = windowSeconds
        self.notStarted = notStarted
        self.note = note
    }

    public var leftFraction: Double { Double(leftPercent) / 100.0 }

    public var severity: LimitSeverity { LimitSeverity(leftPercent: leftPercent) }

    /// Where the pace tick sits on the bar (share of the window still to go), or nil when unknown.
    public func paceFraction(now: Date) -> Double? {
        guard !notStarted else { return nil }
        return UsageMath.paceFraction(resetsAt: resetsAt, windowSeconds: windowSeconds, now: now)
    }

    /// "3d 15h" style countdown to the reset, or nil when unknown / already past.
    public func countdown(now: Date) -> String? {
        guard !notStarted, let resetsAt else { return nil }
        return UsageMath.countdown(until: resetsAt, now: now)
    }
}

public struct ProviderUsage: Equatable, Sendable {
    public let provider: String
    public let limits: [UsageLimit]

    public init(provider: String, limits: [UsageLimit]) {
        self.provider = provider
        self.limits = limits
    }
}

public enum UsageParseError: Error, Equatable, Sendable {
    case invalidJSON
    case reportedError(String)
    case noLimitLines
}

// MARK: - Pace & Countdown Maths

public enum UsageMath {
    /// Expected share LEFT if usage were spread evenly over the window: (time to reset) / (window length),
    /// clamped to 0 ... 1. Nil without a reset time or window, or once the reset time has passed.
    /// A fill to the left of this tick means the limit is being used faster than pace.
    public static func paceFraction(resetsAt: Date?, windowSeconds: TimeInterval?, now: Date) -> Double? {
        guard let resetsAt, let windowSeconds, windowSeconds > 0 else { return nil }
        let remaining = resetsAt.timeIntervalSince(now)
        guard remaining > 0 else { return nil }
        return min(1.0, max(0.0, remaining / windowSeconds))
    }

    /// T3-style countdown: "3d 15h", "21h 16m", "2h 49m", "45m", "<1m". Floors each unit. Nil when past.
    public static func countdown(until: Date, now: Date) -> String? {
        let total = until.timeIntervalSince(now)
        guard total > 0 else { return nil }
        let mins = Int(total / 60)
        let days = mins / 1440
        let hours = (mins % 1440) / 60
        let minutes = mins % 60
        if days >= 1 { return "\(days)d \(hours)h" }
        if hours >= 1 { return "\(hours)h \(minutes)m" }
        if minutes >= 1 { return "\(minutes)m" }
        return "<1m"
    }

    /// "Dec 24, 06:00" in the viewer's time zone (tooltip text).
    public static func absoluteResetText(_ date: Date, now: Date, timeZone: TimeZone = .current) -> String {
        var cal = Calendar(identifier: .gregorian)
        cal.timeZone = timeZone
        let fmt = DateFormatter()
        fmt.locale = Locale(identifier: "en_US_POSIX")
        fmt.timeZone = timeZone
        fmt.dateFormat = cal.isDate(date, inSameDayAs: now) ? "'today' HH:mm" : "EEE MMM d, HH:mm"
        return fmt.string(from: date)
    }

    /// "just now", "4m ago", "2h ago", "3d ago".
    public static func ago(_ date: Date, now: Date) -> String {
        let secs = max(0, now.timeIntervalSince(date))
        if secs < 45 { return "just now" }
        let mins = Int(secs / 60)
        if mins < 60 { return "\(max(1, mins))m ago" }
        let hours = mins / 60
        if hours < 48 { return "\(hours)h ago" }
        return "\(hours / 24)d ago"
    }
}

// MARK: - Claude `/usage` Parser

/// Parses `claude -p /usage --no-session-persistence --output-format json`.
/// `.result` holds lines such as:
///   Current session: 0% used
///   Current week (all models): 73% used · day 4 of 7 · resets Dec 24 at 6am (Indian/Mauritius)
///   Current week (Fable): 91% used · resets Dec 24 at 6am (Indian/Mauritius)
///   Current week (all models): 4% used · day 2 of 7 · resets Dec 25, 7pm (UTC)
public enum ClaudeUsageParser {
    public static func parseEnvelope(_ data: Data, now: Date) throws -> [UsageLimit] {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw UsageParseError.invalidJSON
        }
        if (obj["is_error"] as? Bool) == true {
            let msg = (obj["result"] as? String) ?? (obj["subtype"] as? String) ?? "error"
            throw UsageParseError.reportedError(String(msg.prefix(120)))
        }
        guard let text = obj["result"] as? String else { throw UsageParseError.noLimitLines }
        let limits = parse(text: text, now: now)
        guard !limits.isEmpty else { throw UsageParseError.noLimitLines }
        return limits
    }

    public static func parse(text: String, now: Date) -> [UsageLimit] {
        var out: [UsageLimit] = []
        var seen = Set<String>()
        for rawLine in text.components(separatedBy: .newlines) {
            guard let limit = parseLine(rawLine.trimmingCharacters(in: .whitespaces), now: now),
                  !seen.contains(limit.id) else { continue }
            seen.insert(limit.id)
            out.append(limit)
        }
        // Session first, then weekly (all models), then per-model weeks: matches T3's order.
        return out.sorted { rank($0) < rank($1) }
    }

    private static func rank(_ l: UsageLimit) -> Int {
        switch l.id {
        case "claude.session": return 0
        case "claude.week.all": return 1
        default: return 2
        }
    }

    private static let lineRegex = try! NSRegularExpression(
        pattern: #"^Current (session|week(?: \(([^)]*)\))?)\s*:\s*(\d{1,3})% used(.*)$"#,
        options: [.caseInsensitive]
    )

    static func parseLine(_ line: String, now: Date) -> UsageLimit? {
        let ns = line as NSString
        guard let m = lineRegex.firstMatch(in: line, range: NSRange(location: 0, length: ns.length)) else {
            return nil
        }
        func group(_ i: Int) -> String? {
            let r = m.range(at: i)
            return r.location == NSNotFound ? nil : ns.substring(with: r)
        }
        guard let kind = group(1), let pctStr = group(3), let used = Int(pctStr), (0...100).contains(used) else {
            return nil
        }
        let rest = group(4) ?? ""
        let parts = rest
            .components(separatedBy: "·")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }

        var resetsAt: Date?
        var notes: [String] = []
        var resetText: String?
        for part in parts {
            if part.lowercased().hasPrefix("resets") {
                resetText = part
                resetsAt = parseResetPhrase(part, now: now)
            } else {
                notes.append(part)
            }
        }
        if let resetText, resetsAt == nil { notes.append(resetText) }

        let isSession = kind.lowercased() == "session"
        let id: String
        let label: String
        let title: String
        if isSession {
            id = "claude.session"
            label = "SESSION"
            title = "Session"
        } else {
            let scope = (group(2) ?? "all models").trimmingCharacters(in: .whitespaces)
            if scope.isEmpty || scope.lowercased() == "all models" {
                id = "claude.week.all"
                label = "WEEKLY"
                title = "Weekly"
            } else {
                id = "claude.week.\(scope.lowercased())"
                label = scope.uppercased()
                title = scope
            }
        }
        let notStarted = (used == 0 && resetsAt == nil)
        return UsageLimit(
            id: id,
            label: label,
            title: title,
            leftPercent: 100 - used,
            resetsAt: resetsAt,
            windowSeconds: isSession ? UsageWindow.session : UsageWindow.week,
            notStarted: notStarted,
            note: notes.isEmpty ? nil : notes.joined(separator: " · ")
        )
    }

    private static let resetRegex = try! NSRegularExpression(
        pattern: #"^resets\s+(?:on\s+)?(?:([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?\s*(?:,|\bat\b)?\s*)?(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*(?:\(([^)]+)\))?\s*$"#,
        options: [.caseInsensitive]
    )

    private static let months = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

    /// "resets Dec 24 at 6am (Indian/Mauritius)", "resets Dec 25, 7pm (UTC)", "resets 7pm (Indian/Mauritius)".
    /// Returns the next matching instant (never more than a day in the past). Nil when unparseable.
    public static func parseResetPhrase(_ phrase: String, now: Date) -> Date? {
        let trimmed = phrase.trimmingCharacters(in: .whitespaces)
        let ns = trimmed as NSString
        guard let m = resetRegex.firstMatch(in: trimmed, range: NSRange(location: 0, length: ns.length)) else {
            return nil
        }
        func group(_ i: Int) -> String? {
            let r = m.range(at: i)
            return r.location == NSNotFound ? nil : ns.substring(with: r)
        }
        guard let hourStr = group(3), var hour = Int(hourStr) else { return nil }
        let minute = group(4).flatMap(Int.init) ?? 0
        guard minute < 60 else { return nil }
        if let ampm = group(5)?.lowercased() {
            guard (1...12).contains(hour) else { return nil }
            if ampm == "am" { hour = (hour == 12) ? 0 : hour }
            else { hour = (hour == 12) ? 12 : hour + 12 }
        } else {
            guard (0...23).contains(hour) else { return nil }
        }

        var tz = TimeZone.current
        if let tzName = group(6)?.trimmingCharacters(in: .whitespaces) {
            if let z = TimeZone(identifier: tzName) ?? TimeZone(abbreviation: tzName) {
                tz = z
            } else {
                return nil
            }
        }
        var cal = Calendar(identifier: .gregorian)
        cal.timeZone = tz

        if let monStr = group(1), let dayStr = group(2), let day = Int(dayStr) {
            let key = String(monStr.lowercased().prefix(3))
            guard let monthIdx = months.firstIndex(of: key), (1...31).contains(day) else { return nil }
            let year = cal.component(.year, from: now)
            for y in [year, year + 1] {
                var dc = DateComponents()
                dc.year = y
                dc.month = monthIdx + 1
                dc.day = day
                dc.hour = hour
                dc.minute = minute
                guard let d = cal.date(from: dc), cal.component(.day, from: d) == day else { continue }
                if d.timeIntervalSince(now) > -86_400 { return d }
            }
            return nil
        }

        // Time only: today at that time in `tz`, else tomorrow.
        var dc = cal.dateComponents([.year, .month, .day], from: now)
        dc.hour = hour
        dc.minute = minute
        guard let today = cal.date(from: dc) else { return nil }
        if today > now { return today }
        return cal.date(byAdding: .day, value: 1, to: today)
    }
}

// MARK: - Antigravity `agy usage --json` Parser

/// `.command.data.groups[].buckets[]` carry `remaining_fraction` (already "left"), `window` ("weekly" / "5h")
/// and `reset_time` (ISO 8601, empty when the window has not started).
public enum AntigravityUsageParser {
    public static func parse(_ data: Data, now: Date) throws -> [UsageLimit] {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw UsageParseError.invalidJSON
        }
        if let status = obj["status"] as? String, status.uppercased() != "SUCCESS" {
            throw UsageParseError.reportedError(status)
        }
        var limits: [UsageLimit] = []
        if let command = obj["command"] as? [String: Any],
           let cmdData = command["data"] as? [String: Any],
           let groups = cmdData["groups"] as? [[String: Any]] {
            for group in groups {
                let groupName = (group["name"] as? String) ?? ""
                var groupLimits: [RankedLimit] = []
                for bucket in (group["buckets"] as? [[String: Any]]) ?? [] {
                    guard let remaining = number(bucket["remaining_fraction"]),
                          remaining.isFinite, remaining >= 0, remaining <= 1.0001 else { continue }
                    let window = windowKind(
                        window: bucket["window"] as? String,
                        bucketName: bucket["name"] as? String
                    )
                    let resetStr = ((bucket["reset_time"] as? String) ?? "").trimmingCharacters(in: .whitespaces)
                    let resetsAt = resetStr.isEmpty ? nil : parseISO(resetStr)
                    let id = (bucket["id"] as? String).flatMap { $0.isEmpty ? nil : $0 }
                        ?? "\(groupName.lowercased())|\(window.key)"
                    groupLimits.append(makeLimit(
                        id: "agy.\(id)",
                        groupName: groupName,
                        window: window,
                        leftPercent: Int((remaining * 100).rounded()),
                        resetsAt: resetsAt,
                        notStarted: resetStr.isEmpty
                    ))
                }
                limits.append(contentsOf: groupLimits.sorted { $0.windowRank < $1.windowRank }.map(\.limit))
            }
        } else if let text = obj["response"] as? String {
            limits = parseText(text)
        }
        guard !limits.isEmpty else { throw UsageParseError.noLimitLines }
        return limits
    }

    /// Fallback for the tab-separated text form: `Gemini Models\tWeekly Limit Remaining\t1%\t2026-12-21T07:31:09Z`.
    static func parseText(_ text: String) -> [UsageLimit] {
        var byGroup: [(String, [RankedLimit])] = []
        for line in text.components(separatedBy: .newlines) {
            let cols = line.components(separatedBy: "\t")
            guard cols.count >= 3 else { continue }
            let pct = cols[2].trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "%", with: "")
            guard let left = Int(pct), (0...100).contains(left) else { continue }
            let window = windowKind(window: nil, bucketName: cols[1])
            let resetStr = cols.count >= 4 ? cols[3].trimmingCharacters(in: .whitespaces) : ""
            let ranked = makeLimit(
                id: "agy.\(cols[0].lowercased())|\(window.key)",
                groupName: cols[0],
                window: window,
                leftPercent: left,
                resetsAt: resetStr.isEmpty ? nil : parseISO(resetStr),
                notStarted: resetStr.isEmpty
            )
            if let idx = byGroup.firstIndex(where: { $0.0 == cols[0] }) {
                byGroup[idx].1.append(ranked)
            } else {
                byGroup.append((cols[0], [ranked]))
            }
        }
        return byGroup.flatMap { $0.1.sorted { $0.windowRank < $1.windowRank }.map(\.limit) }
    }

    struct RankedLimit {
        let limit: UsageLimit
        let windowRank: Int
    }

    enum WindowKind {
        case session
        case weekly
        case other(String)

        var key: String {
            switch self {
            case .session: return "5h"
            case .weekly: return "weekly"
            case .other(let s): return s.lowercased()
            }
        }
    }

    static func windowKind(window: String?, bucketName: String?) -> WindowKind {
        let w = (window ?? "").lowercased()
        let n = (bucketName ?? "").lowercased()
        if w == "5h" || n.contains("five hour") || n.contains("5-hour") || n.contains("5 hour") { return .session }
        if w == "weekly" || w == "week" || n.contains("weekly") { return .weekly }
        return .other(window ?? bucketName ?? "limit")
    }

    private static func makeLimit(
        id: String,
        groupName: String,
        window: WindowKind,
        leftPercent: Int,
        resetsAt: Date?,
        notStarted: Bool
    ) -> RankedLimit {
        let prefix = groupPrefix(groupName)
        let (wLabel, wTitle, seconds, rank): (String, String, TimeInterval?, Int) = {
            switch window {
            case .session: return ("SESSION", "session", UsageWindow.session, 0)
            case .weekly: return ("WEEKLY", "weekly", UsageWindow.week, 1)
            case .other(let s): return (s.uppercased(), s.lowercased(), nil, 2)
            }
        }()
        let label = prefix.map { "\($0.label) · \(wLabel)" } ?? wLabel
        let title = prefix.map { "\($0.title) \(wTitle)" } ?? wTitle.prefix(1).uppercased() + wTitle.dropFirst()
        return RankedLimit(
            limit: UsageLimit(
                id: id,
                label: label,
                title: title,
                leftPercent: leftPercent,
                resetsAt: resetsAt,
                windowSeconds: seconds,
                notStarted: notStarted,
                note: groupName.isEmpty ? nil : groupName
            ),
            windowRank: rank
        )
    }

    /// Gemini is Antigravity's own group, so it gets no prefix (T3 shows plain "Session" / "Weekly").
    /// Others: "Claude and GPT models" → ("CLAUDE+GPT", "Claude and GPT").
    static func groupPrefix(_ groupName: String) -> (label: String, title: String)? {
        let trimmed = groupName.trimmingCharacters(in: .whitespaces)
        if trimmed.isEmpty || trimmed.lowercased().hasPrefix("gemini") { return nil }
        var title = trimmed
        for suffix in [" models", " Models", " MODELS"] where title.hasSuffix(suffix) {
            title = String(title.dropLast(suffix.count))
        }
        let label = title
            .replacingOccurrences(of: " and ", with: "+", options: .caseInsensitive)
            .replacingOccurrences(of: " & ", with: "+")
            .uppercased()
        return (label, title)
    }

    private static func number(_ v: Any?) -> Double? {
        if let n = v as? NSNumber { return n.doubleValue }
        if let s = v as? String { return Double(s) }
        return nil
    }

    static func parseISO(_ s: String) -> Date? {
        let f1 = ISO8601DateFormatter()
        f1.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let d = f1.date(from: s) { return d }
        let f2 = ISO8601DateFormatter()
        f2.formatOptions = [.withInternetDateTime]
        return f2.date(from: s)
    }
}

// MARK: - Usage Button Indicator (lowest limit left per provider)

/// What one provider's mini bar in the host-bar usage button shows.
public enum UsageIndicatorState: Equatable, Sendable {
    /// The provider's limit with the least left.
    case lowest(UsageLimit)
    /// Never fetched yet (first request still running).
    case checking
    /// The last refresh failed (even if an older value exists) or the host is unreachable.
    case unavailable
}

/// One mini bar: fill = the provider's lowest share left, coloured by that limit's severity.
public struct UsageIndicatorBar: Equatable, Sendable {
    public let provider: String
    public let state: UsageIndicatorState

    public init(provider: String, state: UsageIndicatorState) {
        self.provider = provider
        self.state = state
    }

    /// Fill fraction (0 ... 1); 0 when there is no usable value (empty grey bar).
    public var fraction: Double {
        if case .lowest(let l) = state { return l.leftFraction }
        return 0
    }

    /// Severity colour for the fill, nil when there is no usable value.
    public var severity: LimitSeverity? {
        if case .lowest(let l) = state { return l.severity }
        return nil
    }

    public var isAvailable: Bool { severity != nil }

    /// "Claude Fable 9% left", "Antigravity weekly 1% left", "Claude unavailable", "Claude checking…".
    public var phrase: String {
        switch state {
        case .lowest(let l): return "\(provider) \(UsageIndicator.limitName(l)) \(l.leftPercent)% left"
        case .checking: return "\(provider) checking…"
        case .unavailable: return "\(provider) unavailable"
        }
    }
}

public enum UsageIndicator {
    /// The limit with the least left; the first one listed wins a tie. Nil for an empty list.
    public static func lowest(_ limits: [UsageLimit]) -> UsageLimit? {
        var best: UsageLimit?
        for l in limits where best == nil || l.leftPercent < best!.leftPercent {
            best = l
        }
        return best
    }

    /// One provider's bar. A failed refresh (`refreshFailed`) or an unreachable host shows "unavailable"
    /// even when an older value is cached: a stale number must not look current.
    public static func bar(
        provider: String,
        limits: [UsageLimit]?,
        refreshFailed: Bool,
        hostUnreachable: Bool = false
    ) -> UsageIndicatorBar {
        if hostUnreachable || refreshFailed {
            return UsageIndicatorBar(provider: provider, state: .unavailable)
        }
        guard let limits else { return UsageIndicatorBar(provider: provider, state: .checking) }
        guard let low = lowest(limits) else { return UsageIndicatorBar(provider: provider, state: .unavailable) }
        return UsageIndicatorBar(provider: provider, state: .lowest(low))
    }

    /// Limit name inside a sentence: window names are lower-cased ("weekly", "session"),
    /// model and group names keep their capitals ("Fable", "Claude and GPT weekly").
    public static func limitName(_ l: UsageLimit) -> String {
        let t = l.title.trimmingCharacters(in: .whitespaces)
        switch t.lowercased() {
        case "session", "weekly": return t.lowercased()
        default: return t
        }
    }

    /// Hover tooltip: "Claude Fable 9% left · Antigravity weekly 1% left".
    public static func tooltip(_ bars: [UsageIndicatorBar]) -> String {
        guard !bars.isEmpty else { return "Usage limits unavailable" }
        return bars.map(\.phrase).joined(separator: " · ")
    }

    /// VoiceOver label: "Usage limits: Claude Fable 9% left, Antigravity weekly 1% left".
    public static func accessibilityLabel(_ bars: [UsageIndicatorBar]) -> String {
        guard !bars.isEmpty else { return "Usage limits unavailable" }
        return "Usage limits: " + bars.map(\.phrase).joined(separator: ", ")
    }
}

// MARK: - Compact Summary

public struct CompactLimitSegment: Equatable, Sendable {
    public let text: String
    public let severity: LimitSeverity
    public let help: String

    public init(text: String, severity: LimitSeverity, help: String) {
        self.text = text
        self.severity = severity
        self.help = help
    }
}

public enum UsageSummary {
    /// One-line compact summary, e.g. ["Claude 26% left wk", "Fable 9%", "Gemini 1% wk"].
    /// Claude: the weekly (all models) limit, then any other Claude limit with less left than it.
    /// Other providers: their lowest limit only.
    public static func compactSegments(_ providers: [ProviderUsage]) -> [CompactLimitSegment] {
        var out: [CompactLimitSegment] = []
        for p in providers where !p.limits.isEmpty {
            if p.provider == "Claude" {
                let weekly = p.limits.first { $0.id == "claude.week.all" } ?? p.limits.min { $0.leftPercent < $1.leftPercent }!
                out.append(segment("Claude \(weekly.leftPercent)% left \(shortWindow(weekly))", weekly))
                for l in p.limits where l.id != weekly.id && l.leftPercent < weekly.leftPercent {
                    let name = l.id == "claude.session" ? "Session" : l.title
                    out.append(segment("\(name) \(l.leftPercent)%", l))
                }
            } else {
                let low = p.limits.min { $0.leftPercent < $1.leftPercent }!
                let name = low.label.contains("·")
                    ? (low.label.components(separatedBy: "·").first ?? low.label)
                        .trimmingCharacters(in: .whitespaces).capitalized.replacingOccurrences(of: "Claude+Gpt", with: "C+GPT")
                    : (p.provider == "Antigravity" ? "Gemini" : p.provider)
                out.append(segment("\(name) \(low.leftPercent)% \(shortWindow(low))", low))
            }
        }
        return out
    }

    private static func shortWindow(_ l: UsageLimit) -> String {
        switch l.windowSeconds {
        case UsageWindow.session?: return "5h"
        case UsageWindow.week?: return "wk"
        default: return ""
        }
    }

    private static func segment(_ text: String, _ l: UsageLimit) -> CompactLimitSegment {
        let sev = l.severity
        let help = "\(l.title): \(l.leftPercent)% left" + (sev.label.map { " · \($0)" } ?? "")
        return CompactLimitSegment(text: text.trimmingCharacters(in: .whitespaces), severity: sev, help: help)
    }
}
