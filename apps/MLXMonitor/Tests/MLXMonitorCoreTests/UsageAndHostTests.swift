import XCTest
@testable import MLXMonitorCore

// MARK: - Shared fixtures

/// Fixed clock and inline fixtures for the usage / remote-host tests.
private enum UAH {
    /// 2026-12-20 10:12:00 UTC == 14:12 Indian/Mauritius.
    static let now: Date = utc("2026-12-20T10:12:00Z")

    static func utc(_ s: String) -> Date {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime]
        guard let d = f.date(from: s) else { fatalError("bad fixture date \(s)") }
        return d
    }

    /// Wraps `.result` text the way `claude -p /usage --output-format json` does.
    static func claudeEnvelope(_ result: String, isError: Bool = false) -> Data {
        let obj: [String: Any] = [
            "type": "result",
            "subtype": isError ? "error_during_execution" : "success",
            "is_error": isError,
            "result": result,
        ]
        return try! JSONSerialization.data(withJSONObject: obj)
    }

    /// This Mac: no session line.
    static let claudeTextA = """
    You are currently using your subscription to power your Claude Code usage

    Current week (all models): 74% used · resets Dec 24 at 6am (Indian/Mauritius)
    Current week (Fable): 91% used · resets Dec 24 at 6am (Indian/Mauritius)

    What's contributing to your limits usage?
    Last 24h · 924 requests · 13 sessions
      67% of your usage was at >150k context
    """

    /// homeserver.
    static let claudeTextB = """
    Current session: 0% used
    Current week (all models): 4% used · day 2 of 7 · resets Dec 25, 7pm (UTC)
    """

    static let agyJSON = #"""
    {"conversation_id":"","status":"SUCCESS","response":"Gemini Models\tWeekly Limit Remaining\t1%\t2026-12-21T07:31:09Z\n","command":{"name":"usage","data":{"groups":[{"name":"Gemini Models","buckets":[{"id":"gemini-weekly","name":"Weekly Limit Remaining","window":"weekly","remaining_fraction":0.012627930380403996,"reset_time":"2026-12-21T07:31:09Z"},{"id":"gemini-5h","name":"Five Hour Limit Remaining","window":"5h","remaining_fraction":0.9684709310531616,"reset_time":"2026-12-20T13:04:35Z"}]},{"name":"Claude and GPT models","buckets":[{"id":"3p-weekly","name":"Weekly Limit Remaining","window":"weekly","remaining_fraction":0.8679884672164917,"reset_time":"2026-12-21T18:51:06Z"},{"id":"3p-5h","name":"Five Hour Limit Remaining","window":"5h","remaining_fraction":1}]}]}}}
    """#

    static let homeserverProbe = #"""
    @@nproc
    4
    @@cpu
     AMD Ryzen 3 3200U with Radeon Vega Mobile Gfx
    @@free
                   total        used        free      shared  buff/cache   available
    Mem:            9817        2699         448         234        7210        7117
    Swap:           4095         575        3520
    @@load
    0.05 0.07 0.08 1/898 2099576
    @@df
    /dev/nvme0n1p2      116G   55G       55G  51% /
    @@uptime
    up 5 days, 17 hours, 53 minutes
    @@jellyfin
    {"BlockIO":"10.7GB / 481MB","CPUPerc":"0.09%","Container":"jellyfin","ID":"5ce208fda533","MemPerc":"4.17%","MemUsage":"409.3MiB / 9.587GiB","Name":"jellyfin","NetIO":"56.9MB / 427MB","PIDs":"23"}
    @@jellyfin_port
    7359/udp -> 0.0.0.0:7359
    8096/tcp -> 0.0.0.0:8096
    8096/tcp -> [::]:8096
    @@gpu
    busy 0
    vram_used 25083904
    vram_total 2147483648
    @@services
    opencode
    antigravity server
    @@t3port
    3783
    @@sessions
    []
    @@end
    """#

    static let sessionRowsJSON = #"""
    [{"run_id":"run:a:1","thread_id":"thread-a","status":"running","provider":"claudeAgent","provider_instance_id":"claudeAgent","requested_at":"2026-12-20T09:55:44.592Z","model_selection":"{\"instanceId\":\"claudeAgent\",\"model\":\"claude-opus-5-5\",\"options\":[{\"id\":\"effort\",\"value\":\"xhigh\"},{\"id\":\"fastMode\",\"value\":false}]}","started_at":"2026-12-20T09:55:44.632Z","title":"Fix A: prefix cache","runtime_mode":"full-access","branch":"fix/guard-keep-turn-boundary-rung","worktree_path":"/x"},
     {"run_id":"run:b:1","thread_id":"thread-b","status":"waiting","provider":"codex","provider_instance_id":null,"requested_at":"2026-12-20T07:53:00Z","model_selection":"{\"model\":\"claude-sonnet-4-5-20250929\",\"options\":{\"effort\":\"high\",\"fastMode\":true}}","started_at":null,"title":"  ","runtime_mode":"approval-required","branch":"main","worktree_path":null},
     {"run_id":"run:a:0","thread_id":"thread-a","status":"queued","requested_at":"2026-12-20T09:00:00Z","model_selection":null,"started_at":null,"title":"Fix A: prefix cache"}]
    """#

    static let gib: Double = 1_073_741_824
}

private func assertNoLimitLines(
    _ expr: @autoclosure () throws -> [UsageLimit],
    _ message: String,
    file: StaticString = #filePath,
    line: UInt = #line
) {
    XCTAssertThrowsError(try expr(), message, file: file, line: line) { error in
        XCTAssertEqual(error as? UsageParseError, .noLimitLines, "\(message): wrong error \(error)", file: file, line: line)
    }
}

// MARK: - 1. Claude /usage parser

final class ClaudeUsageParserTests: XCTestCase {
    func testFixtureAThisMacWeeklyAndFableAsPercentLeft() throws {
        let limits = try ClaudeUsageParser.parseEnvelope(UAH.claudeEnvelope(UAH.claudeTextA), now: UAH.now)
        XCTAssertEqual(limits.count, 2, "only the two 'Current week' lines are limits: \(limits.map(\.label))")
        guard limits.count == 2 else { return }

        let weekly = limits[0]
        XCTAssertEqual(weekly.label, "WEEKLY")
        XCTAssertEqual(weekly.title, "Weekly")
        XCTAssertEqual(weekly.leftPercent, 26, "74% used → 26% left")
        XCTAssertEqual(weekly.windowSeconds, 604_800)
        XCTAssertEqual(weekly.resetsAt, UAH.utc("2026-12-24T02:00:00Z"), "Dec 24 06:00 Indian/Mauritius")
        XCTAssertFalse(weekly.notStarted)
        XCTAssertEqual(weekly.severity, .low)
        XCTAssertEqual(weekly.severity.label, "▲ Low")

        let fable = limits[1]
        XCTAssertEqual(fable.label, "FABLE")
        XCTAssertEqual(fable.title, "Fable")
        XCTAssertEqual(fable.leftPercent, 9, "91% used → 9% left")
        XCTAssertEqual(fable.resetsAt, UAH.utc("2026-12-24T02:00:00Z"))
        XCTAssertEqual(fable.severity, .nearLimit)
        XCTAssertEqual(fable.severity.label, "● Near limit")
    }

    func testFixtureAContributionLinesAreNotLimits() throws {
        let limits = try ClaudeUsageParser.parseEnvelope(UAH.claudeEnvelope(UAH.claudeTextA), now: UAH.now)
        // "67% of your usage was at >150k context" must not surface as 67 used / 33 left.
        XCTAssertFalse(limits.contains { $0.leftPercent == 33 || $0.leftPercent == 67 })
        XCTAssertEqual(limits.map(\.label), ["WEEKLY", "FABLE"])
    }

    func testFixtureBHomeserverSessionNotStartedThenWeekly() throws {
        let limits = try ClaudeUsageParser.parseEnvelope(UAH.claudeEnvelope(UAH.claudeTextB), now: UAH.now)
        XCTAssertEqual(limits.count, 2)
        guard limits.count == 2 else { return }

        let session = limits[0]
        XCTAssertEqual(session.label, "SESSION")
        XCTAssertEqual(session.title, "Session")
        XCTAssertEqual(session.leftPercent, 100)
        XCTAssertTrue(session.notStarted)
        XCTAssertNil(session.resetsAt)
        XCTAssertEqual(session.windowSeconds, 18_000)
        XCTAssertNil(session.paceFraction(now: UAH.now))
        XCTAssertNil(session.countdown(now: UAH.now))

        let weekly = limits[1]
        XCTAssertEqual(weekly.label, "WEEKLY")
        XCTAssertEqual(weekly.leftPercent, 96)
        XCTAssertEqual(weekly.resetsAt, UAH.utc("2026-12-25T19:00:00Z"))
        XCTAssertTrue(weekly.note?.contains("day 2 of 7") ?? false, "note was \(String(describing: weekly.note))")
        XCTAssertEqual(weekly.severity, .normal)
        XCTAssertNil(weekly.severity.label)
    }

    func testReportedErrorEnvelopeThrows() {
        let data = UAH.claudeEnvelope("Claude AI usage limit reached", isError: true)
        XCTAssertThrowsError(try ClaudeUsageParser.parseEnvelope(data, now: UAH.now)) { error in
            guard case UsageParseError.reportedError = error else {
                return XCTFail("expected .reportedError, got \(error)")
            }
        }
    }

    func testNonJSONThrowsInvalidJSON() {
        let data = Data("Current week (all models): 74% used".utf8)
        XCTAssertThrowsError(try ClaudeUsageParser.parseEnvelope(data, now: UAH.now)) { error in
            XCTAssertEqual(error as? UsageParseError, .invalidJSON)
        }
    }

    func testGarbageResultThrowsNoLimitLinesNeverAWrongNumber() {
        assertNoLimitLines(
            try ClaudeUsageParser.parseEnvelope(UAH.claudeEnvelope("hello\nCurrent week: lots used"), now: UAH.now),
            "non-numeric usage"
        )
        assertNoLimitLines(
            try ClaudeUsageParser.parseEnvelope(UAH.claudeEnvelope("Current week (all models): 140% used"), now: UAH.now),
            "out-of-range usage"
        )
    }

    func testParseResetPhraseWithMinutesInZone() {
        XCTAssertEqual(
            ClaudeUsageParser.parseResetPhrase("resets Dec 24 at 6:30am (Indian/Mauritius)", now: UAH.now),
            UAH.utc("2026-12-24T02:30:00Z")
        )
    }

    func testParseResetPhraseTimeOnlyIsToday() {
        XCTAssertEqual(
            ClaudeUsageParser.parseResetPhrase("resets 7pm (UTC)", now: UAH.now),
            UAH.utc("2026-12-20T19:00:00Z")
        )
    }

    func testParseResetPhraseRollsYearForward() {
        XCTAssertEqual(
            ClaudeUsageParser.parseResetPhrase("resets Jan 2 at 12pm (UTC)", now: UAH.now),
            UAH.utc("2027-01-02T12:00:00Z")
        )
    }

    func testParseResetPhraseUnknownZoneIsNil() {
        XCTAssertNil(ClaudeUsageParser.parseResetPhrase("resets Dec 24 at 6am (Mars/Base)", now: UAH.now))
    }
}

// MARK: - 2. Antigravity parser

final class AntigravityUsageParserTests: XCTestCase {
    func testRealFixtureFourLimitsSessionBeforeWeeklyPerGroup() throws {
        let limits = try AntigravityUsageParser.parse(Data(UAH.agyJSON.utf8), now: UAH.now)
        XCTAssertEqual(limits.map(\.label), ["SESSION", "WEEKLY", "CLAUDE+GPT · SESSION", "CLAUDE+GPT · WEEKLY"])
        XCTAssertEqual(limits.map(\.title), ["Session", "Weekly", "Claude and GPT session", "Claude and GPT weekly"])
        XCTAssertEqual(limits.map(\.leftPercent), [97, 1, 100, 87], "remaining_fraction is already 'left'")
        XCTAssertEqual(limits.map(\.windowSeconds), [18_000, 604_800, 18_000, 604_800])
    }

    func testRealFixtureResetTimesAndNotStarted() throws {
        let limits = try AntigravityUsageParser.parse(Data(UAH.agyJSON.utf8), now: UAH.now)
        XCTAssertEqual(limits.count, 4)
        guard limits.count == 4 else { return }

        XCTAssertEqual(limits[0].resetsAt, UAH.utc("2026-12-20T13:04:35Z"))
        XCTAssertFalse(limits[0].notStarted)
        XCTAssertEqual(limits[1].resetsAt, UAH.utc("2026-12-21T07:31:09Z"))
        XCTAssertEqual(limits[1].severity, .nearLimit)
        XCTAssertEqual(limits[3].resetsAt, UAH.utc("2026-12-21T18:51:06Z"))

        // Claude+GPT 5h bucket has no reset_time: window not started.
        let c5 = limits[2]
        XCTAssertTrue(c5.notStarted)
        XCTAssertNil(c5.resetsAt)
        XCTAssertNil(c5.paceFraction(now: UAH.now))
        XCTAssertNil(c5.countdown(now: UAH.now))

        // Gemini 5h resets in 2h 52m 35s.
        XCTAssertEqual(limits[0].countdown(now: UAH.now), "2h 52m")
        XCTAssertEqual(limits[0].paceFraction(now: UAH.now) ?? -1, 10_355.0 / 18_000.0, accuracy: 1e-9)
    }

    func testEmptyResetTimeMeansNotStarted() throws {
        let json = #"""
        {"status":"SUCCESS","command":{"name":"usage","data":{"groups":[{"name":"Gemini Models","buckets":[{"id":"gemini-5h","name":"Five Hour Limit Remaining","window":"5h","remaining_fraction":1,"reset_time":""}]}]}}}
        """#
        let limits = try AntigravityUsageParser.parse(Data(json.utf8), now: UAH.now)
        XCTAssertEqual(limits.count, 1)
        XCTAssertEqual(limits.first?.leftPercent, 100)
        XCTAssertEqual(limits.first?.notStarted, true)
        XCTAssertNil(limits.first?.resetsAt)
        XCTAssertNil(limits.first?.countdown(now: UAH.now))
        XCTAssertNil(limits.first?.paceFraction(now: UAH.now))
    }

    func testErrorStatusThrows() {
        // Even with otherwise valid groups, a non-SUCCESS status must not yield numbers.
        let json = #"""
        {"status":"ERROR","response":"Gemini Models\tWeekly Limit Remaining\t1%\t2026-12-21T07:31:09Z\n","command":{"name":"usage","data":{"groups":[{"name":"Gemini Models","buckets":[{"id":"gemini-weekly","name":"Weekly Limit Remaining","window":"weekly","remaining_fraction":0.5,"reset_time":"2026-12-21T07:31:09Z"}]}]}}}
        """#
        XCTAssertThrowsError(try AntigravityUsageParser.parse(Data(json.utf8), now: UAH.now))
    }

    func testNoGroupsAndNoParsableResponseThrowsNoLimitLines() {
        let emptyGroups = #"""
        {"status":"SUCCESS","response":"nothing to report\n","command":{"name":"usage","data":{"groups":[]}}}
        """#
        assertNoLimitLines(try AntigravityUsageParser.parse(Data(emptyGroups.utf8), now: UAH.now), "empty groups")

        let noCommand = #"""
        {"status":"SUCCESS","response":"usage unavailable"}
        """#
        assertNoLimitLines(try AntigravityUsageParser.parse(Data(noCommand.utf8), now: UAH.now), "no command, prose response")
    }
}

// MARK: - 3. Pace & countdown

final class UsageMathTests: XCTestCase {
    private let now = UAH.now

    func testPaceFractionExamples() {
        let week = 7 * 86_400.0
        let halfWeek = now.addingTimeInterval(3 * 86_400 + 12 * 3600)
        XCTAssertEqual(UsageMath.paceFraction(resetsAt: halfWeek, windowSeconds: week, now: now) ?? -1, 0.5, accuracy: 1e-12)

        let in2h49 = now.addingTimeInterval(2 * 3600 + 49 * 60)
        XCTAssertEqual(UsageMath.paceFraction(resetsAt: in2h49, windowSeconds: 5 * 3600, now: now) ?? -1, 169.0 / 300.0, accuracy: 1e-9)
        XCTAssertEqual(UsageMath.paceFraction(resetsAt: in2h49, windowSeconds: 5 * 3600, now: now) ?? -1, 0.5633, accuracy: 1e-4)

        let in8d = now.addingTimeInterval(8 * 86_400)
        XCTAssertEqual(UsageMath.paceFraction(resetsAt: in8d, windowSeconds: week, now: now), 1.0, "clamped to 1")
    }

    func testPaceFractionNilCases() {
        let later = now.addingTimeInterval(3600)
        XCTAssertNil(UsageMath.paceFraction(resetsAt: nil, windowSeconds: 18_000, now: now))
        XCTAssertNil(UsageMath.paceFraction(resetsAt: later, windowSeconds: nil, now: now))
        XCTAssertNil(UsageMath.paceFraction(resetsAt: later, windowSeconds: 0, now: now))
        XCTAssertNil(UsageMath.paceFraction(resetsAt: later, windowSeconds: -18_000, now: now))
        XCTAssertNil(UsageMath.paceFraction(resetsAt: now, windowSeconds: 18_000, now: now), "resetsAt == now")
        XCTAssertNil(UsageMath.paceFraction(resetsAt: now.addingTimeInterval(-60), windowSeconds: 18_000, now: now))
    }

    func testCountdownFloorsEachUnit() {
        func cd(_ d: Int, _ h: Int, _ m: Int, _ s: Int = 0) -> String? {
            UsageMath.countdown(until: now.addingTimeInterval(TimeInterval(d * 86_400 + h * 3600 + m * 60 + s)), now: now)
        }
        XCTAssertEqual(cd(3, 15, 48), "3d 15h")
        XCTAssertEqual(cd(0, 21, 16, 30), "21h 16m")
        XCTAssertEqual(cd(0, 2, 49), "2h 49m")
        XCTAssertEqual(cd(1, 8, 2), "1d 8h")
        XCTAssertEqual(cd(0, 0, 45, 59), "45m")
        XCTAssertEqual(cd(0, 0, 0, 30), "<1m")
        XCTAssertNil(UsageMath.countdown(until: now.addingTimeInterval(-60), now: now), "past")
    }

    func testLimitCountdownAndPaceNilWhenNotStarted() {
        let limit = UsageLimit(
            id: "t.notstarted",
            label: "SESSION",
            title: "Session",
            leftPercent: 100,
            resetsAt: now.addingTimeInterval(2 * 3600),
            windowSeconds: 18_000,
            notStarted: true
        )
        XCTAssertNil(limit.countdown(now: now))
        XCTAssertNil(limit.paceFraction(now: now))

        let started = UsageLimit(
            id: "t.started",
            label: "SESSION",
            title: "Session",
            leftPercent: 60,
            resetsAt: now.addingTimeInterval(2 * 3600 + 49 * 60),
            windowSeconds: 18_000
        )
        XCTAssertEqual(started.countdown(now: now), "2h 49m")
        XCTAssertEqual(started.paceFraction(now: now) ?? -1, 169.0 / 300.0, accuracy: 1e-9)
    }

    func testSeverityThresholds() {
        XCTAssertEqual(LimitSeverity(leftPercent: 31), .normal)
        XCTAssertEqual(LimitSeverity(leftPercent: 30), .low)
        XCTAssertEqual(LimitSeverity(leftPercent: 11), .low)
        XCTAssertEqual(LimitSeverity(leftPercent: 10), .nearLimit)
        XCTAssertEqual(LimitSeverity(leftPercent: 0), .nearLimit)
    }
}

// MARK: - 4. Usage button indicator (lowest left per provider)

final class UsageIndicatorTests: XCTestCase {
    private func claudeA() throws -> [UsageLimit] {
        try ClaudeUsageParser.parseEnvelope(UAH.claudeEnvelope(UAH.claudeTextA), now: UAH.now)
    }

    private func agy() throws -> [UsageLimit] {
        try AntigravityUsageParser.parse(Data(UAH.agyJSON.utf8), now: UAH.now)
    }

    private func limit(_ id: String, _ title: String, _ left: Int) -> UsageLimit {
        UsageLimit(id: id, label: title.uppercased(), title: title, leftPercent: left, resetsAt: nil, windowSeconds: nil)
    }

    func testThisMacLowestPerProviderAndSeverity() throws {
        let claude = UsageIndicator.bar(provider: "Claude", limits: try claudeA(), refreshFailed: false)
        guard case .lowest(let c) = claude.state else { return XCTFail("claude: \(claude.state)") }
        XCTAssertEqual(c.title, "Fable", "Fable 9% is below weekly 26%")
        XCTAssertEqual(claude.fraction, 0.09, accuracy: 1e-9)
        XCTAssertEqual(claude.severity, .nearLimit)

        let antigravity = UsageIndicator.bar(provider: "Antigravity", limits: try agy(), refreshFailed: false)
        guard case .lowest(let a) = antigravity.state else { return XCTFail("agy: \(antigravity.state)") }
        XCTAssertEqual(a.id, "agy.gemini-weekly", "Gemini weekly 1% is the lowest of the four")
        XCTAssertEqual(antigravity.fraction, 0.01, accuracy: 1e-9)
        XCTAssertEqual(antigravity.severity, .nearLimit)
    }

    func testTooltipAndAccessibilityNameEachProvidersLowestLimit() throws {
        let bars = [
            UsageIndicator.bar(provider: "Claude", limits: try claudeA(), refreshFailed: false),
            UsageIndicator.bar(provider: "Antigravity", limits: try agy(), refreshFailed: false),
        ]
        XCTAssertEqual(UsageIndicator.tooltip(bars), "Claude Fable 9% left · Antigravity weekly 1% left")
        XCTAssertEqual(
            UsageIndicator.accessibilityLabel(bars),
            "Usage limits: Claude Fable 9% left, Antigravity weekly 1% left"
        )
    }

    func testSeverityFollowsTheLowestLimitAtTheThresholds() {
        func sev(_ left: Int) -> LimitSeverity? {
            UsageIndicator.bar(
                provider: "P",
                limits: [limit("a", "Weekly", 80), limit("b", "Session", left)],
                refreshFailed: false
            ).severity
        }
        XCTAssertEqual(sev(31), .normal, "> 30% left is neutral")
        XCTAssertEqual(sev(30), .low, "≤ 30% left is amber")
        XCTAssertEqual(sev(11), .low)
        XCTAssertEqual(sev(10), .nearLimit, "≤ 10% left is red")
        XCTAssertEqual(sev(0), .nearLimit)
    }

    func testTieKeepsTheFirstListedLimitAndNamesKeepModelCapitals() {
        let bar = UsageIndicator.bar(
            provider: "Antigravity",
            limits: [limit("x", "Claude and GPT weekly", 40), limit("y", "Weekly", 40)],
            refreshFailed: false
        )
        XCTAssertEqual(bar.phrase, "Antigravity Claude and GPT weekly 40% left")
        XCTAssertEqual(bar.severity, .normal)
        XCTAssertEqual(UsageIndicator.limitName(limit("s", "Session", 1)), "session")
        XCTAssertEqual(UsageIndicator.limitName(limit("f", "Fable", 1)), "Fable")
    }

    func testThisMacHasClaudeThenAntigravity() throws {
        let bars = UsageIndicator.bars(
            for: .local,
            claude: UsageSource(limits: try claudeA(), refreshFailed: false),
            antigravity: UsageSource(limits: try agy(), refreshFailed: false),
            hostUnreachable: true  // ignored for This Mac
        )
        XCTAssertEqual(bars.map(\.provider), ["Claude", "Antigravity"], "top = Claude, bottom = Antigravity")
        XCTAssertEqual(bars.map(\.severity), [.nearLimit, .nearLimit])
        XCTAssertEqual(UsageIndicator.tooltip(bars), "Claude Fable 9% left · Antigravity weekly 1% left")
    }

    func testHomeserverIsASingleClaudeBar() throws {
        // homeserver: session not started (100% left), weekly 96% left. Antigravity data is never shown for it.
        let limits = try ClaudeUsageParser.parseEnvelope(UAH.claudeEnvelope(UAH.claudeTextB), now: UAH.now)
        let bars = UsageIndicator.bars(
            for: .remote("homeserver"),
            claude: UsageSource(limits: limits, refreshFailed: false),
            antigravity: UsageSource(limits: try agy(), refreshFailed: false),
            hostUnreachable: false
        )
        XCTAssertEqual(bars.map(\.provider), ["Claude"])
        XCTAssertEqual(bars[0].severity, .normal)
        XCTAssertEqual(bars[0].fraction, 0.96, accuracy: 1e-9)
        XCTAssertEqual(UsageIndicator.tooltip(bars), "Claude weekly 96% left")
        XCTAssertEqual(UsageIndicator.accessibilityLabel(bars), "Usage limits: Claude weekly 96% left")

        let unreachable = UsageIndicator.bars(
            for: .remote("homeserver"),
            claude: UsageSource(limits: limits, refreshFailed: false),
            antigravity: UsageSource(limits: nil, refreshFailed: false),
            hostUnreachable: true
        )
        XCTAssertEqual(unreachable.map(\.state), [.unavailable], "unreachable host: empty grey bar")
        XCTAssertEqual(UsageIndicator.tooltip(unreachable), "Claude unavailable")
    }

    func testUnavailableAndStaleShowAnEmptyGreyBar() throws {
        // A failed refresh hides the older cached value instead of showing it as current.
        let stale = UsageIndicator.bar(provider: "Claude", limits: try claudeA(), refreshFailed: true)
        XCTAssertEqual(stale.state, .unavailable)
        XCTAssertEqual(stale.fraction, 0)
        XCTAssertNil(stale.severity)
        XCTAssertFalse(stale.isAvailable)
        XCTAssertEqual(stale.phrase, "Claude unavailable")

        let never = UsageIndicator.bar(provider: "Antigravity", limits: nil, refreshFailed: true)
        XCTAssertEqual(never.state, .unavailable)

        let unreachable = UsageIndicator.bar(
            provider: "Claude", limits: try claudeA(), refreshFailed: false, hostUnreachable: true
        )
        XCTAssertEqual(unreachable.state, .unavailable)

        let empty = UsageIndicator.bar(provider: "Claude", limits: [], refreshFailed: false)
        XCTAssertEqual(empty.state, .unavailable)

        let checking = UsageIndicator.bar(provider: "Claude", limits: nil, refreshFailed: false)
        XCTAssertEqual(checking.state, .checking)
        XCTAssertEqual(checking.fraction, 0)
        XCTAssertNil(checking.severity)
        XCTAssertEqual(checking.phrase, "Claude checking…")

        let mixed = [stale, UsageIndicator.bar(provider: "Antigravity", limits: try agy(), refreshFailed: false)]
        XCTAssertEqual(UsageIndicator.tooltip(mixed), "Claude unavailable · Antigravity weekly 1% left")
        XCTAssertEqual(UsageIndicator.accessibilityLabel(mixed), "Usage limits: Claude unavailable, Antigravity weekly 1% left")
        XCTAssertEqual(UsageIndicator.tooltip([]), "Usage limits unavailable")
    }
}

// MARK: - 5. Homeserver stats parser

final class RemoteProbeTests: XCTestCase {
    func testParsesRealHomeserverOutput() {
        let s = RemoteProbe.parse(UAH.homeserverProbe)
        XCTAssertEqual(s.cores, 4)
        XCTAssertEqual(s.cpuShortName, "Ryzen 3 3200U")
        XCTAssertEqual(s.cpuFamily, "Ryzen 3")
        XCTAssertEqual(s.igpuName, "VEGA")
        XCTAssertEqual(s.memTotalMB, 9817)
        XCTAssertEqual(s.memUsedMB, 2700, "used = total - available")
        XCTAssertEqual(s.load1 ?? -1, 0.05, accuracy: 1e-9)
        XCTAssertEqual(s.diskUsedGB, 55)
        XCTAssertEqual(s.diskTotalGB, 116)
        XCTAssertEqual(s.uptime, "up 5d 17h")

        XCTAssertNotNil(s.jellyfin)
        if let jf = s.jellyfin {
            let expected = UInt64(409.3 * 1_048_576)
            XCTAssertLessThanOrEqual(abs(Int64(jf.memBytes) - Int64(expected)), 1, "memBytes \(jf.memBytes) vs \(expected)")
            XCTAssertEqual(jf.memPercent, 4.17, accuracy: 1e-9)
            XCTAssertEqual(jf.cpuPercent, 0.09, accuracy: 1e-9)
        }
        XCTAssertEqual(s.jellyfinActivity, "idle")
        XCTAssertEqual(s.jellyfinPort, 8096)

        XCTAssertEqual(s.gpu?.busyPercent, 0)
        XCTAssertEqual(s.gpu?.vramUsedBytes, 25_083_904)
        XCTAssertEqual(s.gpu?.vramTotalBytes, 2_147_483_648)

        XCTAssertEqual(s.services, ["opencode", "antigravity server"])
        XCTAssertEqual(s.t3Port, 3783)
        XCTAssertNotNil(s.sessionRows, "[] means zero running, not a failed query")
        XCTAssertEqual(s.sessionRows, [])

        XCTAssertEqual(HostSpec.remote(s), "Ryzen 3 · 9.6 GB")
    }

    func testEmptyOutputLeavesEverythingNil() {
        let s = RemoteProbe.parse("")
        XCTAssertNil(s.cores)
        XCTAssertNil(s.cpuModel)
        XCTAssertNil(s.cpuShortName)
        XCTAssertNil(s.cpuFamily)
        XCTAssertNil(s.igpuName)
        XCTAssertNil(s.memTotalMB)
        XCTAssertNil(s.memUsedMB)
        XCTAssertNil(s.load1)
        XCTAssertNil(s.diskUsedGB)
        XCTAssertNil(s.diskTotalGB)
        XCTAssertNil(s.uptime)
        XCTAssertNil(s.jellyfin)
        XCTAssertNil(s.jellyfinActivity)
        XCTAssertNil(s.jellyfinPort)
        XCTAssertNil(s.gpu)
        XCTAssertEqual(s.services, [])
        XCTAssertNil(s.t3Port)
        XCTAssertNil(s.sessionRows, "no @@sessions section → query failed (nil), not []")
    }

    func testSessionsQueryErrorIsNilNotEmpty() {
        let text = UAH.homeserverProbe.replacingOccurrences(
            of: "@@sessions\n[]\n",
            with: "@@sessions\n{\"error\": \"OperationalError\"}\n"
        )
        XCTAssertNotEqual(text, UAH.homeserverProbe, "fixture substitution applied")
        let s = RemoteProbe.parse(text)
        XCTAssertNil(s.sessionRows)
        XCTAssertEqual(s.cores, 4, "other sections still parse")
        XCTAssertEqual(s.t3Port, 3783)
    }

    func testMissingSectionsLeaveTheirFieldsNil() {
        // Jellyfin not running, no AMD GPU sysfs, T3 server down.
        let text = """
        @@nproc
        4
        @@jellyfin
        @@jellyfin_port
        @@gpu
        @@services
        @@t3port

        @@end
        """
        let s = RemoteProbe.parse(text)
        XCTAssertEqual(s.cores, 4)
        XCTAssertNil(s.jellyfin)
        XCTAssertNil(s.jellyfinActivity)
        XCTAssertNil(s.jellyfinPort)
        XCTAssertNil(s.gpu)
        XCTAssertEqual(s.services, [])
        XCTAssertNil(s.t3Port)
        XCTAssertNil(s.memTotalMB)
        XCTAssertNil(s.sessionRows)
    }

    func testParsesMemorySwapAndProcStat() {
        let probe = UAH.homeserverProbe.replacingOccurrences(
            of: "@@df\n",
            with: "@@stat\ncpu  2255 34 2290 22625563 6290 127 456 0 0 0\n@@df\n"
        )
        let s = RemoteProbe.parse(probe)
        XCTAssertEqual(s.memTotalMB, 9817)
        XCTAssertEqual(s.memUsedMB, 2700, "used = total - available")
        XCTAssertEqual(s.memAvailableMB, 7117)
        XCTAssertEqual(s.memFreeMB, 448)
        XCTAssertEqual(s.memCacheMB, 9817 - 2700 - 448, "cache = what is neither used nor free, so the bar sums to total")
        XCTAssertEqual(s.swapTotalMB, 4095)
        XCTAssertEqual(s.swapUsedMB, 575)
        XCTAssertEqual(s.cpuTimes, CPUTimes(user: 2255, nice: 34, system: 2290, idle: 22_625_563,
                                            iowait: 6290, irq: 127, softirq: 456, steal: 0))
        XCTAssertNil(RemoteProbe.parse(UAH.homeserverProbe).cpuTimes, "no @@stat section: no CPU times")
    }

    func testProbeReadsProcStatReadOnly() {
        XCTAssertTrue(RemoteProbe.script.contains("head -n 1 /proc/stat"))
    }

    func testCompactUptimeAndDockerBytes() {
        XCTAssertEqual(RemoteProbe.compactUptime("up 3 hours, 2 minutes"), "up 3h 2m")
        XCTAssertEqual(RemoteProbe.compactUptime("up 1 week, 2 days, 3 hours"), "up 9d 3h")
        XCTAssertEqual(RemoteProbe.parseDockerBytes("1.5GiB"), 1_610_612_736)
    }

    func testProbeScriptIsReadOnly() throws {
        let script = RemoteProbe.script
        XCTAssertFalse(script.contains("rm "), "script must not delete files")
        XCTAssertFalse(script.contains("kill"), "script must not contain 'kill'")
        XCTAssertFalse(script.contains("docker restart"))
        XCTAssertFalse(script.contains("docker stop"))

        // No redirection into a file under the home directory (redirects to /dev/null are fine).
        let homeRedirect = try NSRegularExpression(
            pattern: #">>?\s*["']?(~|\$HOME|\$\{HOME\}|/home/|/root/|/Users/)"#
        )
        let range = NSRange(script.startIndex..., in: script)
        let hits = homeRedirect.matches(in: script, range: range).map { (script as NSString).substring(with: $0.range) }
        XCTAssertEqual(hits, [], "redirect into home: \(hits)")
        XCTAssertTrue(script.contains(">/dev/null"), "sanity: /dev/null redirects exist and are allowed")

        // SQLite must be opened read-only (URI mode, so mode=ro actually applies).
        XCTAssertTrue(script.contains("mode=ro"))
        for line in script.components(separatedBy: .newlines) where line.contains("sqlite3.connect(") {
            XCTAssertTrue(line.contains("mode=ro"), "connect without mode=ro: \(line)")
            XCTAssertTrue(line.contains("uri=True"), "mode=ro needs uri=True: \(line)")
        }
    }
}

// MARK: - 5b. Remote CPU use and traces

final class RemoteHistoryTests: XCTestCase {
    private func times(busy: UInt64, idle: UInt64, iowait: UInt64 = 0) -> CPUTimes {
        CPUTimes(user: busy, nice: 0, system: 0, idle: idle, iowait: iowait)
    }

    func testCPUTimesParse() {
        XCTAssertEqual(CPUTimes.parse("cpu  10 1 5 100"), CPUTimes(user: 10, nice: 1, system: 5, idle: 100))
        XCTAssertNil(CPUTimes.parse("cpu0 10 1 5 100"), "per-core lines are not the aggregate")
        XCTAssertNil(CPUTimes.parse("cpu  10 x 5 100"))
        XCTAssertNil(CPUTimes.parse("intr 1 2 3"))
    }

    func testCPUUsageBetweenSamples() throws {
        let a = CPUTimes(user: 100, nice: 0, system: 50, idle: 800, iowait: 50)
        let b = CPUTimes(user: 130, nice: 10, system: 60, idle: 880, iowait: 60, irq: 5, softirq: 5)
        // Δ: user 30, nice 10, system 10, idle 80, iowait 10, irq 5, softirq 5 → total 150.
        let u = try XCTUnwrap(CPUUsage.between(a, b))
        XCTAssertEqual(u.busy, 60.0 / 150 * 100, accuracy: 1e-9, "busy excludes idle and iowait")
        XCTAssertEqual(u.user, 40.0 / 150 * 100, accuracy: 1e-9)
        XCTAssertEqual(u.system, 20.0 / 150 * 100, accuracy: 1e-9)
        XCTAssertEqual(u.iowait, 10.0 / 150 * 100, accuracy: 1e-9)
        XCTAssertNil(CPUUsage.between(b, a), "counters went backwards (reboot)")
        XCTAssertNil(CPUUsage.between(a, a), "no time passed")
    }

    func testHistoryNeedsTwoClosePollsForCPU() {
        var h = RemoteHostHistory()
        let t0 = UAH.now
        var s = RemoteHostStats(load1: 0.3, cpuTimes: times(busy: 0, idle: 0), gpu: IGPUStats(busyPercent: 12))
        s.jellyfin = JellyfinStats(memBytes: 1, memPercent: 1, cpuPercent: 4.5)
        h.record(s, at: t0)
        XCTAssertNil(h.latestCPU, "one sample has no CPU %")
        XCTAssertEqual(h.cpu, [])
        XCTAssertEqual(h.igpu, [12], "point samples plot from the first poll")
        XCTAssertEqual(h.jellyfinCPU, [4.5])
        XCTAssertEqual(h.load, [0.3])

        s.cpuTimes = times(busy: 25, idle: 75)
        h.record(s, at: t0.addingTimeInterval(10))
        XCTAssertEqual(h.latestCPU?.busy ?? -1, 25, accuracy: 1e-9)
        XCTAssertEqual(h.cpu, [25])

        // After a long gap (HUD closed) the next poll is a new baseline, not one long average.
        s.cpuTimes = times(busy: 1025, idle: 1075)
        h.record(s, at: t0.addingTimeInterval(10 + 3600))
        XCTAssertNil(h.latestCPU)
        XCTAssertEqual(h.cpu, [25])
        s.cpuTimes = times(busy: 1035, idle: 1165)
        h.record(s, at: t0.addingTimeInterval(10 + 3600 + 10))
        XCTAssertEqual(h.latestCPU?.busy ?? -1, 10, accuracy: 1e-9)
        XCTAssertEqual(h.cpu, [25, 10])
    }

    func testSlowPollIntervalsStillYieldCPUPercent() {
        // At a 120 s poll interval the default 60 s gap limit would never pair two polls.
        XCTAssertEqual(RemoteHostHistory.maxGap(forPollInterval: 5), 60)
        XCTAssertEqual(RemoteHostHistory.maxGap(forPollInterval: 120), 300)
        var h = RemoteHostHistory()
        let gap = RemoteHostHistory.maxGap(forPollInterval: 120)
        h.record(RemoteHostStats(cpuTimes: times(busy: 0, idle: 0)), at: UAH.now, maxGap: gap)
        h.record(RemoteHostStats(cpuTimes: times(busy: 30, idle: 70)), at: UAH.now.addingTimeInterval(120), maxGap: gap)
        XCTAssertEqual(h.latestCPU?.busy ?? -1, 30, accuracy: 1e-9)

        var strict = RemoteHostHistory()
        strict.record(RemoteHostStats(cpuTimes: times(busy: 0, idle: 0)), at: UAH.now)
        strict.record(RemoteHostStats(cpuTimes: times(busy: 30, idle: 70)), at: UAH.now.addingTimeInterval(120))
        XCTAssertNil(strict.latestCPU, "default gap limit: 120 s apart is a new baseline")
    }

    func testHistoryKeepsFiveMinutesOfFiveSecondPolls() {
        XCTAssertEqual(RemoteHostHistory.capacity, 60, "5 min at one point per 5 s")
        var h = RemoteHostHistory()
        for i in 0..<75 {
            h.record(RemoteHostStats(gpu: IGPUStats(busyPercent: i)), at: UAH.now.addingTimeInterval(Double(i) * 5))
        }
        XCTAssertEqual(h.igpu.count, 60)
        XCTAssertEqual(h.igpu.first, 15)
        XCTAssertEqual(h.igpu.last, 74)
    }
}

// MARK: - 6. T3 sessions mapping

final class T3SessionMapperTests: XCTestCase {
    private func mapped() throws -> [T3Session] {
        let rows = try JSONDecoder().decode([T3SessionRow].self, from: Data(UAH.sessionRowsJSON.utf8))
        XCTAssertEqual(rows.count, 3)
        return T3SessionMapper.map(rows)
    }

    func testNewestFirstOneEntryPerThread() throws {
        let sessions = try mapped()
        XCTAssertEqual(sessions.count, 2, "thread-a appears once")
        guard sessions.count == 2 else { return }
        XCTAssertEqual(sessions[0].title, "Fix A: prefix cache")
        XCTAssertEqual(sessions[0].status, "running", "thread-a keeps the 09:55 run, not the older queued one")
        XCTAssertEqual(sessions[1].status, "waiting")
    }

    func testThreadAFields() throws {
        let sessions = try mapped()
        guard let a = sessions.first else { return XCTFail("no sessions") }
        XCTAssertEqual(a.model, "Opus 5.5")
        XCTAssertEqual(a.effort, "xhigh")
        XCTAssertFalse(a.fastMode)
        XCTAssertEqual(a.runtimeMode, "full-access")
        XCTAssertEqual(a.branch, "fix/guard-keep-turn-boundary-rung")
        XCTAssertEqual(a.elapsed(now: UAH.now), "16m")
    }

    func testThreadBFields() throws {
        let sessions = try mapped()
        guard sessions.count == 2 else { return XCTFail("expected 2 sessions") }
        let b = sessions[1]
        XCTAssertEqual(b.model, "Sonnet 4.5", "date suffix dropped")
        XCTAssertEqual(b.effort, "high")
        XCTAssertTrue(b.fastMode)
        XCTAssertEqual(b.title, "Untitled thread", "blank title")
        XCTAssertEqual(b.specTail, ["high", "fast", "approval-required", "main"])
        XCTAssertEqual(b.elapsed(now: UAH.now), "2h 19m", "falls back to requested_at when started_at is null")
    }

    func testModelDisplayName() {
        XCTAssertEqual(T3SessionMapper.modelDisplayName("claude-opus-5-5"), "Opus 5.5")
        XCTAssertEqual(T3SessionMapper.modelDisplayName("claude-fable-5-2[1m]"), "Fable 5.2")
        XCTAssertEqual(T3SessionMapper.modelDisplayName("gpt-5.5-codex"), "gpt-5.5-codex")
    }

    private func session(_ id: String, model: String?, effort: String?) -> T3Session {
        T3Session(
            id: id, title: id, status: "running", model: model, effort: effort, fastMode: false,
            runtimeMode: nil, branch: nil, provider: nil, startedAt: nil
        )
    }

    func testStripSummaryDedupesModelsAndEfforts() {
        let sessions = [
            session("a", model: "Opus 5.5", effort: "xhigh"),
            session("b", model: "Opus 5.5", effort: "high"),
            session("c", model: "Opus 5.5", effort: "xhigh"),
        ]
        let s = T3SessionMapper.stripSummary(sessions)
        XCTAssertEqual(s.title, "3 sessions")
        XCTAssertEqual(s.detail, "Opus 5.5 · high, xhigh", "each effort once, low → high order")
        XCTAssertTrue(s.hasSessions)
    }

    func testStripSummarySeveralModelsMostUsedFirst() throws {
        // Fixture: Opus 5.5 · xhigh (running) and Sonnet 4.5 · high (waiting), one each: list order.
        let fixture = T3SessionMapper.stripSummary(try mapped())
        XCTAssertEqual(fixture.title, "2 sessions")
        XCTAssertEqual(fixture.detail, "Opus 5.5 · xhigh / Sonnet 4.5 · high")

        let sessions = [
            session("a", model: "Sonnet 5.5", effort: "medium"),
            session("b", model: "Opus 5.5", effort: "max"),
            session("c", model: "Opus 5.5", effort: "low"),
            session("d", model: nil, effort: "high"),
            session("e", model: "  ", effort: nil),
        ]
        XCTAssertEqual(
            T3SessionMapper.stripSummary(sessions).detail,
            "Opus 5.5 · low, max / Sonnet 5.5 · medium / high",
            "Opus has two sessions so leads; model-less sessions add only their effort"
        )
    }

    func testStripSummarySingularAndEmpty() {
        let one = T3SessionMapper.stripSummary([session("a", model: "Opus 5.5", effort: nil)])
        XCTAssertEqual(one.title, "1 session")
        XCTAssertEqual(one.detail, "Opus 5.5")

        let none = T3SessionMapper.stripSummary([])
        XCTAssertEqual(none.title, "No running sessions")
        XCTAssertEqual(none.detail, "")
        XCTAssertFalse(none.hasSessions)
    }

    func testStripSummaryEffortsAreCaseInsensitive() {
        let sessions = [
            session("a", model: "Opus 5.5", effort: "High"),
            session("b", model: "Opus 5.5", effort: "high"),
            session("c", model: "Opus 5.5", effort: "XHIGH"),
        ]
        XCTAssertEqual(T3SessionMapper.stripSummary(sessions).detail, "Opus 5.5 · High, XHIGH")
    }

    // A thread whose own run ended while its subagents still work (T3: "Waiting · 1 active agent").

    func testThreadWaitingOnSubagentsIsAWorkingSession() throws {
        let rows = [
            T3SessionRow(
                run_id: "run:c:1", thread_id: "thread-c", status: T3SessionsQuery.subagentsStatus,
                model_selection: #"{"model":"claude-opus-5-5","options":[{"id":"effort","value":"xhigh"}]}"#,
                started_at: "2026-12-20T10:06:00Z", title: "MLXMonitor: usage button", active_subagents: "1"
            ),
            T3SessionRow(
                run_id: "run:d:1", thread_id: "thread-d", status: T3SessionsQuery.subagentsStatus,
                started_at: "2026-12-20T09:12:00Z", title: "Fan out", active_subagents: "3"
            ),
        ]
        let sessions = T3SessionMapper.map(rows)
        XCTAssertEqual(sessions.count, 2)
        guard sessions.count == 2 else { return }
        let c = sessions[0]
        XCTAssertTrue(c.isWaitingOnSubagents)
        XCTAssertTrue(c.isWorking, "green dot")
        XCTAssertFalse(c.isRunning)
        XCTAssertEqual(c.activeSubagents, 1)
        XCTAssertEqual(c.elapsedLabel(now: UAH.now), "1 agent · 6m")
        XCTAssertEqual(sessions[1].elapsedLabel(now: UAH.now), "3 agents · 1h 0m")
        XCTAssertEqual(T3SessionMapper.stripSummary(sessions).title, "2 sessions")
        XCTAssertEqual(T3SessionMapper.stripSummary(sessions).detail, "Opus 5.5 · xhigh")
    }

    func testOwnInFlightRunWinsOverSubagentsRow() {
        let rows = [
            T3SessionRow(run_id: "run:c:1", thread_id: "thread-c", status: T3SessionsQuery.subagentsStatus,
                         started_at: "2026-12-20T09:00:00Z", title: "T", active_subagents: "1"),
            T3SessionRow(run_id: "run:c:2", thread_id: "thread-c", status: "running",
                         started_at: "2026-12-20T10:00:00Z", title: "T"),
        ]
        let sessions = T3SessionMapper.map(rows)
        XCTAssertEqual(sessions.count, 1, "one entry per thread")
        XCTAssertEqual(sessions.first?.status, "running")
        XCTAssertEqual(T3SessionMapper.statusRank("queued") < T3SessionMapper.statusRank(T3SessionsQuery.subagentsStatus), true)
    }

    func testSessionsQueryIsReadOnlyAndFiltersInFlightStatuses() throws {
        for sql in [T3SessionsQuery.sql, T3SessionsQuery.subagentSQL] {
            XCTAssertTrue(
                sql.trimmingCharacters(in: .whitespacesAndNewlines).uppercased().hasPrefix("SELECT"),
                "query must be a SELECT"
            )
            for keyword in ["INSERT", "UPDATE", "DELETE", "CREATE", "PRAGMA", "DROP", "ALTER", "REPLACE", "ATTACH"] {
                let re = try NSRegularExpression(pattern: "\\b\(keyword)\\b", options: [.caseInsensitive])
                XCTAssertNil(
                    re.firstMatch(in: sql, range: NSRange(sql.startIndex..., in: sql)),
                    "query contains write keyword \(keyword)"
                )
            }
        }

        func statuses(_ sql: String) throws -> Set<String> {
            let inClause = try NSRegularExpression(pattern: #"status\s+IN\s*\(([^)]*)\)"#, options: [.caseInsensitive])
            guard let m = inClause.firstMatch(in: sql, range: NSRange(sql.startIndex..., in: sql)) else {
                XCTFail("no status IN (...) filter")
                return []
            }
            let list = (sql as NSString).substring(with: m.range(at: 1))
            return Set(
                list.split(separator: ",").map {
                    $0.trimmingCharacters(in: .whitespacesAndNewlines).trimmingCharacters(in: CharacterSet(charactersIn: "'\""))
                }
            )
        }
        XCTAssertEqual(try statuses(T3SessionsQuery.sql), ["queued", "preparing", "starting", "running", "waiting"])
        XCTAssertEqual(
            try statuses(T3SessionsQuery.subagentSQL), ["pending", "running", "waiting"],
            "live subagents only: a parked idle child holds nothing open"
        )
    }

    func testRemoteProbeRunsTheSubagentQueryBestEffort() {
        let py = RemoteProbe.sessionsPython
        XCTAssertTrue(py.contains("orchestration_v2_projection_subagents"))
        guard let base = py.range(of: "orchestration_v2_projection_runs r"),
              let extra = py.range(of: "orchestration_v2_projection_subagents a") else {
            return XCTFail("both queries expected")
        }
        XCTAssertLessThan(base.lowerBound, extra.lowerBound, "base query first")
        let between = py[base.upperBound..<extra.lowerBound]
        XCTAssertTrue(between.contains("try:"), "the subagent query has its own try, so an older T3 keeps the base rows")
    }
}

// MARK: - 6b. Sessions strip state

final class SessionsStripStateTests: XCTestCase {
    private let mapped = T3SessionMapper.map([
        T3SessionRow(run_id: "r1", thread_id: "a", status: "running",
                     model_selection: #"{"model":"claude-opus-5-5","options":{"effort":"high"}}"#,
                     started_at: "2026-12-20T10:00:00Z", title: "A"),
        T3SessionRow(run_id: "r2", thread_id: "b", status: "running",
                     model_selection: #"{"model":"claude-opus-5-5","options":{"effort":"xhigh"}}"#,
                     started_at: "2026-12-20T09:00:00Z", title: "B"),
    ])

    func testLocalCurrent() {
        let s = SessionsStripState(sessions: mapped, isRemote: false, updatedAt: UAH.now, failed: false)
        XCTAssertEqual(s.title, "2 sessions")
        XCTAssertTrue(s.showsWorkingDot)
        XCTAssertTrue(s.canExpand)
        XCTAssertEqual(s.detail(now: UAH.now, expanded: false), "Opus 5.5 · high, xhigh")
        XCTAssertEqual(s.detail(now: UAH.now, expanded: true), "T3")
        XCTAssertEqual(s.accessibilityLabel(now: UAH.now, expanded: false), "2 sessions, Opus 5.5, high, xhigh")
        XCTAssertEqual(s.helpText(now: UAH.now), "2 sessions · T3\nOpus 5.5 · high, xhigh")
    }

    func testEmptyLocalCannotExpand() {
        let s = SessionsStripState(sessions: [], isRemote: false, updatedAt: UAH.now, failed: false)
        XCTAssertEqual(s.title, "No running sessions")
        XCTAssertFalse(s.showsWorkingDot, "grey dot when none")
        XCTAssertFalse(s.canExpand)
        XCTAssertEqual(s.detail(now: UAH.now, expanded: false), "")
        XCTAssertEqual(s.accessibilityLabel(now: UAH.now, expanded: false), "No running sessions")
    }

    func testRemoteEmptyExpandsToServicesAndNamesItsT3() {
        let s = SessionsStripState(
            sessions: [], services: ["opencode", "antigravity server"], isRemote: true, t3Port: 3783,
            updatedAt: UAH.now, failed: false
        )
        XCTAssertTrue(s.canExpand, "the 'also up' line unfolds")
        XCTAssertEqual(s.detail(now: UAH.now, expanded: true), "T3 :3783")
        let noT3 = SessionsStripState(sessions: [], isRemote: true, updatedAt: UAH.now, failed: false)
        XCTAssertEqual(noT3.detail(now: UAH.now, expanded: true), "T3 not running")
        XCTAssertFalse(noT3.canExpand)
    }

    func testCheckingAndUnavailable() {
        let checking = SessionsStripState(sessions: nil, isRemote: false, updatedAt: nil, failed: false)
        XCTAssertEqual(checking.title, "Sessions")
        XCTAssertEqual(checking.detail(now: UAH.now, expanded: false), "checking…")
        XCTAssertFalse(checking.canExpand)
        XCTAssertFalse(checking.showsWorkingDot)

        let unavailable = SessionsStripState(sessions: nil, isRemote: true, updatedAt: nil, failed: true)
        XCTAssertEqual(unavailable.detail(now: UAH.now, expanded: false), "unavailable")
        XCTAssertEqual(unavailable.helpText(now: UAH.now), "Sessions: unavailable")
    }

    func testStaleListKeepsCountButGreyDotAndLastSeen() {
        let stale = SessionsStripState(
            sessions: mapped, isRemote: false, updatedAt: UAH.now.addingTimeInterval(-300), failed: true
        )
        XCTAssertEqual(stale.title, "2 sessions")
        XCTAssertFalse(stale.showsWorkingDot, "stale: grey dot")
        XCTAssertEqual(stale.detail(now: UAH.now, expanded: false), "Opus 5.5 · high, xhigh · last seen 5m ago")
        XCTAssertEqual(
            stale.accessibilityLabel(now: UAH.now, expanded: false),
            "2 sessions, Opus 5.5, high, xhigh, last seen 5m ago"
        )
    }

    func testUnreachableHost() {
        let lastSeen = UAH.now.addingTimeInterval(-7200)
        let withList = SessionsStripState(
            sessions: mapped, isRemote: true, t3Port: 3783, updatedAt: lastSeen, failed: false,
            unreachableSince: .some(lastSeen)
        )
        XCTAssertEqual(withList.title, "2 sessions")
        XCTAssertFalse(withList.showsWorkingDot)
        XCTAssertEqual(withList.detail(now: UAH.now, expanded: false), "Opus 5.5 · high, xhigh · unreachable · last seen 2h ago")

        let never = SessionsStripState(
            sessions: nil, isRemote: true, updatedAt: nil, failed: false, unreachableSince: .some(nil)
        )
        XCTAssertEqual(never.detail(now: UAH.now, expanded: false), "unreachable · last seen never")
        XCTAssertFalse(never.canExpand)
    }
}

// MARK: - 7. Fan detection

final class FanDetectionTests: XCTestCase {
    func testSMCCountWins() {
        XCTAssertFalse(FanDetection.hasFans(smcFanCount: 0, productName: "MacBook Pro (14-inch, M4 Pro)", modelIdentifier: "Mac16,8"))
        XCTAssertTrue(FanDetection.hasFans(smcFanCount: 2, productName: "MacBook Air (13-inch, M4, 2025)", modelIdentifier: "Mac16,12"))
    }

    func testProductNameFallback() {
        XCTAssertFalse(FanDetection.hasFans(smcFanCount: nil, productName: "MacBook Air (13-inch, M4, 2025)", modelIdentifier: nil))
        XCTAssertTrue(FanDetection.hasFans(smcFanCount: nil, productName: "MacBook Pro (14-inch, M4 Pro)", modelIdentifier: nil))
    }

    func testModelIdentifierFallback() {
        XCTAssertFalse(FanDetection.hasFans(smcFanCount: nil, productName: nil, modelIdentifier: "Mac16,12"))
        XCTAssertFalse(FanDetection.hasFans(smcFanCount: nil, productName: nil, modelIdentifier: "MacBookAir10,1"))
        XCTAssertTrue(FanDetection.hasFans(smcFanCount: nil, productName: nil, modelIdentifier: "Mac15,8"))
    }

    func testUnknownHardwareKeepsFansRow() {
        XCTAssertTrue(FanDetection.hasFans(smcFanCount: nil, productName: nil, modelIdentifier: nil))
    }
}

// MARK: - 8. Inkling filtering by RAM, default model, parallel capacity

final class ModelCatalogRAMTests: XCTestCase {
    private let inklingRepos = ["thinkingmachines/Inkling-2-Mini", "OpenUncensored/Inkling-2-Mini-Uncensored"]

    func testInklingHiddenBelow32GB() {
        for ram in [16.0, 24.0, 31.9] {
            let entries = ModelCatalogBuilder.build(from: nil, loadedModelName: nil, totalRamGB: ram)
            XCTAssertFalse(entries.contains { $0.repo.contains("Inkling") }, "\(ram) GB offers Inkling: \(entries.map(\.repo))")
            XCTAssertEqual(entries.first?.repo, "ornith-ai/Ornith-1.5-9B-MLX-4bit", "\(ram) GB")
            XCTAssertEqual(entries.first?.displayName, "Ornith-1.5-9B", "\(ram) GB")
            XCTAssertEqual(entries.first?.mode, "lookup", "\(ram) GB")
        }
    }

    func testInklingOfferedAt32GBAndAboveAndWhenRAMUnknown() {
        for ram in [32.0, 64.0, 0.0] {
            let repos = ModelCatalogBuilder.build(from: nil, loadedModelName: nil, totalRamGB: ram).map(\.repo)
            for inkling in inklingRepos {
                XCTAssertTrue(repos.contains(inkling), "\(ram) GB missing \(inkling): \(repos)")
            }
        }
    }

    func testRegistryCannotReintroduceInklingAt16GB() throws {
        let json = #"""
        {"loaded":null,"models":[{"target":"thinkingmachines/Inkling-2-Mini","ram":"~22 GB","ram_gb":22.0,"mode":"dflash","fits":false,"target_installed":true}],"installed":[]}
        """#
        let response = try JSONDecoder().decode(AdminModelsResponse.self, from: Data(json.utf8))
        let entries = ModelCatalogBuilder.build(from: response, loadedModelName: nil, totalRamGB: 16)
        XCTAssertFalse(entries.contains { $0.repo.contains("Inkling") }, entries.map(\.repo).description)
        XCTAssertEqual(entries.first?.repo, "ornith-ai/Ornith-1.5-9B-MLX-4bit")

        // Same, with the uncensored checkpoint cached on disk.
        let json2 = #"""
        {"loaded":null,"models":[{"target":"OpenUncensored/Inkling-2-Mini-Uncensored","ram":"~22 GB","ram_gb":22.0,"mode":"dflash","fits":false,"target_installed":true}],"installed":[{"repo":"OpenUncensored/Inkling-2-Mini-Uncensored"}]}
        """#
        let response2 = try JSONDecoder().decode(AdminModelsResponse.self, from: Data(json2.utf8))
        let entries2 = ModelCatalogBuilder.build(from: response2, loadedModelName: nil, totalRamGB: 16)
        XCTAssertFalse(entries2.contains { $0.repo.contains("Inkling") }, entries2.map(\.repo).description)
    }

    func testDefaultModelDisplayNameAndLoadTarget() {
        XCTAssertEqual(DefaultModel.displayName(reported: nil), "Ornith-1.5-9B")
        XCTAssertEqual(DefaultModel.displayName(reported: "Ornith-1.5-9B-MLX-4bit"), "Ornith-1.5-9B")
        XCTAssertEqual(DefaultModel.displayName(reported: "Qwen3-8B-8bit"), "Qwen3-8B-8bit")

        let target = DefaultModel.loadTarget(reported: nil)
        XCTAssertEqual(target.repo, "ornith-ai/Ornith-1.5-9B-MLX-4bit")
        XCTAssertEqual(target.mode, "lookup")
    }

    func testParallelCapacityInklingNeeds23point5GBFree() {
        let slot = ParallelCapacity.slotBytes(model: "Inkling-2-Mini", measuredBytes: 0)
        XCTAssertEqual(slot, UInt64(21.5 * UAH.gib))
        XCTAssertEqual(ParallelCapacity.requiredFreeBytes(slotBytes: slot), UInt64(23.5 * UAH.gib))
        XCTAssertFalse(ParallelCapacity.canSpawn(freeBytes: UInt64(23.4 * UAH.gib), slotBytes: slot, pressure: .normal))
        XCTAssertTrue(ParallelCapacity.canSpawn(freeBytes: UInt64(23.5 * UAH.gib), slotBytes: slot, pressure: .normal))
    }

    func testParallelCapacityOrnith() {
        let slot = ParallelCapacity.slotBytes(model: "Ornith-1.5-9B", measuredBytes: 0)
        XCTAssertEqual(slot, UInt64(7 * UAH.gib))

        XCTAssertFalse(ParallelCapacity.canSpawn(freeBytes: UInt64(7.1 * UAH.gib), slotBytes: slot, pressure: .normal))

        let tenGB = UInt64(10 * UAH.gib)
        XCTAssertTrue(ParallelCapacity.canSpawn(freeBytes: tenGB, slotBytes: slot, pressure: .normal))
        XCTAssertEqual(ParallelCapacity.slotsRemaining(freeBytes: tenGB, slotBytes: slot, pressure: .normal), 1)

        XCTAssertFalse(ParallelCapacity.canSpawn(freeBytes: tenGB, slotBytes: slot, pressure: .warn))
    }
}

// MARK: - Review follow-ups

final class ReviewFollowUpTests: XCTestCase {
    func testLoadTargetNeverPicksInklingBelow32GB() {
        let small = DefaultModel.loadTarget(reported: "Inkling-2-Mini", totalRamGB: 16)
        XCTAssertEqual(small.repo, "ornith-ai/Ornith-1.5-9B-MLX-4bit")
        XCTAssertEqual(small.mode, "lookup")
        let uncensored = DefaultModel.loadTarget(reported: "OpenUncensored/Inkling-2-Mini-Uncensored", totalRamGB: 24)
        XCTAssertEqual(uncensored.repo, "ornith-ai/Ornith-1.5-9B-MLX-4bit")
        let big = DefaultModel.loadTarget(reported: "Inkling-2-Mini", totalRamGB: 64)
        XCTAssertEqual(big.repo, "thinkingmachines/Inkling-2-Mini")
        XCTAssertEqual(big.mode, "dflash")
        let qwen = DefaultModel.loadTarget(reported: "Qwen3-8B-8bit", totalRamGB: 16)
        XCTAssertEqual(qwen.repo, "mlx-community/Qwen3-8B-8bit")
    }

    func testParallelSlotUsesLargerOfEstimateAndMeasured() {
        let gib: UInt64 = 1_073_741_824
        XCTAssertEqual(ParallelCapacity.slotBytes(model: "ornith-ai/Ornith-1.5-9B-MLX-4bit", measuredBytes: 0), 7 * gib)
        XCTAssertEqual(ParallelCapacity.slotBytes(model: "ornith-ai/Ornith-1.5-9B-MLX-4bit", measuredBytes: 9 * gib), 9 * gib)
        XCTAssertEqual(ParallelCapacity.slotBytes(model: "unknown/model", measuredBytes: 0), 24 * gib)
    }

    func testRunningRunBeatsNewerQueuedFollowUpInSameThread() throws {
        let json = """
        [{"run_id":"r2","thread_id":"t","status":"queued","requested_at":"2026-12-20T10:10:00Z","title":"T"},
         {"run_id":"r1","thread_id":"t","status":"running","requested_at":"2026-12-20T09:00:00Z","started_at":"2026-12-20T09:00:01Z","title":"T"}]
        """
        let rows = try JSONDecoder().decode([T3SessionRow].self, from: Data(json.utf8))
        let sessions = T3SessionMapper.map(rows)
        XCTAssertEqual(sessions.count, 1)
        XCTAssertEqual(sessions.first?.status, "running")
    }

    func testProbeRemoteStepsStayWellUnderTheFifteenSecondCap() {
        // Sum of the `timeout N` budgets inside the remote script (ssh adds its own connect time).
        let script = RemoteProbe.script
        let regex = try! NSRegularExpression(pattern: #"timeout (\d+) "#)
        let ns = script as NSString
        let total = regex.matches(in: script, range: NSRange(location: 0, length: ns.length))
            .compactMap { Int(ns.substring(with: $0.range(at: 1))) }
            .reduce(0, +)
        XCTAssertLessThanOrEqual(total, 12)
    }
}
