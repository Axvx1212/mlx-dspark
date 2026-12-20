import Foundation
import MLXMonitorCore
import Observation
import SQLite3

/// Last good value of one data source, with when it was fetched and why the latest attempt failed (if it did).
struct Cached<T: Equatable>: Equatable {
    var value: T?
    var updatedAt: Date?
    var lastAttemptAt: Date?
    var lastError: String?
    var inFlight: Bool = false

    /// Due when never tried, when the last good value is older than `every`,
    /// or (after a failure) when the last attempt is older than `retryAfter`.
    func isDue(every: TimeInterval, retryAfter: TimeInterval, now: Date) -> Bool {
        guard !inFlight else { return false }
        guard let lastAttemptAt else { return true }
        if lastError != nil {
            return now.timeIntervalSince(lastAttemptAt) >= retryAfter
        }
        guard let updatedAt else { return true }
        return now.timeIntervalSince(updatedAt) >= every
    }
}

struct RemoteHostState: Equatable, Identifiable {
    let alias: String
    let hostName: String
    /// nil = not checked yet.
    var reachable: Bool?
    var lastSeen: Date?
    /// "direct", "relay dbi", "offline" (Tailscale peers only).
    var connection: String?
    /// Last known "Ryzen 3 · 9.6 GB" (persisted so the menu has it before the first poll).
    var spec: String?

    var id: String { alias }
    var isTailscale: Bool { SSHConfig.isTailscaleAddress(hostName) }
}

enum FetchError: Error, CustomStringConvertible {
    case notInstalled(String)
    case unreachable
    case timedOut
    case failed(Int32)
    case unparsed
    case dbUnavailable

    var description: String {
        switch self {
        case .notInstalled(let tool): return "\(tool) not found"
        case .unreachable: return "unreachable"
        case .timedOut: return "timed out"
        case .failed(let code): return "exit \(code)"
        case .unparsed: return "unparsed output"
        case .dbUnavailable: return "state DB busy"
        }
    }
}

/// Usage limits, T3 sessions and remote-host stats for the HUD. Polls only while the popover is open:
/// local sessions every 3 s, remote host every `remotePollInterval` (2–120 s, default 5 s) from the start of
/// the last poll (only while it is selected; at least 10 s after a failure), limits every 5 min
/// (and on open / host switch when older than 5 min). One request in flight per source.
@MainActor
@Observable
final class HostDataModel {
    nonisolated static let defaultRemoteHosts = ["homeserver"]
    nonisolated static let remoteHostsDefaultsKey = "mlxMonitor.remoteHosts"
    private nonisolated static let selectedHostKey = "mlxMonitor.selectedHost"
    private nonisolated static let hostSpecKeyPrefix = "mlxMonitor.hostSpec."
    private nonisolated static let remotePollKey = "mlxMonitor.remotePollSeconds"

    static let sessionsInterval: TimeInterval = 3
    static let remotePollChoices: [TimeInterval] = [2, 5, 10, 15, 30, 60, 120]
    static let defaultRemotePollInterval: TimeInterval = 5
    static let remoteRetryAfterFailure: TimeInterval = 10
    static let limitsInterval: TimeInterval = 300
    static let retryAfterFailure: TimeInterval = 60
    static let reachabilityInterval: TimeInterval = 60

    /// How often the selected remote host is probed (the picker on its system card); saved.
    var remotePollInterval: TimeInterval {
        didSet {
            guard oldValue != remotePollInterval else { return }
            UserDefaults.standard.set(remotePollInterval, forKey: Self.remotePollKey)
            if isOpen { tick() }
        }
    }

    var selectedHost: MonitorHost {
        didSet {
            guard oldValue != selectedHost else { return }
            UserDefaults.standard.set(selectedHost.storageKey, forKey: Self.selectedHostKey)
            if isOpen { tick() }
        }
    }

    private(set) var remoteHosts: [RemoteHostState] = []
    private(set) var localClaude = Cached<[UsageLimit]>()
    private(set) var localAgy = Cached<[UsageLimit]>()
    private(set) var remoteClaude: [String: Cached<[UsageLimit]>] = [:]
    private(set) var localSessions = Cached<[T3Session]>()
    private(set) var remoteStats: [String: Cached<RemoteHostStats>] = [:]
    /// CPU, load, iGPU and Jellyfin traces per remote host, built from consecutive stats polls.
    private(set) var remoteHistory: [String: RemoteHostHistory] = [:]

    @ObservationIgnored private var isOpen = false
    @ObservationIgnored private var loopTask: Task<Void, Never>?
    @ObservationIgnored private var lastReachabilityCheck: Date?
    @ObservationIgnored private var reachabilityInFlight: Set<String> = []
    @ObservationIgnored private var tailscaleInFlight = false

    init() {
        let configured = UserDefaults.standard.stringArray(forKey: Self.remoteHostsDefaultsKey) ?? Self.defaultRemoteHosts
        let configText = (try? String(
            contentsOfFile: "\(NSHomeDirectory())/.ssh/config",
            encoding: .utf8
        )) ?? ""
        let known = SSHConfig.hosts(configText: configText)
        var hosts: [RemoteHostState] = []
        for alias in configured where SSHConfig.isSafeAlias(alias) {
            guard let entry = known.first(where: { $0.alias == alias }) else { continue }
            hosts.append(RemoteHostState(
                alias: alias,
                hostName: entry.hostName,
                spec: UserDefaults.standard.string(forKey: Self.hostSpecKeyPrefix + alias)
            ))
        }
        self.remoteHosts = hosts

        let savedPoll = UserDefaults.standard.double(forKey: Self.remotePollKey)
        self.remotePollInterval = Self.remotePollChoices.contains(savedPoll) ? savedPoll : Self.defaultRemotePollInterval

        let saved = UserDefaults.standard.string(forKey: Self.selectedHostKey).flatMap(MonitorHost.init(storageKey:))
        if case .remote(let alias)? = saved, hosts.contains(where: { $0.alias == alias }) {
            self.selectedHost = .remote(alias)
        } else {
            self.selectedHost = .local
        }
    }

    // MARK: - Hosts

    var availableHosts: [MonitorHost] {
        [.local] + remoteHosts.map { .remote($0.alias) }
    }

    func remoteState(_ alias: String) -> RemoteHostState? {
        remoteHosts.first { $0.alias == alias }
    }

    // MARK: - Lifecycle

    func setPopoverOpen(_ open: Bool) {
        guard open != isOpen else { return }
        isOpen = open
        loopTask?.cancel()
        loopTask = nil
        guard open else { return }
        checkReachabilityIfStale()
        // A quarter-second tick (a few comparisons, only while the HUD is open) keeps short remote intervals
        // on time: at 2 s a 1 s tick turned a probe ending just past the mark into a 3 s gap.
        loopTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                self?.tick()
                try? await Task.sleep(nanoseconds: 250_000_000)
            }
        }
    }

    private func tick() {
        let now = Date()
        switch selectedHost {
        case .local:
            if localSessions.isDue(every: Self.sessionsInterval, retryAfter: Self.sessionsInterval, now: now) {
                refreshLocalSessions()
            }
            if limitsDue(localClaude, now: now) {
                refreshLocalClaude()
            }
            if limitsDue(localAgy, now: now) {
                refreshLocalAgy()
            }
        case .remote(let alias):
            let stats = remoteStats[alias] ?? Cached()
            if remoteStatsDue(stats, now: now) {
                refreshRemoteStats(alias)
            }
            let claude = remoteClaude[alias] ?? Cached()
            if limitsDue(claude, now: now) {
                refreshRemoteClaude(alias)
            }
        }
    }

    /// Remote stats run on a fixed cadence measured from each poll's start (a probe takes ~1–2 s, so timing
    /// from its end would stretch a 5 s gap to ~7 s); one probe at a time, so at 2 s a slow probe just delays
    /// the next. After a failure, at least 10 s between retries. The tick runs every 0.25 s.
    private func remoteStatsDue(_ c: Cached<RemoteHostStats>, now: Date) -> Bool {
        guard !c.inFlight else { return false }
        guard let last = c.lastAttemptAt else { return true }
        let every = c.lastError == nil ? remotePollInterval : max(Self.remoteRetryAfterFailure, remotePollInterval)
        return now.timeIntervalSince(last) >= every - 0.05
    }

    /// Every 5 min (retry after 60 s on failure), and soon after any shown limit's reset time passes
    /// so a stale "% left" never outlives its window by more than a few seconds.
    private func limitsDue(_ c: Cached<[UsageLimit]>, now: Date) -> Bool {
        if c.isDue(every: Self.limitsInterval, retryAfter: Self.retryAfterFailure, now: now) { return true }
        guard !c.inFlight, let limits = c.value, let updatedAt = c.updatedAt else { return false }
        let passed = limits.contains { l in
            guard let r = l.resetsAt else { return false }
            return r <= now && updatedAt < r
        }
        guard passed else { return false }
        return c.lastAttemptAt.map { now.timeIntervalSince($0) >= 20 } ?? true
    }

    /// The usage view's ↻: fetch the selected host's limits now instead of waiting for the 5-minute timer
    /// (which then counts from this fetch); on a remote host also re-run its stats/sessions probe.
    /// A source already being fetched is skipped, so repeated clicks never stack requests.
    func refreshSelectedNow() {
        guard isOpen else { return }
        switch selectedHost {
        case .local:
            if !localClaude.inFlight { refreshLocalClaude() }
            if !localAgy.inFlight { refreshLocalAgy() }
        case .remote(let alias):
            if remoteClaude[alias]?.inFlight != true { refreshRemoteClaude(alias) }
            if remoteStats[alias]?.inFlight != true { refreshRemoteStats(alias) }
        }
    }

    /// Any of the selected host's limits is being fetched.
    var isRefreshingSelectedLimits: Bool {
        switch selectedHost {
        case .local: return localClaude.inFlight || localAgy.inFlight
        case .remote(let alias): return remoteClaude[alias]?.inFlight == true
        }
    }

    /// Host-menu dots: probe other hosts on popover open and when the menu opens, at most once a minute.
    func checkReachabilityIfStale() {
        let now = Date()
        if let last = lastReachabilityCheck, now.timeIntervalSince(last) < Self.reachabilityInterval { return }
        lastReachabilityCheck = now
        checkReachability()
    }

    // MARK: - Local Sources

    private func refreshLocalSessions() {
        localSessions.inFlight = true
        localSessions.lastAttemptAt = Date()
        Task { @MainActor [weak self] in
            let rows = await Task.detached(priority: .utility) {
                HostFetchers.readLocalSessionRows()
            }.value
            guard let self else { return }
            self.localSessions.inFlight = false
            if let rows {
                self.localSessions.value = T3SessionMapper.map(rows)
                self.localSessions.updatedAt = Date()
                self.localSessions.lastError = nil
            } else {
                // SQLITE_BUSY / missing DB: keep the last good list.
                self.localSessions.lastError = FetchError.dbUnavailable.description
            }
        }
    }

    private func refreshLocalClaude() {
        localClaude.inFlight = true
        localClaude.lastAttemptAt = Date()
        Task { @MainActor [weak self] in
            let result = await HostFetchers.localClaudeUsage()
            self?.apply(result, to: \.localClaude)
        }
    }

    private func refreshLocalAgy() {
        localAgy.inFlight = true
        localAgy.lastAttemptAt = Date()
        Task { @MainActor [weak self] in
            let result = await HostFetchers.localAgyUsage()
            self?.apply(result, to: \.localAgy)
        }
    }

    private func apply(_ result: Result<[UsageLimit], FetchError>, to keyPath: ReferenceWritableKeyPath<HostDataModel, Cached<[UsageLimit]>>) {
        var c = self[keyPath: keyPath]
        c.inFlight = false
        switch result {
        case .success(let limits):
            c.value = limits
            c.updatedAt = Date()
            c.lastError = nil
        case .failure(let err):
            c.lastError = err.description
        }
        self[keyPath: keyPath] = c
    }

    // MARK: - Remote Sources

    private func refreshRemoteStats(_ alias: String) {
        var c = remoteStats[alias] ?? Cached()
        c.inFlight = true
        c.lastAttemptAt = Date()
        remoteStats[alias] = c
        Task { @MainActor [weak self] in
            let result = await HostFetchers.remoteStats(alias: alias)
            guard let self else { return }
            var c = self.remoteStats[alias] ?? Cached()
            c.inFlight = false
            switch result {
            case .success(let stats):
                c.value = stats
                c.updatedAt = Date()
                c.lastError = nil
                self.remoteHistory[alias, default: RemoteHostHistory()].record(
                    stats, at: Date(), maxGap: RemoteHostHistory.maxGap(forPollInterval: self.remotePollInterval)
                )
                self.markReachable(alias, true)
                if let spec = HostSpec.remote(stats) {
                    self.updateRemote(alias) { $0.spec = spec }
                    UserDefaults.standard.set(spec, forKey: Self.hostSpecKeyPrefix + alias)
                }
            case .failure(let err):
                c.lastError = err.description
                // A timeout means slow (e.g. a busy Docker daemon), not unreachable; only ssh's own failure is.
                if case .unreachable = err { self.markReachable(alias, false) }
            }
            self.remoteStats[alias] = c
        }
    }

    private func refreshRemoteClaude(_ alias: String) {
        var c = remoteClaude[alias] ?? Cached()
        c.inFlight = true
        c.lastAttemptAt = Date()
        remoteClaude[alias] = c
        Task { @MainActor [weak self] in
            let result = await HostFetchers.remoteClaudeUsage(alias: alias)
            guard let self else { return }
            var c = self.remoteClaude[alias] ?? Cached()
            c.inFlight = false
            switch result {
            case .success(let limits):
                c.value = limits
                c.updatedAt = Date()
                c.lastError = nil
                self.markReachable(alias, true)
            case .failure(let err):
                c.lastError = err.description
                if case .unreachable = err { self.markReachable(alias, false) }
            }
            self.remoteClaude[alias] = c
        }
    }

    private func checkReachability() {
        for host in remoteHosts where !reachabilityInFlight.contains(host.alias) {
            // The selected host's own polls already tell us; probe the others with `ssh … true`.
            if case .remote(let sel) = selectedHost, sel == host.alias, remoteStats[sel]?.updatedAt != nil {
                continue
            }
            let alias = host.alias
            reachabilityInFlight.insert(alias)
            Task { @MainActor [weak self] in
                let ok = await HostFetchers.sshReachable(alias: alias)
                guard let self else { return }
                self.reachabilityInFlight.remove(alias)
                self.markReachable(alias, ok)
            }
        }
        let tailscaleHosts = remoteHosts.filter(\.isTailscale)
        guard !tailscaleHosts.isEmpty, !tailscaleInFlight else { return }
        tailscaleInFlight = true
        Task { @MainActor [weak self] in
            let json = await HostFetchers.tailscaleStatusJSON()
            guard let self else { return }
            self.tailscaleInFlight = false
            guard let json else { return }
            for host in tailscaleHosts {
                let conn = TailscaleStatusParser.connection(json: json, address: host.hostName, alias: host.alias)
                self.updateRemote(host.alias) { $0.connection = conn }
            }
        }
    }

    private func markReachable(_ alias: String, _ ok: Bool) {
        updateRemote(alias) { state in
            state.reachable = ok
            if ok { state.lastSeen = Date() }
        }
    }

    private func updateRemote(_ alias: String, _ mutate: (inout RemoteHostState) -> Void) {
        guard let idx = remoteHosts.firstIndex(where: { $0.alias == alias }) else { return }
        var s = remoteHosts[idx]
        mutate(&s)
        if s != remoteHosts[idx] { remoteHosts[idx] = s }
    }
}

// MARK: - Fetchers (all subprocess / disk work runs off the main thread)

enum HostFetchers {
    /// Neutral working directory for the CLIs (never a project checkout).
    static var neutralDirectory: String {
        let dir = "\(NSHomeDirectory())/Library/Application Support/MLXMonitor"
        try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        return dir
    }

    static let sshBaseOptions = [
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=6",
        "-o", "ServerAliveInterval=5",
        "-o", "ServerAliveCountMax=2",
        "-o", "LogLevel=ERROR",
    ]

    /// `claude -p /usage` costs zero tokens: it is a local command.
    static func localClaudeUsage() async -> Result<[UsageLimit], FetchError> {
        guard let bin = await ToolLocator.shared.locate("claude") else { return .failure(.notInstalled("claude")) }
        let env = await ToolLocator.shared.environment()
        let out = await CommandRunner.run(
            bin,
            ["-p", "/usage", "--no-session-persistence", "--output-format", "json"],
            currentDirectory: neutralDirectory,
            environment: env,
            timeout: 15
        )
        if out.launchFailed { await ToolLocator.shared.forget("claude") }
        if out.timedOut { return .failure(.timedOut) }
        guard out.ok else { return .failure(.failed(out.status)) }
        guard let limits = try? ClaudeUsageParser.parseEnvelope(out.stdout, now: Date()) else {
            return .failure(.unparsed)
        }
        return .success(limits)
    }

    static func localAgyUsage() async -> Result<[UsageLimit], FetchError> {
        guard let bin = await ToolLocator.shared.locate("agy") else { return .failure(.notInstalled("agy")) }
        let env = await ToolLocator.shared.environment()
        let out = await CommandRunner.run(
            bin,
            ["usage", "--json"],
            currentDirectory: neutralDirectory,
            environment: env,
            timeout: 15
        )
        if out.launchFailed { await ToolLocator.shared.forget("agy") }
        if out.timedOut { return .failure(.timedOut) }
        guard out.ok else { return .failure(.failed(out.status)) }
        guard let limits = try? AntigravityUsageParser.parse(out.stdout, now: Date()) else {
            return .failure(.unparsed)
        }
        return .success(limits)
    }

    /// Same `/usage` command run on the remote host; its credentials never leave that host.
    static func remoteClaudeUsage(alias: String) async -> Result<[UsageLimit], FetchError> {
        guard SSHConfig.isSafeAlias(alias) else { return .failure(.unreachable) }
        let remote = "bash -lc \"cd /tmp && claude -p /usage --no-session-persistence --output-format json < /dev/null\""
        let out = await CommandRunner.run(
            "/usr/bin/ssh",
            ["-n"] + sshBaseOptions + [alias, remote],
            currentDirectory: neutralDirectory,
            timeout: 15
        )
        if out.timedOut { return .failure(.timedOut) }
        if out.status == 255 || out.launchFailed { return .failure(.unreachable) }
        guard out.ok else { return .failure(.failed(out.status)) }
        guard let limits = try? ClaudeUsageParser.parseEnvelope(out.stdout, now: Date()) else {
            return .failure(.unparsed)
        }
        return .success(limits)
    }

    /// One batched, read-only probe (script on stdin, run by bash since the login shell is fish).
    static func remoteStats(alias: String) async -> Result<RemoteHostStats, FetchError> {
        guard SSHConfig.isSafeAlias(alias) else { return .failure(.unreachable) }
        let out = await CommandRunner.run(
            "/usr/bin/ssh",
            sshBaseOptions + [alias, "bash -s"],
            currentDirectory: neutralDirectory,
            stdin: Data(RemoteProbe.script.utf8),
            timeout: 15
        )
        if out.timedOut { return .failure(.timedOut) }
        if out.status == 255 || out.launchFailed { return .failure(.unreachable) }
        guard let text = String(data: out.stdout, encoding: .utf8), text.contains("@@end") else {
            return .failure(.unparsed)
        }
        return .success(RemoteProbe.parse(text))
    }

    static func sshReachable(alias: String) async -> Bool {
        guard SSHConfig.isSafeAlias(alias) else { return false }
        let out = await CommandRunner.run(
            "/usr/bin/ssh",
            ["-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", "-o", "LogLevel=ERROR", alias, "true"],
            currentDirectory: neutralDirectory,
            timeout: 8
        )
        return out.ok
    }

    static func tailscaleStatusJSON() async -> Data? {
        var bin = await ToolLocator.shared.locate("tailscale")
        if bin == nil {
            let app = "/Applications/Tailscale.app/Contents/MacOS/Tailscale"
            if FileManager.default.isExecutableFile(atPath: app) { bin = app }
        }
        guard let bin else { return nil }
        let out = await CommandRunner.run(bin, ["status", "--json"], timeout: 6)
        return out.ok ? out.stdout : nil
    }

    // MARK: Local T3 state DB (read-only)

    static var localStateDBPath: String {
        "\(NSHomeDirectory())/.t3-voice/userdata/statev2.sqlite"
    }

    /// In-flight T3 runs from `statev2.sqlite`, opened `mode=ro` (never written), plus threads whose run has
    /// ended while subagents they started still work. Nil on any error in the main query (missing file,
    /// SQLITE_BUSY, schema change) so the caller keeps its last good list; the subagent query is best effort
    /// (older T3 versions have no subagents table).
    nonisolated static func readLocalSessionRows() -> [T3SessionRow]? {
        let path = localStateDBPath
        guard FileManager.default.fileExists(atPath: path) else { return nil }
        var comps = URLComponents()
        comps.scheme = "file"
        comps.path = path
        comps.queryItems = [URLQueryItem(name: "mode", value: "ro")]
        guard let uri = comps.string else { return nil }

        var db: OpaquePointer?
        let flags = SQLITE_OPEN_READONLY | SQLITE_OPEN_URI | SQLITE_OPEN_NOMUTEX
        guard sqlite3_open_v2(uri, &db, flags, nil) == SQLITE_OK, let db else {
            sqlite3_close(db)
            return nil
        }
        defer { sqlite3_close(db) }
        sqlite3_busy_timeout(db, 300)

        guard let rows = sessionRows(db, T3SessionsQuery.sql) else { return nil }
        return rows + (sessionRows(db, T3SessionsQuery.subagentSQL) ?? [])
    }

    private nonisolated static func sessionRows(_ db: OpaquePointer, _ sql: String) -> [T3SessionRow]? {
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let stmt else {
            return nil
        }
        defer { sqlite3_finalize(stmt) }

        var rows: [T3SessionRow] = []
        while true {
            let rc = sqlite3_step(stmt)
            if rc == SQLITE_ROW {
                var cols: [String: String] = [:]
                for i in 0..<sqlite3_column_count(stmt) {
                    guard let namePtr = sqlite3_column_name(stmt, i) else { continue }
                    if let text = sqlite3_column_text(stmt, i) {
                        cols[String(cString: namePtr)] = String(cString: text)
                    }
                }
                rows.append(T3SessionRow(columns: cols))
            } else if rc == SQLITE_DONE {
                return rows
            } else {
                return nil
            }
        }
    }
}
