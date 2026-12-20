import Foundation

// MARK: - Hosts

/// A host the HUD can show: this Mac, or an `~/.ssh/config` alias reached with `ssh -o BatchMode=yes`.
public enum MonitorHost: Hashable, Sendable, Identifiable {
    case local
    case remote(String)

    public var id: String {
        switch self {
        case .local: return "local"
        case .remote(let alias): return "ssh:\(alias)"
        }
    }

    public var displayName: String {
        switch self {
        case .local: return "This Mac"
        case .remote(let alias): return alias
        }
    }

    /// Persisted form for UserDefaults.
    public var storageKey: String { id }

    public init?(storageKey: String) {
        if storageKey == "local" {
            self = .local
        } else if storageKey.hasPrefix("ssh:") {
            let alias = String(storageKey.dropFirst(4))
            guard SSHConfig.isSafeAlias(alias) else { return nil }
            self = .remote(alias)
        } else {
            return nil
        }
    }
}

public enum SSHConfig {
    /// `Host` aliases (no wildcard patterns) mapped to their `HostName` (or the alias itself).
    public static func hosts(configText: String) -> [(alias: String, hostName: String)] {
        var out: [(String, String)] = []
        var current: [String] = []
        var hostNames: [String: String] = [:]
        for raw in configText.components(separatedBy: .newlines) {
            let line = raw.trimmingCharacters(in: .whitespaces)
            if line.isEmpty || line.hasPrefix("#") { continue }
            let parts = line.split(maxSplits: 1, whereSeparator: { $0 == " " || $0 == "\t" || $0 == "=" })
            guard parts.count == 2 else { continue }
            let key = parts[0].lowercased()
            let value = parts[1].trimmingCharacters(in: CharacterSet(charactersIn: " \t=\""))
            if key == "host" {
                current = value.split(whereSeparator: { $0 == " " || $0 == "\t" }).map(String.init)
                    .filter { !$0.contains("*") && !$0.contains("?") && !$0.hasPrefix("!") && isSafeAlias($0) }
                for alias in current where !out.contains(where: { $0.0 == alias }) {
                    out.append((alias, alias))
                }
            } else if key == "match" {
                current = []
            } else if key == "hostname" {
                for alias in current where hostNames[alias] == nil {
                    hostNames[alias] = value
                }
            }
        }
        return out.map { ($0.0, hostNames[$0.0] ?? $0.1) }
    }

    /// Only plain aliases reach `ssh` as an argument (no options, no shell metacharacters).
    public static func isSafeAlias(_ alias: String) -> Bool {
        guard !alias.isEmpty, alias.count <= 64, !alias.hasPrefix("-") else { return false }
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "._-"))
        return alias.unicodeScalars.allSatisfy { allowed.contains($0) }
    }

    /// Tailscale CGNAT range 100.64.0.0/10.
    public static func isTailscaleAddress(_ host: String) -> Bool {
        let octets = host.split(separator: ".").compactMap { Int($0) }
        guard octets.count == 4, octets[0] == 100 else { return host.hasSuffix(".ts.net") }
        return (64...127).contains(octets[1])
    }
}

public enum TailscaleStatusParser {
    /// "direct", "relay <derp>" or "offline" for the peer with this IP / host name, from `tailscale status --json`.
    public static func connection(json: Data, address: String, alias: String) -> String? {
        guard let obj = try? JSONSerialization.jsonObject(with: json) as? [String: Any],
              let peers = obj["Peer"] as? [String: Any] else { return nil }
        for case let peer as [String: Any] in peers.values {
            let ips = (peer["TailscaleIPs"] as? [String]) ?? []
            let host = (peer["HostName"] as? String) ?? ""
            let dns = (peer["DNSName"] as? String) ?? ""
            guard ips.contains(address)
                    || host.caseInsensitiveCompare(alias) == .orderedSame
                    || dns.lowercased().hasPrefix(alias.lowercased() + ".") else { continue }
            if (peer["Online"] as? Bool) == false { return "offline" }
            if let cur = peer["CurAddr"] as? String, !cur.isEmpty { return "direct" }
            if let relay = peer["Relay"] as? String, !relay.isEmpty { return "relay \(relay)" }
            return nil
        }
        return nil
    }
}

// MARK: - Host Spec ("M4 · 16 GB", "Ryzen 3 · 9.6 GB")

public enum HostSpec {
    public static func local(chipName: String, memoryBytes: UInt64) -> String {
        let chip = chipName.replacingOccurrences(of: "Apple ", with: "")
        let gb = Double(memoryBytes) / 1_073_741_824
        return memoryBytes > 0 ? "\(chip) · \(gbLabel(gb))" : chip
    }

    public static func remote(_ stats: RemoteHostStats) -> String? {
        var parts: [String] = []
        if let family = stats.cpuFamily { parts.append(family) }
        if let total = stats.memTotalMB, total > 0 { parts.append(gbLabel(Double(total) / 1024)) }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    /// "16 GB", "9.6 GB", "116 GB".
    public static func gbLabel(_ gb: Double) -> String {
        if gb >= 99.5 || abs(gb - gb.rounded()) < 0.05 {
            return "\(Int(gb.rounded())) GB"
        }
        return String(format: "%.1f GB", gb)
    }

    /// MiB → "575M" / "4.0G" / "0.0G", like This Mac's breakdown lines.
    public static func mbShort(_ mb: Int) -> String {
        mb >= 1000 || mb == 0 ? String(format: "%.1fG", Double(mb) / 1024) : "\(mb)M"
    }

    /// "24 MB", "408 MB", "2 GB", "1.5 GB".
    public static func bytesLabel(_ bytes: UInt64) -> String {
        let mb = Double(bytes) / 1_048_576
        if mb < 1000 { return "\(Int(mb.rounded())) MB" }
        return gbLabel(mb / 1024)
    }
}

// MARK: - Remote Stats (one batched SSH call)

public struct JellyfinStats: Equatable, Sendable {
    public var memBytes: UInt64
    public var memPercent: Double
    public var cpuPercent: Double
    /// Bytes the container has sent since it started (its outgoing rate comes from two polls).
    public var tx: NetCounter?

    public init(memBytes: UInt64, memPercent: Double, cpuPercent: Double, tx: NetCounter? = nil) {
        self.memBytes = memBytes
        self.memPercent = memPercent
        self.cpuPercent = cpuPercent
        self.tx = tx
    }
}

/// A container's cumulative transmitted bytes at one poll.
public struct NetCounter: Equatable, Sendable {
    public enum Source: Equatable, Sendable {
        /// Exact: the container's own network namespace, `/proc/<pid>/net/dev` (all interfaces but `lo`).
        case procNetDev
        /// `docker stats` NetIO, which docker rounds to 3 significant digits ("934MB", "12.3GB"): past 10 GB
        /// one step is 100 MB, so rates from it are coarse. Used only when the exact counter is missing.
        case dockerNetIO
    }

    public var txBytes: UInt64
    public var source: Source
    /// What the counter belongs to (the container's PID for `procNetDev`): a change means a new counter.
    public var epoch: String?

    public init(txBytes: UInt64, source: Source, epoch: String? = nil) {
        self.txBytes = txBytes
        self.source = source
        self.epoch = epoch
    }

    public var isExact: Bool { source == .procNetDev }
}

/// Outgoing rate between two counter samples, in bits per second.
public enum NetRate {
    /// Nil for a different counter (source or epoch changed), a counter that went backwards (container
    /// restarted), or no time passed. The caller handles the first sample and long gaps.
    public static func bitsPerSecond(from a: NetCounter, at t0: Date, to b: NetCounter, at t1: Date) -> Double? {
        let dt = t1.timeIntervalSince(t0)
        guard dt > 0, a.source == b.source, a.epoch == b.epoch, b.txBytes >= a.txBytes else { return nil }
        return Double(b.txBytes - a.txBytes) * 8 / dt
    }

    /// "↑ 640 kbps", "↑ 8.2 Mbps", "↑ 42 Mbps", "↑ 1.2 Gbps".
    public static func label(bitsPerSecond bps: Double) -> String {
        "↑ " + amount(bitsPerSecond: bps)
    }

    /// "640 kbps", "8.2 Mbps", "42 Mbps", "1.2 Gbps" (rounded so a value never shows as "1000 kbps").
    public static func amount(bitsPerSecond bps: Double) -> String {
        let v = max(0, bps.isFinite ? bps : 0)
        let kbps = (v / 1_000).rounded()
        if kbps < 1_000 { return "\(Int(kbps)) kbps" }
        let mbps = v / 1_000_000
        if (mbps * 10).rounded() < 100 { return String(format: "%.1f Mbps", mbps) }
        if mbps.rounded() < 1_000 { return "\(Int(mbps.rounded())) Mbps" }
        return String(format: "%.1f Gbps", v / 1_000_000_000)
    }

    /// VoiceOver: "sending 8.2 megabits per second".
    public static func spoken(bitsPerSecond bps: Double) -> String {
        amount(bitsPerSecond: bps)
            .replacingOccurrences(of: "kbps", with: "kilobits per second")
            .replacingOccurrences(of: "Mbps", with: "megabits per second")
            .replacingOccurrences(of: "Gbps", with: "gigabits per second")
    }
}

/// Jellyfin's state word on its tile.
public enum JellyfinActivity {
    /// Above this outgoing rate the server is sending media (a 480p stream is ~1 Mbps; idle traffic is a few kbps).
    public static let streamingThresholdBitsPerSecond: Double = 500_000
    /// Jellyfin CPU % or iGPU busy % at or above this is "active" (transcoding, scanning).
    public static let activePercent: Double = 5

    /// "streaming" when this poll's outgoing rate is above the threshold, else "active" / "idle" from CPU and
    /// iGPU; nil when the container is not running.
    public static func status(jellyfin: JellyfinStats?, gpuBusyPercent: Int?, txBitsPerSecond: Double?) -> String? {
        guard let jf = jellyfin else { return nil }
        if let tx = txBitsPerSecond, tx > streamingThresholdBitsPerSecond { return "streaming" }
        let busy = Double(gpuBusyPercent ?? 0)
        return (jf.cpuPercent >= activePercent || busy >= activePercent) ? "active" : "idle"
    }
}

public struct IGPUStats: Equatable, Sendable {
    public var busyPercent: Int?
    public var vramUsedBytes: UInt64?
    public var vramTotalBytes: UInt64?

    public init(busyPercent: Int? = nil, vramUsedBytes: UInt64? = nil, vramTotalBytes: UInt64? = nil) {
        self.busyPercent = busyPercent
        self.vramUsedBytes = vramUsedBytes
        self.vramTotalBytes = vramTotalBytes
    }
}

public struct RemoteHostStats: Equatable, Sendable {
    public var cpuModel: String?
    public var cores: Int?
    public var load1: Double?
    public var memTotalMB: Int?
    /// total − available (what applications hold).
    public var memUsedMB: Int?
    /// `free -m` "free" column (untouched memory).
    public var memFreeMB: Int?
    public var memAvailableMB: Int?
    public var swapTotalMB: Int?
    public var swapUsedMB: Int?
    /// Cumulative jiffies from the `cpu` line of /proc/stat (CPU % comes from two polls).
    public var cpuTimes: CPUTimes?
    public var diskUsedGB: Int?
    public var diskTotalGB: Int?
    public var uptime: String?
    public var jellyfin: JellyfinStats?
    public var jellyfinPort: Int?
    public var gpu: IGPUStats?
    public var services: [String]
    public var t3Port: Int?
    /// Nil when the sessions query failed (missing DB, busy, …), as opposed to "zero running".
    public var sessionRows: [T3SessionRow]?
    /// `sessionRows` is the previous poll's list because this poll's query failed (see `keepingSessions(of:)`).
    public var sessionRowsStale: Bool

    public init(
        cpuModel: String? = nil,
        cores: Int? = nil,
        load1: Double? = nil,
        memTotalMB: Int? = nil,
        memUsedMB: Int? = nil,
        memFreeMB: Int? = nil,
        memAvailableMB: Int? = nil,
        swapTotalMB: Int? = nil,
        swapUsedMB: Int? = nil,
        cpuTimes: CPUTimes? = nil,
        diskUsedGB: Int? = nil,
        diskTotalGB: Int? = nil,
        uptime: String? = nil,
        jellyfin: JellyfinStats? = nil,
        jellyfinPort: Int? = nil,
        gpu: IGPUStats? = nil,
        services: [String] = [],
        t3Port: Int? = nil,
        sessionRows: [T3SessionRow]? = nil,
        sessionRowsStale: Bool = false
    ) {
        self.cpuModel = cpuModel
        self.cores = cores
        self.load1 = load1
        self.memTotalMB = memTotalMB
        self.memUsedMB = memUsedMB
        self.memFreeMB = memFreeMB
        self.memAvailableMB = memAvailableMB
        self.swapTotalMB = swapTotalMB
        self.swapUsedMB = swapUsedMB
        self.cpuTimes = cpuTimes
        self.diskUsedGB = diskUsedGB
        self.diskTotalGB = diskTotalGB
        self.uptime = uptime
        self.jellyfin = jellyfin
        self.jellyfinPort = jellyfinPort
        self.gpu = gpu
        self.services = services
        self.t3Port = t3Port
        self.sessionRows = sessionRows
        self.sessionRowsStale = sessionRowsStale
    }

    /// A poll whose sessions query failed keeps the previous poll's list, marked stale, so the strip does not
    /// fold up and unfold again on every other poll (the local reader keeps its last good list the same way).
    public func keepingSessions(of previous: RemoteHostStats?) -> RemoteHostStats {
        guard sessionRows == nil, let rows = previous?.sessionRows else { return self }
        var s = self
        s.sessionRows = rows
        s.sessionRowsStale = true
        return s
    }

    /// "Ryzen 3 3200U" from "AMD Ryzen 3 3200U with Radeon Vega Mobile Gfx".
    public var cpuShortName: String? {
        guard var s = cpuModel?.trimmingCharacters(in: .whitespaces), !s.isEmpty else { return nil }
        if let r = s.range(of: " with ", options: .caseInsensitive) { s = String(s[..<r.lowerBound]) }
        if let r = s.range(of: " CPU @", options: .caseInsensitive) { s = String(s[..<r.lowerBound]) }
        if let r = s.range(of: " @ ") { s = String(s[..<r.lowerBound]) }
        for junk in ["(R)", "(TM)", "(tm)", "AMD ", "Intel ", " Processor", " processor"] {
            s = s.replacingOccurrences(of: junk, with: junk.hasPrefix(" ") ? "" : (junk.hasSuffix(" ") ? "" : ""))
        }
        s = s.replacingOccurrences(of: "  ", with: " ").trimmingCharacters(in: .whitespaces)
        if let r = s.range(of: #"\s+\d+-Core$"#, options: .regularExpression) { s = String(s[..<r.lowerBound]) }
        return s.isEmpty ? nil : s
    }

    /// "Ryzen 3" (first two words of the short name).
    public var cpuFamily: String? {
        guard let short = cpuShortName else { return nil }
        let words = short.split(separator: " ")
        return words.prefix(2).joined(separator: " ")
    }

    /// "VEGA" when the CPU string names its integrated Radeon Vega GPU.
    public var igpuName: String? {
        guard let model = cpuModel else { return nil }
        if model.range(of: "Vega", options: .caseInsensitive) != nil { return "VEGA" }
        if model.range(of: "Radeon", options: .caseInsensitive) != nil { return "RADEON" }
        return nil
    }

    public var memUsedFraction: Double? {
        guard let t = memTotalMB, t > 0, let u = memUsedMB else { return nil }
        return min(1, max(0, Double(u) / Double(t)))
    }

    /// Page cache and buffers as drawn on the bar: what is neither used (total − available) nor free, so
    /// used + cache + free = total. (`free`'s own buff/cache overlaps "available" and can exceed it.)
    public var memCacheMB: Int? {
        guard let t = memTotalMB, let u = memUsedMB, let f = memFreeMB else { return nil }
        return max(0, t - u - f)
    }

    public var memCacheFraction: Double? {
        guard let t = memTotalMB, t > 0, let c = memCacheMB else { return nil }
        return min(1, max(0, Double(c) / Double(t)))
    }

    public var diskUsedFraction: Double? {
        guard let t = diskTotalGB, t > 0, let u = diskUsedGB else { return nil }
        return min(1, max(0, Double(u) / Double(t)))
    }

    /// "idle" / "active" from Jellyfin CPU and iGPU busy %, nil when the container is not running
    /// (without a network rate; see `jellyfinActivity(txBitsPerSecond:)`).
    public var jellyfinActivity: String? { jellyfinActivity(txBitsPerSecond: nil) }

    /// "streaming" / "active" / "idle", nil when the container is not running.
    public func jellyfinActivity(txBitsPerSecond: Double?) -> String? {
        JellyfinActivity.status(jellyfin: jellyfin, gpuBusyPercent: gpu?.busyPercent, txBitsPerSecond: txBitsPerSecond)
    }

    /// "Swp 575M / 4.0G" once swap use passes 64 MB (This Mac's rule), else nil.
    public var swapLabel: String? {
        guard let used = swapUsedMB, used > 64 else { return nil }
        guard let total = swapTotalMB, total > 0 else { return "Swp \(HostSpec.mbShort(used))" }
        return "Swp \(HostSpec.mbShort(used)) / \(HostSpec.mbShort(total))"
    }
}

// MARK: - Remote CPU Usage and Traces (/proc/stat deltas between polls)

/// Cumulative CPU jiffies from the aggregate `cpu` line of /proc/stat.
public struct CPUTimes: Equatable, Sendable {
    public var user: UInt64
    public var nice: UInt64
    public var system: UInt64
    public var idle: UInt64
    public var iowait: UInt64
    public var irq: UInt64
    public var softirq: UInt64
    public var steal: UInt64

    public init(user: UInt64, nice: UInt64, system: UInt64, idle: UInt64,
                iowait: UInt64 = 0, irq: UInt64 = 0, softirq: UInt64 = 0, steal: UInt64 = 0) {
        self.user = user
        self.nice = nice
        self.system = system
        self.idle = idle
        self.iowait = iowait
        self.irq = irq
        self.softirq = softirq
        self.steal = steal
    }

    /// "cpu  2255 34 2290 22625563 6290 127 456 0 0 0" → times (guest columns are already inside user/nice).
    public static func parse(_ line: String) -> CPUTimes? {
        let parts = line.split(separator: " ")
        guard parts.first == "cpu", parts.count >= 5 else { return nil }
        let n = parts.dropFirst().map { UInt64($0) }
        guard n.prefix(4).allSatisfy({ $0 != nil }) else { return nil }
        func v(_ i: Int) -> UInt64 { i < n.count ? (n[i] ?? 0) : 0 }
        return CPUTimes(user: v(0), nice: v(1), system: v(2), idle: v(3),
                        iowait: v(4), irq: v(5), softirq: v(6), steal: v(7))
    }

    var total: UInt64 { user + nice + system + idle + iowait + irq + softirq + steal }
}

/// CPU use between two /proc/stat samples, in percent of all cores.
public struct CPUUsage: Equatable, Sendable {
    /// Everything but idle and I/O wait.
    public let busy: Double
    /// user + nice.
    public let user: Double
    /// system + irq + softirq.
    public let system: Double
    public let iowait: Double

    public init(busy: Double, user: Double, system: Double, iowait: Double) {
        self.busy = busy
        self.user = user
        self.system = system
        self.iowait = iowait
    }

    /// Nil when no time passed or the total went backwards (reboot). A single field may go down without a
    /// reboot (proc(5): iowait "may decrease"; tickless kernels move time between idle and iowait), so each
    /// field's delta is floored at zero and idle + iowait are compared together.
    public static func between(_ a: CPUTimes, _ b: CPUTimes) -> CPUUsage? {
        guard b.total > a.total else { return nil }
        let dt = Double(b.total - a.total)
        func d(_ x: UInt64, _ y: UInt64) -> UInt64 { y >= x ? y - x : 0 }
        func pct(_ v: UInt64) -> Double { min(100, max(0, Double(v) / dt * 100)) }
        let idle = d(a.idle + a.iowait, b.idle + b.iowait)
        return CPUUsage(
            busy: pct(d(idle, b.total - a.total)),
            user: pct(d(a.user, b.user) + d(a.nice, b.nice)),
            system: pct(d(a.system, b.system) + d(a.irq, b.irq) + d(a.softirq, b.softirq)),
            iowait: pct(d(a.iowait, b.iowait))
        )
    }
}

/// A remote host's traces while the HUD shows it, one point per stats poll: host CPU % (from /proc/stat
/// deltas), load, iGPU busy % and Jellyfin's CPU %. CPU % needs two polls no more than `maxGap` apart (the
/// caller scales it with its poll interval); after a longer gap (HUD closed, host away) it starts a new
/// baseline instead of plotting one long average.
public struct RemoteHostHistory: Equatable, Sendable {
    public static let capacity = 60  // 5 minutes at one poll per 5 s
    public static let maxGap: TimeInterval = 60

    /// Largest gap between two polls that still yields a CPU % for a given poll interval.
    public static func maxGap(forPollInterval interval: TimeInterval) -> TimeInterval {
        max(maxGap, interval * 2.5)
    }

    public private(set) var cpu: [Double] = []
    public private(set) var load: [Double] = []
    public private(set) var igpu: [Double] = []
    /// `docker stats` CPU % of the Jellyfin container (100 = one core).
    public private(set) var jellyfinCPU: [Double] = []
    /// Jellyfin's outgoing rate in Mbps, one point per poll from the second close-enough sample on.
    public private(set) var jellyfinNetMbps: [Double] = []
    /// Host CPU use between the last two close-enough polls.
    public private(set) var latestCPU: CPUUsage?
    /// Jellyfin's outgoing rate (bits per second) between the last two close-enough polls; nil on the first
    /// sample, after a counter reset or long gap, and while the container is not reported.
    public private(set) var latestJellyfinTxBps: Double?
    /// Whether `latestJellyfinTxBps` comes from the exact counter (false: docker's rounded NetIO).
    public private(set) var latestJellyfinTxExact = false
    private var lastTimes: CPUTimes?
    private var lastAt: Date?
    private var lastTx: NetCounter?
    private var lastTxAt: Date?
    private var lastRecordAt: Date?

    public init() {}

    public mutating func record(_ stats: RemoteHostStats, at now: Date, maxGap: TimeInterval = RemoteHostHistory.maxGap) {
        // Traces are drawn one point per poll, evenly spaced: after a long gap (HUD closed, host away) start
        // them again instead of joining the old points to the new ones.
        if let last = lastRecordAt, !(now > last && now.timeIntervalSince(last) <= maxGap) {
            resetTraces()
        }
        lastRecordAt = now
        let close = lastAt.map { now > $0 && now.timeIntervalSince($0) <= maxGap } ?? false
        if close, let prev = lastTimes, let cur = stats.cpuTimes, let usage = CPUUsage.between(prev, cur) {
            latestCPU = usage
            Self.append(usage.busy, to: &cpu)
        } else if !close {
            latestCPU = nil
        }
        if let l = stats.load1 { Self.append(l, to: &load) }
        if let busy = stats.gpu?.busyPercent { Self.append(Double(busy), to: &igpu) }
        // A stopped (or unreported) container is drawn at zero, so the points before a stop and after a restart
        // do not join up.
        Self.append(stats.jellyfin?.cpuPercent ?? 0, to: &jellyfinCPU)
        if let times = stats.cpuTimes {
            lastTimes = times
            lastAt = now
        }
        recordTx(stats.jellyfin?.tx, at: now, maxGap: maxGap)
    }

    /// Clears the drawn traces (e.g. when the poll interval changes their time scale); keeps the CPU and
    /// network baselines, so the next poll still yields a rate.
    public mutating func resetTraces() {
        cpu = []
        load = []
        igpu = []
        jellyfinCPU = []
        jellyfinNetMbps = []
    }

    /// First sample, a new counter (restart, other source) or a long gap only sets the baseline.
    private mutating func recordTx(_ tx: NetCounter?, at now: Date, maxGap: TimeInterval) {
        guard let tx else {
            latestJellyfinTxBps = nil
            // Nothing sent by a container that is not reported (see jellyfinCPU).
            Self.append(0, to: &jellyfinNetMbps)
            return
        }
        let close = lastTxAt.map { now > $0 && now.timeIntervalSince($0) <= maxGap } ?? false
        if close, let prev = lastTx, let lastTxAt,
           let bps = NetRate.bitsPerSecond(from: prev, at: lastTxAt, to: tx, at: now) {
            latestJellyfinTxBps = bps
            latestJellyfinTxExact = tx.isExact
            Self.append(bps / 1_000_000, to: &jellyfinNetMbps)
        } else {
            latestJellyfinTxBps = nil
        }
        lastTx = tx
        lastTxAt = now
    }

    private static func append(_ v: Double, to a: inout [Double]) {
        a.append(v)
        if a.count > capacity { a.removeFirst(a.count - capacity) }
    }
}

/// Bash script sent over `ssh <alias> bash -s` (stdin), strictly read-only, sectioned with `@@name` markers.
public enum RemoteProbe {
    public static let sessionsPython = """
    import json, os, sqlite3
    p = os.path.expanduser('~/.t3-voice/userdata/statev2.sqlite')
    try:
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        con = sqlite3.connect('file:' + p + '?mode=ro', uri=True, timeout=2, isolation_level=None)
        con.row_factory = sqlite3.Row
        con.execute('BEGIN')  # one read snapshot for both queries
        rows = [dict(r) for r in con.execute(\(pythonStringLiteral(T3SessionsQuery.sql)))]
        try:
            rows += [dict(r) for r in con.execute(\(pythonStringLiteral(T3SessionsQuery.subagentSQL)))]
        except sqlite3.OperationalError as e:
            # Older T3 versions have no subagents table; a busy or locked DB fails the whole read instead.
            if 'no such table' not in str(e) and 'no such column' not in str(e):
                raise
        con.execute('COMMIT')
        con.close()
        print(json.dumps(rows))
    except Exception as e:
        print(json.dumps({'error': type(e).__name__}))
    """

    public static let t3PortPython = """
    import json, os
    try:
        d = json.load(open(os.path.expanduser('~/.t3-voice/userdata/server-runtime.json')))
        pid = int(d.get('pid') or 0)
        # Only report the port while that T3 server process is alive (Linux /proc check, no signals sent).
        print(int(d.get('port') or 0) if pid > 0 and os.path.isdir('/proc/%d' % pid) else '')
    except Exception:
        print('')
    """

    /// `docker inspect` template: the PID on the first line, then one "8096/tcp -> 0.0.0.0:8096" line per
    /// published port (unpublished ports have no bindings and print nothing).
    static let jellyfinInspectFormat =
        "{{.State.Pid}}{{println}}{{range $p, $c := .NetworkSettings.Ports}}{{range $c}}{{$p}} -> {{.HostIp}}:{{.HostPort}}{{println}}{{end}}{{end}}"

    public static let script: String = """
    set +e
    export LC_ALL=C
    echo '@@nproc'; nproc 2>/dev/null
    echo '@@cpu'; grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2-
    echo '@@free'; free -m 2>/dev/null
    echo '@@load'; cat /proc/loadavg 2>/dev/null
    echo '@@stat'; head -n 1 /proc/stat 2>/dev/null
    echo '@@df'; df -BG / 2>/dev/null | tail -n 1
    echo '@@uptime'; uptime -p 2>/dev/null
    jf_stats=$(timeout 5 docker stats --no-stream --format '{{json .}}' jellyfin 2>/dev/null)
    echo '@@jellyfin'; printf '%s\\n' "$jf_stats"
    # One inspect gives the PID (for its exact network counters) and the published ports, in `docker port`'s
    # format. Skipped when docker stats returned nothing (container down, daemon hung).
    jf_inspect=''
    [ -n "$jf_stats" ] && jf_inspect=$(timeout 2 docker inspect -f '\(jellyfinInspectFormat)' jellyfin 2>/dev/null)
    echo '@@jellyfin_port'; printf '%s\\n' "$jf_inspect" | sed -n '2,5p'
    echo '@@jellyfin_net'
    jf_pid=$(printf '%s\\n' "$jf_inspect" | head -n 1)
    case "$jf_pid" in ''|0|*[!0-9]*) ;; *) echo "pid $jf_pid"; cat "/proc/$jf_pid/net/dev" 2>/dev/null ;; esac
    echo '@@gpu'
    for d in /sys/class/drm/card*/device; do
      if [ -r "$d/gpu_busy_percent" ]; then
        echo "busy $(cat "$d/gpu_busy_percent" 2>/dev/null)"
        echo "vram_used $(cat "$d/mem_info_vram_used" 2>/dev/null)"
        echo "vram_total $(cat "$d/mem_info_vram_total" 2>/dev/null)"
        break
      fi
    done
    echo '@@services'
    pgrep -f '[o]pencode serve' >/dev/null 2>&1 && echo opencode
    pgrep -f '[a]ntigravity(-hub)?-server' >/dev/null 2>&1 && echo 'antigravity server'
    echo '@@t3port'
    timeout 2 python3 - <<'PY'
    \(t3PortPython)
    PY
    echo '@@sessions'
    timeout 3 python3 - <<'PY'
    \(sessionsPython)
    PY
    echo '@@end'
    """

    static func pythonStringLiteral(_ s: String) -> String {
        let escaped = s
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "'''", with: "\\'\\'\\'")
        return "'''" + escaped + "'''"
    }

    public static func sections(_ text: String) -> [String: [String]] {
        var out: [String: [String]] = [:]
        var current: String?
        for line in text.components(separatedBy: .newlines) {
            if line.hasPrefix("@@") {
                current = String(line.dropFirst(2)).trimmingCharacters(in: .whitespaces)
                if let c = current, out[c] == nil { out[c] = [] }
                continue
            }
            guard let c = current else { continue }
            out[c, default: []].append(line)
        }
        return out
    }

    /// Parse the sectioned output. Missing / malformed sections leave fields nil.
    public static func parse(_ text: String) -> RemoteHostStats {
        let s = sections(text)
        var stats = RemoteHostStats()
        func lines(_ k: String) -> [String] {
            (s[k] ?? []).map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        }

        stats.cores = lines("nproc").first.flatMap { Int($0) }
        stats.cpuModel = lines("cpu").first

        for line in lines("free") where line.hasPrefix("Mem:") {
            let cols = line.split(separator: " ").compactMap { Int($0) }
            // total used free shared buff/cache available
            if let total = cols.first {
                stats.memTotalMB = total
                if cols.count >= 6 {
                    stats.memUsedMB = max(0, total - cols[5])
                    stats.memAvailableMB = cols[5]
                } else if cols.count >= 2 {
                    stats.memUsedMB = cols[1]
                }
                if cols.count >= 3 { stats.memFreeMB = cols[2] }
            }
        }
        for line in lines("free") where line.hasPrefix("Swap:") {
            let cols = line.split(separator: " ").compactMap { Int($0) }
            // total used free
            if cols.count >= 2 {
                stats.swapTotalMB = cols[0]
                stats.swapUsedMB = cols[1]
            }
        }
        stats.cpuTimes = lines("stat").first.flatMap(CPUTimes.parse)

        stats.load1 = lines("load").first?.split(separator: " ").first.flatMap { Double($0) }

        if let df = lines("df").first {
            let cols = df.split(separator: " ").map(String.init)
            // Filesystem 1G-blocks Used Available Use% Mounted
            if cols.count >= 3 {
                stats.diskTotalGB = Int(cols[1].replacingOccurrences(of: "G", with: ""))
                stats.diskUsedGB = Int(cols[2].replacingOccurrences(of: "G", with: ""))
            }
        }

        stats.uptime = lines("uptime").first.flatMap(compactUptime)

        if let jf = lines("jellyfin").first(where: { $0.hasPrefix("{") }),
           let data = jf.data(using: .utf8),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            let mem = (obj["MemUsage"] as? String).flatMap { parseDockerBytes($0.components(separatedBy: "/").first ?? "") }
            let memPct = (obj["MemPerc"] as? String).flatMap(parsePercent)
            let cpuPct = (obj["CPUPerc"] as? String).flatMap(parsePercent)
            if let mem, let memPct, let cpuPct {
                // Exact counter from the container's namespace; docker's rounded NetIO ("rx / tx") otherwise.
                let tx = procNetDevTx(lines("jellyfin_net"))
                    ?? (obj["NetIO"] as? String).flatMap(netIOTx).map { NetCounter(txBytes: $0, source: .dockerNetIO) }
                stats.jellyfin = JellyfinStats(memBytes: mem, memPercent: memPct, cpuPercent: cpuPct, tx: tx)
            }
        }

        for line in lines("jellyfin_port") {
            // "8096/tcp -> 0.0.0.0:8096"
            guard line.hasPrefix("8096/") || stats.jellyfinPort == nil,
                  let arrow = line.range(of: "->") else { continue }
            let host = line[arrow.upperBound...].trimmingCharacters(in: .whitespaces)
            if let p = host.split(separator: ":").last.flatMap({ Int($0) }) {
                if line.contains("/tcp") { stats.jellyfinPort = p }
                if line.hasPrefix("8096/") { break }
            }
        }

        var gpu = IGPUStats()
        var sawGpu = false
        for line in lines("gpu") {
            let parts = line.split(separator: " ", maxSplits: 1).map(String.init)
            guard parts.count == 2 else { continue }
            switch parts[0] {
            case "busy": gpu.busyPercent = Int(parts[1]); sawGpu = sawGpu || gpu.busyPercent != nil
            case "vram_used": gpu.vramUsedBytes = UInt64(parts[1]); sawGpu = sawGpu || gpu.vramUsedBytes != nil
            case "vram_total": gpu.vramTotalBytes = UInt64(parts[1]); sawGpu = sawGpu || gpu.vramTotalBytes != nil
            default: break
            }
        }
        if sawGpu { stats.gpu = gpu }

        stats.services = lines("services")
        stats.t3Port = lines("t3port").first.flatMap { Int($0) }.flatMap { $0 > 0 ? $0 : nil }

        if let json = lines("sessions").first(where: { $0.hasPrefix("[") }),
           let data = json.data(using: .utf8),
           let rows = try? JSONDecoder().decode([T3SessionRow].self, from: data) {
            stats.sessionRows = rows
        }
        return stats
    }

    /// "up 5 days, 17 hours, 44 minutes" → "up 5d 17h"; "up 3 hours, 2 minutes" → "up 3h 2m".
    public static func compactUptime(_ s: String) -> String? {
        let lower = s.lowercased()
        guard lower.hasPrefix("up") else { return nil }
        var weeks = 0, days = 0, hours = 0, minutes = 0
        let scanner = lower.dropFirst(2).split(separator: ",")
        for chunk in scanner {
            let p = chunk.trimmingCharacters(in: .whitespaces).split(separator: " ")
            guard p.count == 2, let n = Int(p[0]) else { continue }
            if p[1].hasPrefix("year") { days += n * 365 }
            else if p[1].hasPrefix("week") { weeks += n }
            else if p[1].hasPrefix("day") { days += n }
            else if p[1].hasPrefix("hour") { hours += n }
            else if p[1].hasPrefix("minute") { minutes += n }
        }
        days += weeks * 7
        if days > 0 { return "up \(days)d \(hours)h" }
        if hours > 0 { return "up \(hours)h \(minutes)m" }
        return "up \(minutes)m"
    }

    /// "416.8MiB" → bytes. Accepts B, kB/KiB, MB/MiB, GB/GiB.
    public static func parseDockerBytes(_ s: String) -> UInt64? {
        let t = s.trimmingCharacters(in: .whitespaces)
        guard let idx = t.firstIndex(where: { $0.isLetter }) else { return nil }
        guard let value = Double(t[..<idx].trimmingCharacters(in: .whitespaces)) else { return nil }
        let unit = t[idx...].lowercased()
        let mult: Double
        switch unit {
        case "b": mult = 1
        case "kb": mult = 1_000
        case "kib": mult = 1_024
        case "mb": mult = 1_000_000
        case "mib": mult = 1_048_576
        case "gb": mult = 1_000_000_000
        case "gib": mult = 1_073_741_824
        case "tb": mult = 1_000_000_000_000
        case "tib": mult = 1_099_511_627_776
        default: return nil
        }
        return UInt64(max(0, value * mult))
    }

    /// "64.5MB / 934MB" (received / sent, from the container's side) → sent bytes.
    public static func netIOTx(_ s: String) -> UInt64? {
        let parts = s.components(separatedBy: "/")
        guard parts.count == 2 else { return nil }
        return parseDockerBytes(parts[1])
    }

    /// `pid N` then `/proc/N/net/dev` → transmitted bytes summed over every interface but `lo`, with the PID
    /// as the counter's epoch. Nil without a PID or a parsable interface line.
    public static func procNetDevTx(_ lines: [String]) -> NetCounter? {
        guard let pidLine = lines.first(where: { $0.hasPrefix("pid ") }) else { return nil }
        let pid = pidLine.dropFirst(4).trimmingCharacters(in: .whitespaces)
        guard !pid.isEmpty, pid.allSatisfy(\.isNumber) else { return nil }
        var total: UInt64 = 0
        var found = false
        for line in lines where !line.contains("|") {
            // "eth0: 64501874  370645 0 0 0 0 0 0 934280508 381592 …" (receive 8 columns, then transmit bytes).
            guard let colon = line.firstIndex(of: ":") else { continue }
            let name = line[..<colon].trimmingCharacters(in: .whitespaces)
            guard !name.isEmpty, name != "lo", !name.contains(" ") else { continue }
            let cols = line[line.index(after: colon)...].split(whereSeparator: { $0 == " " || $0 == "\t" })
            guard cols.count >= 9, let tx = UInt64(cols[8]) else { continue }
            let (sum, overflow) = total.addingReportingOverflow(tx)
            guard !overflow else { return nil }
            total = sum
            found = true
        }
        return found ? NetCounter(txBytes: total, source: .procNetDev, epoch: pid) : nil
    }

    static func parsePercent(_ s: String) -> Double? {
        Double(s.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "%", with: ""))
    }
}

// MARK: - T3 Code Sessions (read-only SQLite on statev2.sqlite)

public enum T3SessionsQuery {
    /// Runs that are still in flight, joined to their thread projection. Read-only.
    public static let sql = """
    SELECT r.run_id AS run_id,
           r.thread_id AS thread_id,
           r.status AS status,
           r.provider AS provider,
           r.provider_instance_id AS provider_instance_id,
           r.requested_at AS requested_at,
           CASE WHEN json_valid(r.payload_json) THEN json_extract(r.payload_json, '$.modelSelection') END AS model_selection,
           CASE WHEN json_valid(r.payload_json) THEN json_extract(r.payload_json, '$.startedAt') END AS started_at,
           t.title AS title,
           t.runtime_mode AS runtime_mode,
           CASE WHEN json_valid(t.payload_json) THEN json_extract(t.payload_json, '$.branch') END AS branch,
           CASE WHEN json_valid(t.payload_json) THEN json_extract(t.payload_json, '$.worktreePath') END AS worktree_path
    FROM orchestration_v2_projection_runs r
    LEFT JOIN orchestration_v2_projection_threads t ON t.thread_id = r.thread_id
    WHERE r.status IN ('queued', 'preparing', 'starting', 'running', 'waiting')
      AND (t.deleted_at IS NULL)
    ORDER BY r.requested_at DESC
    LIMIT 50
    """

    /// Status given to threads that `subagentSQL` finds: the thread's own run has ended, but subagents it
    /// started are still working (T3 shows the thread as "Waiting · N active agents").
    public static let subagentsStatus = "subagents"

    /// Threads with live subagents (`pending` / `running` / `waiting`; a parked `idle` child holds nothing
    /// open). One row per thread, with the spawning run's model and the earliest live subagent's start.
    /// Read-only. Run after `sql` and ignore its failure: older T3 versions have no subagents table.
    public static let subagentSQL = """
    SELECT r.run_id AS run_id,
           a.thread_id AS thread_id,
           '\(subagentsStatus)' AS status,
           r.provider AS provider,
           r.provider_instance_id AS provider_instance_id,
           r.requested_at AS requested_at,
           CASE WHEN json_valid(r.payload_json) THEN json_extract(r.payload_json, '$.modelSelection') END AS model_selection,
           MIN(a.started_at) AS started_at,
           t.title AS title,
           t.runtime_mode AS runtime_mode,
           CASE WHEN json_valid(t.payload_json) THEN json_extract(t.payload_json, '$.branch') END AS branch,
           CASE WHEN json_valid(t.payload_json) THEN json_extract(t.payload_json, '$.worktreePath') END AS worktree_path,
           CAST(COUNT(*) AS TEXT) AS active_subagents
    FROM orchestration_v2_projection_subagents a
    JOIN orchestration_v2_projection_threads t ON t.thread_id = a.thread_id
    LEFT JOIN orchestration_v2_projection_runs r ON r.run_id = a.run_id
    WHERE a.status IN ('pending', 'running', 'waiting')
      AND a.completed_at IS NULL
      AND t.deleted_at IS NULL
    GROUP BY a.thread_id
    ORDER BY MIN(a.started_at) DESC
    LIMIT 50
    """

    public static let columns = [
        "run_id", "thread_id", "status", "provider", "provider_instance_id", "requested_at",
        "model_selection", "started_at", "title", "runtime_mode", "branch", "worktree_path",
        "active_subagents",
    ]
}

public struct T3SessionRow: Codable, Equatable, Sendable {
    public var run_id: String?
    public var thread_id: String?
    public var status: String?
    public var provider: String?
    public var provider_instance_id: String?
    public var requested_at: String?
    /// JSON text of `$.modelSelection`: `{"model": "...", "options": [{"id": "effort", "value": "xhigh"}, ...]}`
    /// (older payloads use an options object).
    public var model_selection: String?
    public var started_at: String?
    public var title: String?
    public var runtime_mode: String?
    public var branch: String?
    public var worktree_path: String?
    /// Live subagent count (text), only on `subagentSQL` rows.
    public var active_subagents: String?

    public init(
        run_id: String? = nil,
        thread_id: String? = nil,
        status: String? = nil,
        provider: String? = nil,
        provider_instance_id: String? = nil,
        requested_at: String? = nil,
        model_selection: String? = nil,
        started_at: String? = nil,
        title: String? = nil,
        runtime_mode: String? = nil,
        branch: String? = nil,
        worktree_path: String? = nil,
        active_subagents: String? = nil
    ) {
        self.run_id = run_id
        self.thread_id = thread_id
        self.status = status
        self.provider = provider
        self.provider_instance_id = provider_instance_id
        self.requested_at = requested_at
        self.model_selection = model_selection
        self.started_at = started_at
        self.title = title
        self.runtime_mode = runtime_mode
        self.branch = branch
        self.worktree_path = worktree_path
        self.active_subagents = active_subagents
    }

    /// Build from a column-name → text dictionary (local SQLite reader).
    public init(columns: [String: String]) {
        self.init(
            run_id: columns["run_id"],
            thread_id: columns["thread_id"],
            status: columns["status"],
            provider: columns["provider"],
            provider_instance_id: columns["provider_instance_id"],
            requested_at: columns["requested_at"],
            model_selection: columns["model_selection"],
            started_at: columns["started_at"],
            title: columns["title"],
            runtime_mode: columns["runtime_mode"],
            branch: columns["branch"],
            worktree_path: columns["worktree_path"],
            active_subagents: columns["active_subagents"]
        )
    }
}

public struct T3Session: Identifiable, Equatable, Sendable {
    public let id: String
    public let title: String
    public let status: String
    public let model: String?
    public let effort: String?
    public let fastMode: Bool
    public let runtimeMode: String?
    public let branch: String?
    public let provider: String?
    public let startedAt: Date?
    /// Live subagents, when the thread is listed only because of them (status `subagents`).
    public let activeSubagents: Int

    public init(
        id: String,
        title: String,
        status: String,
        model: String?,
        effort: String?,
        fastMode: Bool,
        runtimeMode: String?,
        branch: String?,
        provider: String?,
        startedAt: Date?,
        activeSubagents: Int = 0
    ) {
        self.id = id
        self.title = title
        self.status = status
        self.model = model
        self.effort = effort
        self.fastMode = fastMode
        self.runtimeMode = runtimeMode
        self.branch = branch
        self.provider = provider
        self.startedAt = startedAt
        self.activeSubagents = activeSubagents
    }

    public var isRunning: Bool { status == "running" }

    /// Its own run ended, but subagents it started are still working.
    public var isWaitingOnSubagents: Bool { status == T3SessionsQuery.subagentsStatus }

    /// Doing work right now (green dot): running, or waiting on its subagents.
    public var isWorking: Bool { isRunning || isWaitingOnSubagents }

    /// Right-hand text of a session row: "6m"; "1 agent · 6m"; "waiting · 2h 19m".
    public func elapsedLabel(now: Date) -> String {
        let el = elapsed(now: now) ?? ""
        let lead: String
        if isRunning {
            return el
        } else if isWaitingOnSubagents {
            lead = activeSubagents == 1 ? "1 agent" : "\(max(1, activeSubagents)) agents"
        } else {
            lead = status
        }
        return el.isEmpty ? lead : "\(lead) · \(el)"
    }

    /// Non-model spec parts: effort, "fast", runtime mode, branch.
    public var specTail: [String] {
        var parts: [String] = []
        if let effort, !effort.isEmpty { parts.append(effort) }
        if fastMode { parts.append("fast") }
        if let runtimeMode, !runtimeMode.isEmpty { parts.append(runtimeMode) }
        if let branch, !branch.isEmpty { parts.append(branch) }
        return parts
    }

    public func elapsed(now: Date) -> String? {
        guard let startedAt else { return nil }
        return T3SessionMapper.elapsed(from: startedAt, now: now)
    }
}

public enum T3SessionMapper {
    public static func map(_ rows: [T3SessionRow]) -> [T3Session] {
        var seen = Set<String>()
        var out: [T3Session] = []
        // Per thread keep the most active run (running beats a queued follow-up), then the newest.
        let sorted = rows.sorted { a, b in
            let ra = statusRank(a.status), rb = statusRank(b.status)
            if ra != rb { return ra < rb }
            let da = startDate(a) ?? .distantPast
            let db = startDate(b) ?? .distantPast
            return da > db
        }
        for row in sorted {
            let key = row.thread_id ?? row.run_id ?? UUID().uuidString
            guard !seen.contains(key) else { continue }
            seen.insert(key)
            let sel = modelSelection(row.model_selection)
            let title = (row.title?.trimmingCharacters(in: .whitespacesAndNewlines)).flatMap { $0.isEmpty ? nil : $0 }
                ?? "Untitled thread"
            out.append(T3Session(
                id: key,
                title: title,
                status: row.status ?? "running",
                model: sel.model.map(modelDisplayName),
                effort: sel.effort,
                fastMode: sel.fast,
                runtimeMode: row.runtime_mode,
                branch: row.branch,
                provider: row.provider_instance_id ?? row.provider,
                startedAt: startDate(row),
                activeSubagents: row.active_subagents.flatMap { Int($0) } ?? 0
            ))
        }
        // Display order: newest first.
        return out.sorted { ($0.startedAt ?? .distantPast) > ($1.startedAt ?? .distantPast) }
    }

    /// Per thread, any in-flight run of its own beats "waiting on subagents".
    static func statusRank(_ status: String?) -> Int {
        switch status {
        case "running": return 0
        case "waiting": return 1
        case "starting": return 2
        case "preparing": return 3
        case "queued": return 4
        case T3SessionsQuery.subagentsStatus?: return 5
        default: return 6
        }
    }

    static func startDate(_ row: T3SessionRow) -> Date? {
        if let s = row.started_at, let d = AntigravityUsageParser.parseISO(s) { return d }
        if let s = row.requested_at, let d = AntigravityUsageParser.parseISO(s) { return d }
        return nil
    }

    /// Model id, effort and fast mode out of `$.modelSelection` (options as `[{id, value}]` or `{key: value}`).
    public static func modelSelection(_ json: String?) -> (model: String?, effort: String?, fast: Bool) {
        guard let json, let data = json.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return (nil, nil, false)
        }
        let model = obj["model"] as? String
        var options: [String: Any] = [:]
        if let arr = obj["options"] as? [[String: Any]] {
            for item in arr {
                if let id = item["id"] as? String { options[id] = item["value"] }
            }
        } else if let dict = obj["options"] as? [String: Any] {
            options = dict
        }
        let effort = (options["effort"] as? String) ?? (options["reasoningEffort"] as? String)
        let fast = (options["fastMode"] as? Bool) ?? ((options["fastMode"] as? NSNumber)?.boolValue ?? false)
        return (model, effort, fast)
    }

    /// "claude-opus-5-5" → "Opus 5.5"; "claude-sonnet-4-5-20250929" → "Sonnet 4.5"; others unchanged.
    public static func modelDisplayName(_ raw: String) -> String {
        var id = raw.trimmingCharacters(in: .whitespaces)
        if let slash = id.lastIndex(of: "/") { id = String(id[id.index(after: slash)...]) }
        if let bracket = id.firstIndex(of: "[") { id = String(id[..<bracket]) }
        guard id.lowercased().hasPrefix("claude-") else { return raw }
        var tokens = id.dropFirst("claude-".count).split(separator: "-").map(String.init)
        if let last = tokens.last, last.count == 8, Int(last) != nil { tokens.removeLast() }
        guard let family = tokens.first, family.allSatisfy({ $0.isLetter }) else { return raw }
        let nums = tokens.dropFirst().prefix { Int($0) != nil }
        let rest = tokens.dropFirst(1 + nums.count)
        var name = family.prefix(1).uppercased() + family.dropFirst()
        if !nums.isEmpty { name += " " + nums.joined(separator: ".") }
        if !rest.isEmpty { name += " " + rest.joined(separator: " ") }
        return name
    }

    /// "17m", "2h 19m", "3d 4h", "<1m".
    public static func elapsed(from start: Date, now: Date) -> String {
        let mins = Int(max(0, now.timeIntervalSince(start)) / 60)
        let days = mins / 1440
        let hours = (mins % 1440) / 60
        let minutes = mins % 60
        if days >= 1 { return "\(days)d \(hours)h" }
        if hours >= 1 { return "\(hours)h \(minutes)m" }
        if minutes >= 1 { return "\(minutes)m" }
        return "<1m"
    }

    /// One-line sessions strip: "2 sessions" + "Opus 5.5 · high, xhigh".
    public static func stripSummary(_ sessions: [T3Session]) -> SessionStripSummary {
        guard !sessions.isEmpty else {
            return SessionStripSummary(title: "No running sessions", detail: "", hasSessions: false)
        }
        let title = sessions.count == 1 ? "1 session" : "\(sessions.count) sessions"
        return SessionStripSummary(title: title, detail: modelsInUse(sessions), hasSessions: true)
    }

    /// Models in use, each with its distinct efforts: "Opus 5.5 · high, xhigh".
    /// Several models: the most used first (ties keep list order), joined by " / ".
    /// Efforts (case-insensitively distinct, first spelling kept) run low → max; unknown efforts follow in list order. Sessions without a model add only their
    /// efforts, at the end.
    public static func modelsInUse(_ sessions: [T3Session]) -> String {
        struct Group {
            let model: String?
            var count = 0
            var efforts: [String] = []
        }
        var groups: [Group] = []
        for s in sessions {
            let model = s.model.flatMap { $0.trimmingCharacters(in: .whitespaces).isEmpty ? nil : $0 }
            let idx: Int
            if let i = groups.firstIndex(where: { $0.model == model }) {
                idx = i
            } else {
                groups.append(Group(model: model))
                idx = groups.count - 1
            }
            groups[idx].count += 1
            if let e = s.effort?.trimmingCharacters(in: .whitespaces), !e.isEmpty,
               !groups[idx].efforts.contains(where: { $0.caseInsensitiveCompare(e) == .orderedSame }) {
                groups[idx].efforts.append(e)
            }
        }
        let ordered = groups.enumerated()
            .sorted { a, b in
                // Named models first (most used first, ties keep list order); model-less efforts last.
                let na = a.element.model == nil, nb = b.element.model == nil
                if na != nb { return nb }
                if a.element.count != b.element.count { return a.element.count > b.element.count }
                return a.offset < b.offset
            }
            .map(\.element)
        let parts: [String] = ordered.compactMap { g in
            let efforts = sortEfforts(g.efforts).joined(separator: ", ")
            switch (g.model, efforts.isEmpty) {
            case (let m?, false): return "\(m) · \(efforts)"
            case (let m?, true): return m
            case (nil, false): return efforts
            case (nil, true): return nil
            }
        }
        return parts.joined(separator: " / ")
    }

    private static let effortOrder = ["minimal", "low", "medium", "high", "xhigh", "max"]

    static func sortEfforts(_ efforts: [String]) -> [String] {
        efforts.enumerated().sorted { a, b in
            let ra = effortOrder.firstIndex(of: a.element.lowercased()) ?? effortOrder.count
            let rb = effortOrder.firstIndex(of: b.element.lowercased()) ?? effortOrder.count
            return ra != rb ? ra < rb : a.offset < b.offset
        }.map(\.element)
    }
}

/// Text of the collapsed sessions strip.
public struct SessionStripSummary: Equatable, Sendable {
    /// "2 sessions", "1 session", "No running sessions".
    public let title: String
    /// Models and efforts in use, e.g. "Opus 5.5 · high, xhigh"; empty when there are no sessions.
    public let detail: String
    public let hasSessions: Bool

    public init(title: String, detail: String, hasSessions: Bool) {
        self.title = title
        self.detail = detail
        self.hasSessions = hasSessions
    }
}

/// What the sessions strip shows for one host, from that host's last sessions fetch.
public struct SessionsStripState: Equatable, Sendable {
    /// Nil until the first good fetch (or when the remote T3 query failed).
    public let sessions: [T3Session]?
    /// Other services seen on a remote host ("opencode", "antigravity server").
    public let services: [String]
    public let isRemote: Bool
    public let t3Port: Int?
    public let updatedAt: Date?
    /// The latest refresh failed; `sessions` (if any) is the last good list.
    public let failed: Bool
    /// Host unreachable: `.some(lastSeen)` (lastSeen nil = never seen). Nil when reachable or local.
    public let unreachableSince: Date??

    public init(
        sessions: [T3Session]?,
        services: [String] = [],
        isRemote: Bool,
        t3Port: Int? = nil,
        updatedAt: Date?,
        failed: Bool,
        unreachableSince: Date?? = nil
    ) {
        self.sessions = sessions
        self.services = services
        self.isRemote = isRemote
        self.t3Port = t3Port
        self.updatedAt = updatedAt
        self.failed = failed
        self.unreachableSince = unreachableSince
    }

    /// A remote host's strip from its last stats poll. `sessionsUpdatedAt` is when its sessions list was last
    /// fetched fresh; a list carried over from an earlier poll (`sessionRowsStale`) shows as stale, not gone.
    public static func remote(
        stats: RemoteHostStats?,
        sessionsUpdatedAt: Date?,
        pollFailed: Bool,
        unreachableSince: Date?? = nil
    ) -> SessionsStripState {
        SessionsStripState(
            sessions: stats?.sessionRows.map(T3SessionMapper.map),
            services: stats?.services ?? [],
            isRemote: true,
            t3Port: stats?.t3Port,
            updatedAt: sessionsUpdatedAt,
            failed: pollFailed || stats?.sessionRowsStale == true || (stats != nil && stats?.sessionRows == nil),
            unreachableSince: unreachableSince
        )
    }

    public var summary: SessionStripSummary? { sessions.map(T3SessionMapper.stripSummary) }

    /// Last good list after a failed refresh, or the host is unreachable.
    public var isStale: Bool { failed || unreachableSince != nil }

    public var title: String { summary?.title ?? "Sessions" }

    /// Green dot only for current data with sessions; grey (outlined) otherwise.
    public var showsWorkingDot: Bool { summary?.hasSessions == true && !isStale }

    /// Rows or an "also up" line to unfold.
    public var canExpand: Bool {
        guard let sessions else { return false }
        return !sessions.isEmpty || !services.isEmpty
    }

    /// "T3" on this Mac; "T3 :3783" or "T3 not running" on a remote host.
    public var sourceText: String {
        isRemote ? (t3Port.map { "T3 :\($0)" } ?? "T3 not running") : "T3"
    }

    /// Without a list: "checking…", "unavailable", "unreachable · last seen 5m ago".
    public func statusText(now: Date) -> String {
        if let since = unreachableSince {
            return "unreachable · last seen " + (since.map { UsageMath.ago($0, now: now) } ?? "never")
        }
        return failed ? "unavailable" : "checking…"
    }

    /// Collapsed: the models and efforts in use. Expanded: where the rows come from ("T3", "T3 :3783").
    /// Stale data adds "last seen …" (or "unreachable · last seen …").
    public func detail(now: Date, expanded: Bool) -> String {
        guard let summary else { return statusText(now: now) }
        var parts: [String] = []
        if expanded {
            parts.append(sourceText)
        } else if !summary.detail.isEmpty {
            parts.append(summary.detail)
        }
        if unreachableSince != nil {
            parts.append(statusText(now: now))
        } else if failed {
            parts.append("last seen " + (updatedAt.map { UsageMath.ago($0, now: now) } ?? "never"))
        }
        return parts.joined(separator: " · ")
    }

    /// VoiceOver: "2 sessions, Opus 5.5, high, xhigh" (separators read as pauses, not "middle dot").
    public func accessibilityLabel(now: Date, expanded: Bool) -> String {
        let detail = detail(now: now, expanded: expanded)
            .replacingOccurrences(of: " / ", with: "; ")
            .replacingOccurrences(of: " · ", with: ", ")
        return detail.isEmpty ? title : "\(title), \(detail)"
    }

    /// Hover text: "2 sessions · T3" plus the models line.
    public func helpText(now: Date) -> String {
        guard let summary else { return "Sessions: " + statusText(now: now) }
        var first = [summary.title, sourceText]
        if unreachableSince != nil {
            first.append(statusText(now: now))
        } else if failed {
            first.append("last seen " + (updatedAt.map { UsageMath.ago($0, now: now) } ?? "never"))
        }
        var lines = [first.joined(separator: " · ")]
        if !summary.detail.isEmpty { lines.append(summary.detail) }
        return lines.joined(separator: "\n")
    }
}
