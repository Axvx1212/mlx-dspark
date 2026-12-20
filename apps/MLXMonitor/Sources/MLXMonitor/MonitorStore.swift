import AppKit
import Darwin
import Foundation
import MLXMonitorCore
import Observation

@MainActor
@Observable
final class MonitorStore {
    nonisolated static let primaryPort = 18129
    nonisolated static let primaryLabel = "local.inkling-mlx"
    nonisolated static let defaultModelRepo = DefaultModel.repo
    /// Physical unified memory (sysctl hw.memsize), used to hide presets this Mac cannot run.
    nonisolated static let physicalMemoryBytes: UInt64 = HardwareSampler.sysctlUInt64("hw.memsize") ?? 0
    /// Fanless Macs (e.g. MacBook Air) never show the Fans row.
    nonisolated static let hasFans: Bool = FanProbe.detectHasFans()
    nonisolated static let mlxDsparkBinary = "\(NSHomeDirectory())/.local/share/inkling-mlx/venv/bin/mlx-dspark"
    nonisolated static let baseDataDir = "\(NSHomeDirectory())/.local/share/inkling-mlx"

    private enum LoopMode: Equatable {
        case openHUD
        case loading
        case detailedActive
        case detailedIdle
        case compactHeartbeat
        case stopped
    }

    // MARK: - Observable HUD State (Updated only while HUD is open, or on open)

    private(set) var instances: [ModelInstanceSnapshot] = []
    private(set) var hardware: HardwareSnapshot = HardwareSnapshot()
    private(set) var fanStatus: String = "Checking fan control"
    private(set) var fanDetail: String = ""

    var displayDensity: DisplayDensity {
        didSet {
            if oldValue != displayDensity {
                UserDefaults.standard.set(displayDensity.rawValue, forKey: "mlxMonitor.displayDensity")
                emitMenuBarIfChanged()
                rescheduleLoopIfNeeded()
            }
        }
    }

    var snippetFormat: QuerySnippetFormat {
        didSet {
            if oldValue != snippetFormat {
                UserDefaults.standard.set(snippetFormat.rawValue, forKey: "mlxMonitor.snippetFormat")
            }
        }
    }

    /// Tallest the HUD content may be on the current screen (set by AppDelegate); cards scroll beyond it.
    var hudMaxContentHeight: CGFloat = 0

    /// The host bar's usage button is on: the usage limits view replaces the cards (Esc or the button returns).
    var usageViewOpen: Bool = false

    var statusBanner: String?
    var copiedPort: Int?
    var verifyingPort: Int?
    var verifiedPort: Int?
    var modelCatalog: [ModelCatalogEntry] = []
    var isLoadingCatalog: Bool = false

    var isPinned: Bool = false {
        didSet {
            if oldValue != isPinned {
                onPinnedChanged?(isPinned)
            }
        }
    }

    var isPopoverOpen: Bool = false {
        didSet {
            hosts.setPopoverOpen(isPopoverOpen)
            if isPopoverOpen {
                syncHudPropertiesFromLatest()
                rescheduleLoopIfNeeded(forceRestart: true)
                Task { @MainActor [weak self] in
                    await self?.refreshNow(fullDiscovery: true)
                }
            } else {
                rescheduleLoopIfNeeded()
            }
        }
    }

    // MARK: - Background Live State (Ignored by SwiftUI while HUD is closed)

    @ObservationIgnored private var latestInstances: [ModelInstanceSnapshot] = []
    @ObservationIgnored private var latestHardware: HardwareSnapshot = HardwareSnapshot()
    @ObservationIgnored private var latestFanStatus: String = "Checking fan control"
    @ObservationIgnored private var latestFanDetail: String = ""
    @ObservationIgnored private var lastEmittedMenuBar: MenuBarPresentation?

    @ObservationIgnored var onMenuBarChanged: ((MenuBarPresentation) -> Void)?
    @ObservationIgnored var onPinnedChanged: ((Bool) -> Void)?

    /// Host selector, usage limits, T3 sessions and remote-host stats (polled only while the HUD is open).
    @ObservationIgnored let hosts = HostDataModel()

    @ObservationIgnored private let hardwareSampler = HardwareSampler()
    @ObservationIgnored private let discovery = InstanceDiscovery()
    @ObservationIgnored private var clients: [Int: ServerClient] = [:]
    @ObservationIgnored private var managedPorts: Set<Int> = []
    @ObservationIgnored private var knownProcessesByPort: [Int: DiscoveredProcess] = [:]

    @ObservationIgnored private var processWatchers: [Int32: DispatchSourceProcess] = [:]
    @ObservationIgnored private var memoryPressureSource: DispatchSourceMemoryPressure?
    @ObservationIgnored private var sseDecayWorkItem: DispatchWorkItem?
    @ObservationIgnored private var loopTask: Task<Void, Never>?
    @ObservationIgnored private var currentLoopMode: LoopMode?
    @ObservationIgnored private var started: Bool = false

    @ObservationIgnored private var isRefreshing: Bool = false
    @ObservationIgnored private var pendingRefresh: Bool = false
    @ObservationIgnored private var pendingFullDiscovery: Bool = false
    @ObservationIgnored private var openTickCount: Int = 0
    @ObservationIgnored private var lastFanCheck: CFAbsoluteTime = 0

    init() {
        let saved = UserDefaults.standard.string(forKey: "mlxMonitor.displayDensity")
        self.displayDensity = saved.flatMap(DisplayDensity.init(rawValue:)) ?? .compact
        let savedFmt = UserDefaults.standard.string(forKey: "mlxMonitor.snippetFormat")
        self.snippetFormat = savedFmt.flatMap(QuerySnippetFormat.init(rawValue:)) ?? .curl
    }

    func start() {
        guard !started else { return }
        started = true

        installMemoryPressureWatcher()
        latestHardware = hardwareSampler.sampleMemoryBasic()
        emitMenuBarIfChanged()

        Task { @MainActor [weak self] in
            guard let self else { return }
            await self.refreshNow(fullDiscovery: true)
            self.rescheduleLoopIfNeeded()
        }
    }

    func stop() {
        started = false
        loopTask?.cancel()
        loopTask = nil
        currentLoopMode = nil
        sseDecayWorkItem?.cancel()
        sseDecayWorkItem = nil
        memoryPressureSource?.cancel()
        memoryPressureSource = nil
        for src in processWatchers.values {
            src.cancel()
        }
        processWatchers.removeAll()
        for c in clients.values {
            c.stop()
        }
        clients.removeAll()
    }

    // MARK: - HUD Derived Aggregates

    var readyInstances: [ModelInstanceSnapshot] {
        instances.filter { $0.state.isReadyLike }
    }

    var loadingInstances: [ModelInstanceSnapshot] {
        instances.filter { $0.state.isLoadingLike }
    }

    var activeInstances: [ModelInstanceSnapshot] {
        instances.filter { $0.state.isActiveInference }
    }

    var aggregateLiveTps: Double {
        instances.reduce(0.0) { $0 + $1.liveTps }
    }

    var totalActiveStreams: Int {
        instances.reduce(0) { acc, inst in
            acc + max(inst.activeRequests, inst.activeStreamIds)
        }
    }

    var totalMlxMemoryBytes: UInt64 {
        instances.reduce(0) { $0 + $1.effectiveMemoryBytes }
    }

    var freeMemoryBytes: UInt64 {
        hardware.totalMemoryBytes > hardware.usedMemoryBytes
            ? (hardware.totalMemoryBytes - hardware.usedMemoryBytes)
            : 0
    }

    var estimatedParallelSlotsRemaining: Int {
        ParallelCapacity.slotsRemaining(
            freeBytes: freeMemoryBytes,
            slotBytes: parallelSlotBytes(instances),
            pressure: hardware.memoryPressure
        )
    }

    var canSafelySpawnParallel: Bool {
        ParallelCapacity.canSpawn(
            freeBytes: freeMemoryBytes,
            slotBytes: parallelSlotBytes(instances),
            pressure: hardware.memoryPressure
        )
    }

    /// Display name of the model "+ Parallel" would spawn (the primary's reported model, else Ornith).
    var parallelTargetName: String {
        parallelTarget(instances).displayName
    }

    /// "Needs at least 9 GB free RAM…" text for the current parallel target.
    var parallelRequiredLabel: String {
        ParallelCapacity.requiredLabel(slotBytes: parallelSlotBytes(instances))
    }

    /// Display name the "Load" button would load on an unloaded instance.
    func loadTargetName(for inst: ModelInstanceSnapshot) -> String {
        DefaultModel.loadTarget(reported: inst.modelName, totalRamGB: Self.physicalMemoryGB).displayName
    }

    nonisolated static var physicalMemoryGB: Double {
        Double(physicalMemoryBytes) / 1_073_741_824.0
    }

    private func parallelTarget(_ list: [ModelInstanceSnapshot]) -> (repo: String, mode: String, displayName: String) {
        let primary = list.first { $0.isPrimary }
        return DefaultModel.loadTarget(reported: primary?.modelName, totalRamGB: Self.physicalMemoryGB)
    }

    private func parallelSlotBytes(_ list: [ModelInstanceSnapshot]) -> UInt64 {
        let primary = list.first { $0.isPrimary }
        let measured = (primary?.state.isReadyLike ?? false) ? (primary?.effectiveMemoryBytes ?? 0) : 0
        return ParallelCapacity.slotBytes(model: parallelTarget(list).repo, measuredBytes: measured)
    }

    /// "M4 · 16 GB" for the host selector.
    var localHostSpec: String {
        let mem = Self.physicalMemoryBytes > 0 ? Self.physicalMemoryBytes : hardware.totalMemoryBytes
        return HostSpec.local(chipName: hardware.chipName, memoryBytes: mem)
    }

    // MARK: - Non-Observed AppKit Accessors

    var currentMenuBar: MenuBarPresentation {
        MenuBarPresenter.derive(
            instances: latestInstances,
            hardware: latestHardware,
            displayDensity: displayDensity
        )
    }

    var canSafelySpawnParallelLive: Bool {
        let free = latestHardware.totalMemoryBytes > latestHardware.usedMemoryBytes
            ? (latestHardware.totalMemoryBytes - latestHardware.usedMemoryBytes)
            : 0
        return ParallelCapacity.canSpawn(
            freeBytes: free,
            slotBytes: parallelSlotBytes(latestInstances),
            pressure: latestHardware.memoryPressure
        )
    }

    // MARK: - Kernel Event Watchers

    private func installMemoryPressureWatcher() {
        guard memoryPressureSource == nil else { return }
        let src = DispatchSource.makeMemoryPressureSource(
            eventMask: [.normal, .warning, .critical],
            queue: .main
        )
        src.setEventHandler { [weak self] in
            guard let self else { return }
            let basic = self.hardwareSampler.sampleMemoryBasic()
            var updated = self.latestHardware
            updated.totalMemoryBytes = basic.totalMemoryBytes
            updated.usedMemoryBytes = basic.usedMemoryBytes
            updated.appMemoryBytes = basic.appMemoryBytes
            updated.wiredMemoryBytes = basic.wiredMemoryBytes
            updated.compressedMemoryBytes = basic.compressedMemoryBytes
            updated.swapUsedBytes = basic.swapUsedBytes
            updated.swapTotalBytes = basic.swapTotalBytes
            updated.memoryPressure = basic.memoryPressure
            updated.memoryFreePercent = basic.memoryFreePercent
            self.latestHardware = updated
            if self.isPopoverOpen && self.hardware != updated {
                self.hardware = updated
            }
            self.emitMenuBarIfChanged()
        }
        memoryPressureSource = src
        src.resume()
    }

    private func syncProcessWatchers(for instances: [ModelInstanceSnapshot]) {
        let desiredPids = Set(instances.compactMap { ($0.pid ?? 0) > 0 ? $0.pid : nil })
        for pid in Array(processWatchers.keys) where !desiredPids.contains(pid) {
            processWatchers.removeValue(forKey: pid)?.cancel()
        }
        for pid in desiredPids where processWatchers[pid] == nil {
            let src = DispatchSource.makeProcessSource(identifier: pid, eventMask: .exit, queue: .main)
            src.setEventHandler { [weak self] in
                guard let self else { return }
                self.processWatchers.removeValue(forKey: pid)?.cancel()
                Task { @MainActor [weak self] in
                    await self?.refreshNow(fullDiscovery: true)
                }
            }
            processWatchers[pid] = src
            src.resume()
        }
    }

    // MARK: - Event-Driven & Adaptive Scheduling Loop

    private func desiredLoopMode() -> LoopMode {
        if isPopoverOpen {
            return .openHUD
        }
        if latestInstances.contains(where: { $0.state.isLoadingLike }) {
            return .loading
        }
        if !latestInstances.contains(where: { $0.state.isReadyLike }) {
            return .stopped
        }
        if displayDensity == .detailed {
            if latestInstances.contains(where: { $0.state.isActiveInference }) {
                return .detailedActive
            }
            return .detailedIdle
        }
        return .compactHeartbeat
    }

    private func rescheduleLoopIfNeeded(forceRestart: Bool = false) {
        let target = desiredLoopMode()
        if !forceRestart && currentLoopMode == target && loopTask != nil {
            return
        }
        loopTask?.cancel()
        currentLoopMode = target
        openTickCount = 0

        loopTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                let mode = self.currentLoopMode ?? .compactHeartbeat
                let delayMs: UInt64
                switch mode {
                case .openHUD: delayMs = 1_000
                case .loading: delayMs = 500
                case .detailedActive: delayMs = 1_500
                case .detailedIdle: delayMs = 4_000
                case .compactHeartbeat: delayMs = 60_000
                case .stopped: delayMs = 10_000
                }
                try? await Task.sleep(nanoseconds: delayMs * 1_000_000)
                if Task.isCancelled { return }

                switch mode {
                case .openHUD:
                    self.openTickCount += 1
                    let runFull = (self.openTickCount % 5 == 0)
                    await self.refreshNow(fullDiscovery: runFull)
                case .loading:
                    await self.refreshNow(fullDiscovery: false)
                case .detailedActive, .detailedIdle:
                    await self.refreshDetailedGpuPctOnly()
                case .compactHeartbeat, .stopped:
                    await self.refreshNow(fullDiscovery: true)
                }
            }
        }
    }

    private func refreshDetailedGpuPctOnly() async {
        let gpuPct = await Task.detached(priority: .utility) { [hardwareSampler] in
            hardwareSampler.sampleGpuPctOnly()
        }.value
        latestHardware.gpuDevicePct = gpuPct
        emitMenuBarIfChanged()
    }

    // MARK: - Single-Flight Refresh Engine

    func refreshNow(fullDiscovery: Bool = false) async {
        if isRefreshing {
            pendingRefresh = true
            if fullDiscovery {
                pendingFullDiscovery = true
            }
            return
        }
        isRefreshing = true
        defer {
            isRefreshing = false
        }

        var nextFull = fullDiscovery
        repeat {
            pendingRefresh = false
            let runFull = nextFull || pendingFullDiscovery
            pendingFullDiscovery = false
            nextFull = false

            await performRefreshPass(fullDiscovery: runFull)
        } while pendingRefresh
    }

    private func performRefreshPass(fullDiscovery: Bool) async {
        let needFullHw = isPopoverOpen
        let needGpuPct = !needFullHw && (displayDensity == .detailed)
        let needBasicMem = !needFullHw && (latestHardware.totalMemoryBytes == 0 || fullDiscovery)

        let hwTask: Task<HardwareSnapshot, Never>?
        if needFullHw {
            hwTask = Task.detached(priority: .utility) { [hardwareSampler] in
                hardwareSampler.sampleFull()
            }
        } else if needGpuPct || needBasicMem {
            hwTask = Task.detached(priority: .utility) { [hardwareSampler, needGpuPct] in
                var s = hardwareSampler.sampleMemoryBasic()
                if needGpuPct {
                    s.gpuDevicePct = hardwareSampler.sampleGpuPctOnly()
                }
                return s
            }
        } else {
            hwTask = nil
        }

        // Process discovery: full proc_listallpids scan ONLY when requested; O(1) proc_pid_rusage otherwise.
        if fullDiscovery || knownProcessesByPort.isEmpty {
            let discovered = await Task.detached(priority: .utility) { [discovery] in
                discovery.discover()
            }.value
            var nextMap: [Int: DiscoveredProcess] = [:]
            for p in discovered {
                nextMap[p.port] = p
            }
            knownProcessesByPort = nextMap
        } else {
            let currentPids = Array(knownProcessesByPort.values)
            let updatedMap = await Task.detached(priority: .utility) { () -> [Int: DiscoveredProcess] in
                var next: [Int: DiscoveredProcess] = [:]
                for proc in currentPids where InstanceDiscovery.isProcessAlive(pid: proc.pid) {
                    next[proc.port] = DiscoveredProcess(
                        pid: proc.pid,
                        port: proc.port,
                        modelHint: proc.modelHint,
                        modeHint: proc.modeHint,
                        footprintBytes: InstanceDiscovery.readPhysicalFootprint(pid: proc.pid),
                        isListening: proc.isListening
                    )
                }
                return next
            }.value
            knownProcessesByPort = updatedMap
        }

        // Always keep primary port tracked so user can restart it if stopped
        var allPorts = Set(knownProcessesByPort.keys)
        allPorts.insert(Self.primaryPort)
        let sortedPorts = allPorts.sorted()

        for existingPort in Array(clients.keys) where !allPorts.contains(existingPort) {
            clients[existingPort]?.stop()
            clients.removeValue(forKey: existingPort)
            managedPorts.remove(existingPort)
        }

        for port in sortedPorts where clients[port] == nil {
            let client = ServerClient(port: port)
            client.onLiveMetricsTick = { [weak self] livePort in
                self?.handleFastLiveUpdate(port: livePort)
            }
            client.onStreamDisconnected = { [weak self] _ in
                Task { @MainActor [weak self] in
                    await self?.refreshNow(fullDiscovery: true)
                }
            }
            clients[port] = client
        }

        let prevByPort = Dictionary(uniqueKeysWithValues: latestInstances.map { ($0.port, $0) })
        let includeMetricsDefault = isPopoverOpen || fullDiscovery

        var polled: [ModelInstanceSnapshot] = []
        await withTaskGroup(of: ModelInstanceSnapshot?.self) { group in
            for port in sortedPorts {
                guard let client = clients[port] else { continue }
                let proc = knownProcessesByPort[port]
                let isPrimary = (port == Self.primaryPort)
                let managed = managedPorts.contains(port)
                let prev = prevByPort[port]
                let fetchMetrics = includeMetricsDefault || !(prev?.state.isReadyLike ?? false)
                group.addTask {
                    await client.poll(
                        discovered: proc,
                        isPrimary: isPrimary,
                        managedByApp: managed,
                        includeMetrics: fetchMetrics
                    )
                }
            }
            for await snap in group {
                if let snap { polled.append(snap) }
            }
        }
        polled.sort { $0.port < $1.port }

        if let hwTask {
            latestHardware = await hwTask.value
        }
        latestInstances = polled
        syncProcessWatchers(for: polled)

        if isPopoverOpen {
            let now = CFAbsoluteTimeGetCurrent()
            if Self.hasFans && (now - lastFanCheck) >= 2.0 {
                lastFanCheck = now
                let fan = await ServerClient.fetchRouterFanStatus()
                latestFanStatus = fan.status
                latestFanDetail = fan.detail
            }
            syncHudPropertiesFromLatest()
        }

        emitMenuBarIfChanged()
        rescheduleLoopIfNeeded()
    }

    // MARK: - Fast Zero-Syscall SSE Path

    private func handleFastLiveUpdate(port: Int) {
        guard let client = clients[port],
              let idx = latestInstances.firstIndex(where: { $0.port == port }) else {
            return
        }
        client.applyLiveState(to: &latestInstances[idx], recordHistory: true)
        if isPopoverOpen && instances != latestInstances {
            instances = latestInstances
        }
        emitMenuBarIfChanged()
        rescheduleLoopIfNeeded()
        scheduleSseDecayReset()
    }

    private func scheduleSseDecayReset() {
        sseDecayWorkItem?.cancel()
        let work = DispatchWorkItem { [weak self] in
            guard let self else { return }
            var changed = false
            for idx in self.latestInstances.indices {
                if let client = self.clients[self.latestInstances[idx].port],
                   self.latestInstances[idx].state.isReadyLike
                {
                    let before = self.latestInstances[idx]
                    client.applyLiveState(to: &self.latestInstances[idx], recordHistory: false)
                    if self.latestInstances[idx] != before {
                        changed = true
                    }
                }
            }
            if changed && self.isPopoverOpen && self.instances != self.latestInstances {
                self.instances = self.latestInstances
            }
            self.emitMenuBarIfChanged()
            Task { @MainActor [weak self] in
                await self?.refreshNow(fullDiscovery: false)
                self?.rescheduleLoopIfNeeded()
            }
        }
        sseDecayWorkItem = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.4, execute: work)
    }

    private func syncHudPropertiesFromLatest() {
        if hardware != latestHardware {
            hardware = latestHardware
        }
        if instances != latestInstances {
            instances = latestInstances
        }
        if fanStatus != latestFanStatus {
            fanStatus = latestFanStatus
        }
        if fanDetail != latestFanDetail {
            fanDetail = latestFanDetail
        }
    }

    private func emitMenuBarIfChanged() {
        let next = currentMenuBar
        if next != lastEmittedMenuBar {
            lastEmittedMenuBar = next
            onMenuBarChanged?(next)
        }
    }

    // MARK: - Quick Controls

    func restartPrimary() {
        showBanner("Restarting local.inkling-mlx (:18129)…")
        let uid = getuid()
        runDetachedProcess(
            executable: "/bin/launchctl",
            arguments: ["kickstart", "-k", "gui/\(uid)/\(Self.primaryLabel)"]
        )
        Task {
            try? await Task.sleep(nanoseconds: 350_000_000)
            await self.refreshNow(fullDiscovery: true)
        }
    }

    func startPrimary() {
        showBanner("Starting local.inkling-mlx (:18129)…")
        let uid = getuid()
        runDetachedProcess(
            executable: "/bin/launchctl",
            arguments: ["kickstart", "gui/\(uid)/\(Self.primaryLabel)"]
        )
        Task {
            try? await Task.sleep(nanoseconds: 500_000_000)
            await self.refreshNow(fullDiscovery: true)
        }
    }

    func unloadInstance(port: Int) {
        guard let client = clients[port] else { return }
        showBanner("Unloading model on :\(port)…")
        Task {
            let ok = await client.unloadModel()
            await self.refreshNow(fullDiscovery: false)
            self.showBanner(ok ? "Unloaded :\(port) (RAM freed)" : "Unload failed on :\(port)")
        }
    }

    /// Loads `modelRepo` (or, when nil, the model the instance reports / was launched with, else Ornith).
    func reloadInstance(port: Int, modelRepo: String? = nil, mode: String? = nil) {
        guard let client = clients[port] else { return }
        let fallback = DefaultModel.loadTarget(
            reported: latestInstances.first { $0.port == port }?.modelName,
            totalRamGB: Self.physicalMemoryGB
        )
        let modelRepo = modelRepo ?? fallback.repo
        let mode = mode ?? (modelRepo == fallback.repo ? fallback.mode : "dflash")
        let short = modelRepo.components(separatedBy: "/").last ?? modelRepo
        showBanner("Loading \(short) on :\(port)…")
        Task {
            // Trigger rapid /health polling while /admin/load runs in background so download progress bar animates
            let pollKick = Task {
                for _ in 0..<4 {
                    try? await Task.sleep(nanoseconds: 500_000_000)
                    await self.refreshNow(fullDiscovery: false)
                }
            }
            let res = await client.reloadModel(modelRepo, mode: mode)
            pollKick.cancel()
            await self.refreshNow(fullDiscovery: true)
            if res.ok {
                self.showBanner("Loaded \(short) on :\(port)")
            } else {
                self.showBanner("Load failed: \(res.error ?? "check server.log")")
            }
        }
    }

    func cancelLoad(port: Int) {
        guard let client = clients[port] else { return }
        showBanner("Cancelling load on :\(port)…")
        Task {
            let ok = await client.cancelModelLoad()
            await self.refreshNow(fullDiscovery: false)
            self.showBanner(ok ? "Load cancelled on :\(port)" : "Cancel request failed")
        }
    }

    func refreshModelCatalog(port: Int) {
        let memBytes = Self.physicalMemoryBytes > 0 ? Self.physicalMemoryBytes : latestHardware.totalMemoryBytes
        let totalGB = Double(memBytes) / 1_073_741_824.0
        let loadedName = latestInstances.first(where: { $0.port == port })?.modelName
        if modelCatalog.isEmpty {
            modelCatalog = ModelCatalogBuilder.build(from: nil, loadedModelName: loadedName, totalRamGB: totalGB)
        }
        guard let client = clients[port] else { return }
        isLoadingCatalog = true
        Task {
            let resp = await client.fetchModelCatalog()
            self.modelCatalog = ModelCatalogBuilder.build(
                from: resp,
                loadedModelName: loadedName,
                totalRamGB: totalGB
            )
            self.isLoadingCatalog = false
        }
    }

    func verifyInstance(port: Int) {
        guard verifyingPort == nil,
              let client = clients[port],
              let inst = latestInstances.first(where: { $0.port == port }) else { return }
        verifyingPort = port
        showBanner("Verifying \(inst.modelName) on :\(port)…")
        let turboLabel: String? = inst.turboPrecision.map { prec in
            inst.megaMoe ? "Turbo v3 \(prec)" : prec
        }
        Task {
            let res = await client.runLiveVerification(modelName: inst.modelName, turboLabel: turboLabel)
            self.verifyingPort = nil
            await self.refreshNow(fullDiscovery: false)
            if res.ok {
                self.verifiedPort = port
                self.showBanner(res.summary)
                Task {
                    try? await Task.sleep(nanoseconds: 2_500_000_000)
                    if self.verifiedPort == port {
                        self.verifiedPort = nil
                    }
                }
            } else {
                self.showBanner(res.summary)
            }
        }
    }

    func spawnParallelInstance() {
        guard FileManager.default.isExecutableFile(atPath: Self.mlxDsparkBinary) else {
            showBanner("mlx-dspark binary not found")
            return
        }
        let target = parallelTarget(latestInstances)
        guard canSafelySpawnParallelLive else {
            let need = ParallelCapacity.requiredLabel(slotBytes: parallelSlotBytes(latestInstances))
            showBanner("Low RAM headroom — need ≥\(need) free to spawn \(target.displayName)")
            return
        }

        let usedPorts = Set(latestInstances.map { $0.port })
        var nextPort = 18130
        while usedPorts.contains(nextPort) && nextPort < 18160 {
            nextPort += 1
        }

        let logPath = "\(Self.baseDataDir)/server-\(nextPort).log"
        FileManager.default.createFile(atPath: logPath, contents: nil)
        let logHandle = FileHandle(forWritingAtPath: logPath)
        logHandle?.seekToEndOfFile()

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: Self.mlxDsparkBinary)
        proc.arguments = [
            "serve",
            "--model", target.repo,
            "--mode", target.mode,
            "--host", "127.0.0.1",
            "--port", String(nextPort),
            "--context-window", "65536",
            "--prefix-cache-rungs", "2048",
            "--max-batch", "1",
            "--reasoning-effort", "high"
        ]
        var env = ProcessInfo.processInfo.environment
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        proc.environment = env
        proc.currentDirectoryURL = URL(fileURLWithPath: Self.baseDataDir)
        if let logHandle {
            proc.standardOutput = logHandle
            proc.standardError = logHandle
        }

        do {
            try proc.run()
            managedPorts.insert(nextPort)
            showBanner("Spawning parallel \(target.displayName) on :\(nextPort)…")
            Task {
                try? await Task.sleep(nanoseconds: 400_000_000)
                await self.refreshNow(fullDiscovery: true)
            }
        } catch {
            showBanner("Failed to spawn :\(nextPort): \(error.localizedDescription)")
        }
    }

    func stopParallelInstance(port: Int, pid: Int32?) {
        guard port != Self.primaryPort, let pid, pid > 0 else { return }
        kill(pid, SIGTERM)
        managedPorts.remove(port)
        showBanner("Stopping instance on :\(port) (PID \(pid))…")
        Task {
            try? await Task.sleep(nanoseconds: 600_000_000)
            await self.refreshNow(fullDiscovery: true)
        }
    }

    func openLog(path: String) {
        let url = URL(fileURLWithPath: path)
        if FileManager.default.fileExists(atPath: path) {
            if let consoleURL = NSWorkspace.shared.urlForApplication(withBundleIdentifier: "com.apple.Console") {
                NSWorkspace.shared.open([url], withApplicationAt: consoleURL, configuration: NSWorkspace.OpenConfiguration())
            } else {
                NSWorkspace.shared.open(url)
            }
        } else {
            showBanner("Log file not found yet")
        }
    }

    func copyQuerySnippet(port: Int, model: String, format: QuerySnippetFormat? = nil) {
        let fmt = format ?? snippetFormat
        if let format {
            snippetFormat = format
        }
        let text = fmt.snippet(port: port, model: model)
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        copiedPort = port
        Task {
            try? await Task.sleep(nanoseconds: 1_800_000_000)
            if self.copiedPort == port {
                self.copiedPort = nil
            }
        }
    }

    private func showBanner(_ message: String) {
        statusBanner = message
        Task {
            try? await Task.sleep(nanoseconds: 3_500_000_000)
            if self.statusBanner == message {
                self.statusBanner = nil
            }
        }
    }

    private func runDetachedProcess(executable: String, arguments: [String]) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: executable)
        p.arguments = arguments
        p.standardOutput = FileHandle.nullDevice
        p.standardError = FileHandle.nullDevice
        try? p.run()
    }
}
