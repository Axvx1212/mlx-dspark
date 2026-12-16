import Foundation

public enum MenuBarTone: String, Equatable, Hashable, Sendable {
    case neutral
    case muted
    case active
    case warning
    case critical
}

public struct MenuBarPresentation: Equatable, Sendable {
    public let text: String
    public let secondaryText: String?
    public let tone: MenuBarTone
    public let dotSize: Double
    public let outlinedDot: Bool

    public init(
        text: String,
        secondaryText: String? = nil,
        tone: MenuBarTone,
        dotSize: Double,
        outlinedDot: Bool = false
    ) {
        self.text = text
        self.secondaryText = secondaryText
        self.tone = tone
        self.dotSize = dotSize
        self.outlinedDot = outlinedDot
    }
}

public enum MenuBarPresenter {
    public static func derive(
        instances: [ModelInstanceSnapshot],
        hardware: HardwareSnapshot,
        displayDensity: DisplayDensity
    ) -> MenuBarPresentation {
        let loadingInstances = instances.filter { $0.state.isLoadingLike }
        let activeInstances = instances.filter { $0.state.isActiveInference }
        let readyInstances = instances.filter { $0.state.isReadyLike }

        // 1. Loading
        if let loader = loadingInstances.first {
            let pct = Int((loader.effectiveLoadPercent * 100).rounded())
            let readyCount = readyInstances.count
            let loadingCount = loadingInstances.count
            let liveTps = instances.reduce(0.0) { $0 + $1.liveTps }

            let text: String
            if readyCount > 0 && liveTps > 0.5 {
                text = "\(readyCount)× \(formatTps(liveTps))"
            } else if readyCount > 0 {
                text = "\(readyCount)+\(loadingCount) · \(pct)%"
            } else {
                text = "MLX \(pct)%"
            }
            return MenuBarPresentation(text: text, tone: .warning, dotSize: 5.5, outlinedDot: false)
        }

        // 2. Active inference (prefill or token decode)
        if !activeInstances.isEmpty {
            let readyCount = readyInstances.count
            let tps = instances.reduce(0.0) { $0 + $1.liveTps }
            let isPrefillingOnly = tps <= 0.5

            let text: String
            if isPrefillingOnly {
                if let pf = instances.compactMap({ $0.prefillProgress }).first {
                    text = "pf \(Int((pf.fraction * 100).rounded()))%"
                } else {
                    text = "prefill"
                }
            } else if readyCount > 1 {
                text = "\(readyCount)× \(formatTps(tps))"
            } else {
                text = formatTps(tps)
            }
            return MenuBarPresentation(text: text, tone: .active, dotSize: 5.5, outlinedDot: false)
        }

        // 3. Ready & Idle
        if !readyInstances.isEmpty {
            let readyCount = readyInstances.count
            let totalBytes = instances.reduce(UInt64(0)) { $0 + $1.effectiveMemoryBytes }
            let memStr = ByteFormatter.gbShort(totalBytes)
            let tone: MenuBarTone
            switch hardware.memoryPressure {
            case .critical:
                tone = .critical
            case .warn:
                tone = .warning
            case .normal, .unknown:
                tone = .neutral
            }

            let text = readyCount > 1 ? "\(readyCount)× \(memStr)" : "MLX \(memStr)"
            let secondary = (displayDensity == .detailed) ? "\(Int(hardware.gpuDevicePct.rounded()))%" : nil
            return MenuBarPresentation(
                text: text,
                secondaryText: secondary,
                tone: tone,
                dotSize: 5.0,
                outlinedDot: false
            )
        }

        // 4. Stopped or Error
        let hasErr = instances.contains {
            if case .error = $0.state { return true }
            return false
        }
        if hasErr {
            return MenuBarPresentation(text: "MLX ERR", tone: .critical, dotSize: 5.5, outlinedDot: false)
        }
        return MenuBarPresentation(text: "MLX", tone: .muted, dotSize: 5.0, outlinedDot: true)
    }

    public static func formatTps(_ tps: Double) -> String {
        guard tps.isFinite && tps > 0 else { return "0.0 t/s" }
        if tps >= 100 {
            let whole = Int64(tps.rounded())
            return "\(whole) t/s"
        }
        let tenths = Int64((tps * 10.0).rounded())
        if tenths >= 1000 {
            return "\(tenths / 10) t/s"
        }
        return "\(tenths / 10).\(tenths % 10) t/s"
    }
}
