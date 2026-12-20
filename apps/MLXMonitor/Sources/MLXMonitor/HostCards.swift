import AppKit
import MLXMonitorCore
import SwiftUI

// Host bar (host picker + usage button), the usage view, the sessions strip and the remote host (homeserver) cards.
// They reuse the HUD's tile surface, 13 pt semibold titles, uppercase grey mono labels and quiet bars.

private let tilePaddingH: CGFloat = 14
private let tilePaddingV: CGFloat = 12

private func severityTint(_ s: LimitSeverity, _ scheme: ColorScheme) -> Color? {
    switch s {
    case .normal: return nil
    case .low: return HudInk.warning(scheme)
    case .nearLimit: return HudInk.critical(scheme)
    }
}

private extension MonitorHost {
    var iconName: String {
        switch self {
        case .local: return "house"
        case .remote: return "smallcircle.filled.circle"
        }
    }
}

// MARK: - Host Bar + Inline Menu

struct HostBar: View {
    let hosts: HostDataModel
    @Binding var menuOpen: Bool
    let usageOpen: Bool
    let onToggleUsage: () -> Void
    /// Reports the usage button's horizontal centre in the HUD's content space (for the usage view's caret).
    var onUsageButtonMidX: ((CGFloat) -> Void)? = nil

    @State private var hovered = false
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        let host = hosts.selectedHost
        HStack(spacing: 8) {
            Button {
                if !menuOpen { hosts.checkReachabilityIfStale() }
                withAnimation(HudMotion.expand) { menuOpen.toggle() }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: host.iconName)
                        .font(.system(size: 10.5, weight: .semibold))
                    Text(host.displayName)
                        .font(.system(size: 12.5, weight: .semibold))
                        .lineLimit(1)
                    Image(systemName: menuOpen ? "chevron.up" : "chevron.down")
                        .font(.system(size: 8.5, weight: .bold))
                        .foregroundStyle(HudInk.muted(colorScheme))
                }
                .foregroundStyle(HudInk.primary(colorScheme))
                .padding(.horizontal, 11)
                .padding(.vertical, 4.5)
                .background(Color.primary.opacity(hovered ? 0.18 : 0.10), in: Capsule())
                .overlay(Capsule().strokeBorder(Color.primary.opacity(hovered ? 0.32 : 0.22), lineWidth: 0.85))
                .contentShape(Capsule())
            }
            .buttonStyle(QuietPressButtonStyle(pressedScale: 0.96))
            .onHover { isOver in
                withAnimation(HudMotion.hover) { hovered = isOver }
            }
            .help(pickerHelp)

            Spacer(minLength: 6)

            UsageButton(bars: hosts.usageBars, isOpen: usageOpen, action: onToggleUsage)
                .onGeometryChange(for: CGFloat.self) { proxy in
                    proxy.frame(in: .named(HudSpace.content)).midX
                } action: { onUsageButtonMidX?($0) }
        }
        .padding(.leading, 5)
        .padding(.trailing, 5)
        .padding(.vertical, 5)
        .hudTileSurface(in: Capsule())
    }

    /// The host's connection (e.g. "Tailscale · direct") moved here from the bar; its spec is in the menu rows.
    private var pickerHelp: String {
        if hosts.remoteHosts.isEmpty {
            return "No reachable hosts in ~/.ssh/config (configure with defaults key \(HostDataModel.remoteHostsDefaultsKey))"
        }
        guard case .remote(let alias) = hosts.selectedHost, let state = hosts.remoteState(alias) else {
            return "Switch host"
        }
        let via: String
        if state.reachable == false {
            via = "unreachable"
        } else if state.isTailscale {
            via = ["Tailscale", state.connection].compactMap { $0 }.joined(separator: " · ")
        } else {
            via = state.hostName
        }
        return "Switch host (\(alias): \(via))"
    }
}

/// Named coordinate space of the HUD's 376 pt content column.
enum HudSpace {
    static let content = "hudContent"
}

// MARK: - Usage Button (host bar) + Mini Bars

extension HostDataModel {
    /// One mini bar per provider for the selected host: This Mac = Claude, Antigravity; a remote host = its Claude.
    var usageBars: [UsageIndicatorBar] {
        func bar(_ provider: String, _ c: Cached<[UsageLimit]>, unreachable: Bool = false) -> UsageIndicatorBar {
            UsageIndicator.bar(provider: provider, limits: c.value, refreshFailed: c.lastError != nil, hostUnreachable: unreachable)
        }
        switch selectedHost {
        case .local:
            return [bar("Claude", localClaude), bar("Antigravity", localAgy)]
        case .remote(let alias):
            return [bar("Claude", remoteClaude[alias] ?? Cached(), unreachable: remoteState(alias)?.reachable == false)]
        }
    }
}

/// Stacked mini bars (each provider's lowest limit left) and a chevron. Toggles the usage view.
struct UsageButton: View {
    let bars: [UsageIndicatorBar]
    let isOpen: Bool
    let action: () -> Void

    @State private var hovered = false
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        Button(action: action) {
            HStack(spacing: 7) {
                VStack(spacing: 2.5) {
                    ForEach(Array(bars.enumerated()), id: \.offset) { _, bar in
                        UsageMiniBar(bar: bar, onAccent: isOpen)
                    }
                }
                Image(systemName: isOpen ? "chevron.up" : "chevron.down")
                    .font(.system(size: 8.5, weight: .bold))
                    .foregroundStyle(isOpen ? Color.white.opacity(0.92) : HudInk.muted(colorScheme))
            }
            .padding(.horizontal, 10)
            .frame(height: 24)
            .background(background, in: Capsule())
            .overlay(Capsule().strokeBorder(border, lineWidth: 0.85))
            .contentShape(Capsule())
        }
        .buttonStyle(QuietPressButtonStyle(pressedScale: 0.96))
        .onHover { isOver in
            withAnimation(HudMotion.hover) { hovered = isOver }
        }
        .help(UsageIndicator.tooltip(bars))
        .accessibilityLabel(UsageIndicator.accessibilityLabel(bars))
        .accessibilityHint(isOpen ? "Returns to the cards" : "Shows all usage limits")
        .accessibilityAddTraits(isOpen ? .isSelected : [])
    }

    /// Selected = the host menu's selected-row blue; otherwise the host picker's quiet capsule.
    private var background: Color {
        if isOpen { return HudInk.accent(colorScheme).opacity(colorScheme == .dark ? (hovered ? 0.70 : 0.62) : 0.85) }
        return Color.primary.opacity(hovered ? 0.18 : 0.10)
    }

    private var border: Color {
        if isOpen { return HudInk.accent(colorScheme).opacity(colorScheme == .dark ? 0.95 : 1.0) }
        return Color.primary.opacity(hovered ? 0.32 : 0.22)
    }
}

/// 30 × 4 pt bar. Length = share left (the value); colour repeats the severity. Empty grey when unavailable.
private struct UsageMiniBar: View {
    let bar: UsageIndicatorBar
    let onAccent: Bool

    @Environment(\.colorScheme) private var colorScheme

    private let width: CGFloat = 30
    private let height: CGFloat = 4

    var body: some View {
        // Any usable value keeps a 1.5 pt nub so 0–4 % left still shows its colour (and differs from "unavailable").
        let fillWidth = bar.isAvailable ? max(1.5, width * CGFloat(min(1, max(0, bar.fraction)))) : 0
        ZStack(alignment: .leading) {
            Capsule().fill(track)
            Rectangle()
                .fill(fill)
                .frame(width: fillWidth)
        }
        .frame(width: width, height: height)
        .clipShape(Capsule())
        .animation(HudMotion.bar, value: fillWidth)
        .accessibilityHidden(true)
    }

    private var track: Color {
        onAccent ? Color.white.opacity(0.28) : HudInk.barTrack(colorScheme)
    }

    private var fill: Color {
        switch bar.severity {
        case .low?: return HudInk.warning(colorScheme)
        case .nearLimit?: return HudInk.critical(colorScheme)
        default: return onAccent ? Color.white.opacity(0.95) : HudInk.primary(colorScheme).opacity(0.90)
        }
    }
}

// MARK: - Usage View Caret

/// Upward notch on the usage view, pointing at the usage button. Filled like a tile; only its slanted sides are stroked.
private struct UsageCaret: View {
    @Environment(\.colorScheme) private var colorScheme

    static let width: CGFloat = 16
    static let height: CGFloat = 8

    var body: some View {
        ZStack {
            CaretShape(closed: true).fill(.regularMaterial)
            CaretShape(closed: true).fill(Color(nsColor: .windowBackgroundColor).opacity(colorScheme == .dark ? 0.88 : 0.90))
            CaretShape(closed: false).stroke(
                Color.primary.opacity(colorScheme == .dark ? 0.22 : 0.16),
                style: StrokeStyle(lineWidth: 1, lineCap: .round, lineJoin: .round)
            )
        }
        // 1.5 pt below the apex height covers the tile's top border under the notch.
        .frame(width: Self.width, height: Self.height + 1.5)
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

private struct CaretShape: Shape {
    let closed: Bool

    func path(in rect: CGRect) -> Path {
        let tipH = rect.height - 1.5
        var p = Path()
        p.move(to: CGPoint(x: rect.minX, y: rect.minY + tipH + 0.5))
        p.addLine(to: CGPoint(x: rect.midX, y: rect.minY + 0.5))
        p.addLine(to: CGPoint(x: rect.maxX, y: rect.minY + tipH + 0.5))
        if closed {
            p.addLine(to: CGPoint(x: rect.maxX, y: rect.maxY))
            p.addLine(to: CGPoint(x: rect.minX, y: rect.maxY))
            p.closeSubpath()
        }
        return p
    }
}

struct HostMenu: View {
    let hosts: HostDataModel
    let localSpec: String
    let onSelect: (MonitorHost) -> Void

    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        VStack(spacing: 2) {
            ForEach(hosts.availableHosts) { host in
                HostMenuRow(
                    host: host,
                    isSelected: host == hosts.selectedHost,
                    spec: spec(for: host),
                    reachable: reachable(host),
                    onSelect: { onSelect(host) }
                )
            }
        }
        .padding(5)
        .hudTileSurface(in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    }

    private func reachable(_ host: MonitorHost) -> Bool? {
        switch host {
        case .local: return true
        case .remote(let alias): return hosts.remoteState(alias)?.reachable
        }
    }

    private func spec(for host: MonitorHost) -> String {
        switch host {
        case .local:
            return localSpec
        case .remote(let alias):
            let state = hosts.remoteState(alias)
            let spec = state?.spec ?? state?.hostName ?? ""
            switch state?.reachable {
            case false?: return spec.isEmpty ? "unreachable" : "\(spec) · unreachable"
            case nil: return spec.isEmpty ? "checking…" : spec
            default: return spec
            }
        }
    }
}

private struct HostMenuRow: View {
    let host: MonitorHost
    let isSelected: Bool
    let spec: String
    let reachable: Bool?
    let onSelect: () -> Void

    @State private var hovered = false
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        Button(action: onSelect) {
            HStack(spacing: 9) {
                QuietStatusDot(
                    color: isSelected ? .white : (reachable == true ? HudInk.ready(colorScheme) : HudInk.muted(colorScheme)),
                    size: 7,
                    outlined: reachable != true
                )
                Image(systemName: host.iconName)
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(isSelected ? Color.white.opacity(0.9) : HudInk.secondary(colorScheme))
                Text(host.displayName)
                    .font(.system(size: 12.5, weight: isSelected ? .semibold : .regular))
                    .foregroundStyle(isSelected ? Color.white : HudInk.primary(colorScheme))
                Spacer(minLength: 6)
                Text(spec)
                    .font(.system(size: 11, design: .monospaced).monospacedDigit())
                    .foregroundStyle(isSelected ? Color.white.opacity(0.85) : HudInk.muted(colorScheme))
                    .lineLimit(1)
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 6)
            .background(
                isSelected
                    ? HudInk.accent(colorScheme).opacity(colorScheme == .dark ? 0.62 : 0.85)
                    : (hovered ? Color.primary.opacity(0.10) : Color.clear),
                in: RoundedRectangle(cornerRadius: 8, style: .continuous)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(QuietPressButtonStyle(pressedScale: 0.985))
        .onHover { isOver in
            withAnimation(HudMotion.hover) { hovered = isOver }
        }
    }
}

// MARK: - Usage Limits Card

private struct ProviderBlock {
    let name: String
    let subtitle: String?
    let cached: Cached<[UsageLimit]>
    /// Host-level unreachability (remote only).
    let unreachableSince: Date??
}

struct UsageLimitsCard: View {
    let hosts: HostDataModel
    /// x of the usage button's centre in the card's coordinates; draws the caret pointing at it.
    var caretX: CGFloat? = nil

    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        TimelineView(.periodic(from: .now, by: 15)) { ctx in
            let now = ctx.date
            let blocks = providerBlocks
            VStack(alignment: .leading, spacing: 0) {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Text("Usage limits")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(HudInk.primary(colorScheme))
                    Spacer(minLength: 4)
                    Text(headerStatus(blocks, now: now))
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(HudInk.muted(colorScheme))
                        .lineLimit(1)
                }

                ForEach(Array(blocks.enumerated()), id: \.offset) { _, block in
                    providerSection(block, now: now)
                        .padding(.top, 8)
                }
            }
            .padding(.horizontal, tilePaddingH)
            .padding(.vertical, tilePaddingV)
        }
        .hudTileSurface(in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(alignment: .topLeading) {
            if let caretX {
                UsageCaret()
                    .offset(x: caretX - UsageCaret.width / 2, y: -UsageCaret.height)
            }
        }
    }

    /// One label column per card, sized to its longest label (11 pt SF Mono ≈ 6.65 pt per character).
    private var labelWidth: CGFloat {
        let longest = providerBlocks.flatMap { $0.cached.value ?? [] }.map(\.label.count).max() ?? 7
        return min(140, max(58, CGFloat(longest) * 6.65 + 4))
    }

    private var providerBlocks: [ProviderBlock] {
        switch hosts.selectedHost {
        case .local:
            return [
                ProviderBlock(name: "Claude", subtitle: "this Mac's account", cached: hosts.localClaude, unreachableSince: nil),
                ProviderBlock(name: "Antigravity", subtitle: nil, cached: hosts.localAgy, unreachableSince: nil),
            ]
        case .remote(let alias):
            let state = hosts.remoteState(alias)
            return [
                ProviderBlock(
                    name: "Claude",
                    subtitle: "\(alias)'s account",
                    cached: hosts.remoteClaude[alias] ?? Cached(),
                    unreachableSince: state?.reachable == false ? .some(state?.lastSeen) : nil
                ),
            ]
        }
    }

    private func headerStatus(_ blocks: [ProviderBlock], now: Date) -> String {
        let latest = blocks.compactMap { $0.cached.updatedAt }.max()
        if let latest { return UsageMath.ago(latest, now: now) }
        if blocks.contains(where: { $0.cached.inFlight || $0.cached.lastAttemptAt == nil }) { return "checking…" }
        return "unavailable"
    }

    @ViewBuilder
    private func providerSection(_ block: ProviderBlock, now: Date) -> some View {
        let status = providerStatus(block, now: now)
        VStack(alignment: .leading, spacing: 5) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(block.name)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(HudInk.primary(colorScheme))
                // The status wins the row's width when there is one; the account subtitle moves to the tooltip.
                if status == nil, let sub = block.subtitle {
                    Text(sub)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(HudInk.muted(colorScheme))
                        .lineLimit(1)
                }
                Spacer(minLength: 4)
                if let status {
                    Text(status)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(HudInk.muted(colorScheme))
                        .lineLimit(1)
                        .help(([block.subtitle] + [block.cached.lastError.map { "last attempt: \($0)" }])
                            .compactMap { $0 }.joined(separator: " · "))
                }
            }

            if let limits = block.cached.value {
                ForEach(limits) { limit in
                    LimitRow(limit: limit, now: now, labelWidth: labelWidth)
                }
            }
        }
    }

    /// Right-hand provider status: nil while healthy; "unavailable · last seen …" after a failed refresh.
    private func providerStatus(_ block: ProviderBlock, now: Date) -> String? {
        if let since = block.unreachableSince {
            return "unreachable · last seen " + (since.map { UsageMath.ago($0, now: now) } ?? "never")
        }
        let c = block.cached
        if c.value == nil {
            if c.lastError != nil { return "unavailable" }
            return "checking…"
        }
        if c.lastError != nil {
            return "unavailable · last seen " + (c.updatedAt.map { UsageMath.ago($0, now: now) } ?? "never")
        }
        return nil
    }
}

private struct LimitRow: View {
    let limit: UsageLimit
    let now: Date
    let labelWidth: CGFloat

    @Environment(\.colorScheme) private var colorScheme

    private let valueWidth: CGFloat = 64

    var body: some View {
        let sev = limit.severity
        let tint = severityTint(sev, colorScheme)
        VStack(alignment: .leading, spacing: 1) {
            HStack(spacing: 8) {
                Text(limit.label)
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundStyle(HudInk.muted(colorScheme))
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .frame(width: labelWidth, alignment: .leading)
                LimitBar(fraction: limit.leftFraction, pace: limit.paceFraction(now: now), tint: tint)
                Text("\(limit.leftPercent)% left")
                    .font(.system(size: 11, weight: .medium, design: .monospaced).monospacedDigit())
                    .foregroundStyle(HudInk.primary(colorScheme))
                    .lineLimit(1)
                    .frame(width: valueWidth, alignment: .trailing)
            }
            HStack(spacing: 0) {
                if let label = sev.label {
                    Text(label)
                        .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                        .foregroundStyle(tint ?? HudInk.secondary(colorScheme))
                    Text(" · ")
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(HudInk.muted(colorScheme))
                }
                resetLabel
                    .font(.system(size: 10.5, design: .monospaced).monospacedDigit())
                    .foregroundStyle(HudInk.muted(colorScheme))
                    .lineLimit(1)
            }
            .padding(.leading, labelWidth + 8)
        }
        .contentShape(Rectangle())
        .help(tooltip)
    }

    /// "↻ 3d 15h" countdown (absolute time in the tooltip), "not started", or the provider's note.
    private var resetLabel: Text {
        if limit.notStarted { return Text("not started") }
        if let cd = limit.countdown(now: now) {
            return Text("\(Image(systemName: "arrow.clockwise")) \(cd)")
        }
        if let r = limit.resetsAt, r <= now { return Text("resetting…") }
        if let note = limit.note { return Text(note) }
        return Text("reset time unknown")
    }

    private var tooltip: String {
        var parts = ["\(limit.title): \(limit.leftPercent)% left"]
        if let label = limit.severity.label { parts.append(label) }
        if let r = limit.resetsAt {
            parts.append("resets \(UsageMath.absoluteResetText(r, now: now))")
        } else if limit.notStarted {
            parts.append("window not started")
        }
        if let pace = limit.paceFraction(now: now) {
            let expected = Int((pace * 100).rounded())
            let verdict = limit.leftPercent < expected ? "using faster than pace" : "within pace"
            parts.append("pace mark: \(expected)% left expected now (\(verdict))")
        }
        if let note = limit.note, !note.isEmpty, !limit.label.contains("·") || note != limit.title {
            parts.append(note)
        }
        return parts.joined(separator: " · ")
    }
}

// MARK: - Sessions Strip (one line; expands in place to the session rows)

struct SessionsStrip: View {
    let hosts: HostDataModel
    @Binding var isExpanded: Bool

    @State private var hovered = false
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    static let maxRows = 3

    var body: some View {
        TimelineView(.periodic(from: .now, by: 15)) { ctx in
            let now = ctx.date
            let model = SessionsViewModel(hosts: hosts)
            let canExpand = model.hasExpandableContent
            let open = isExpanded && canExpand
            VStack(alignment: .leading, spacing: 0) {
                Button {
                    guard canExpand else { return }
                    withAnimation(reduceMotion ? nil : HudMotion.expand) { isExpanded.toggle() }
                } label: {
                    summaryRow(model, now: now, open: open, canExpand: canExpand)
                }
                .buttonStyle(QuietPressButtonStyle(pressedScale: canExpand ? 0.985 : 1.0))
                .onHover { isOver in
                    withAnimation(HudMotion.hover) { hovered = isOver && canExpand }
                }
                .help(model.helpText(now: now))
                .accessibilityElement(children: .ignore)
                .accessibilityLabel(model.accessibilityLabel(now: now))
                .accessibilityValue(canExpand ? (open ? "expanded" : "collapsed") : "")
                .accessibilityHint(canExpand ? (open ? "Hides the sessions" : "Shows the sessions") : "")
                .accessibilityAddTraits(.isButton)

                AccordionReveal(isExpanded: open) {
                    expandedRows(model, now: now)
                }
            }
            .padding(.horizontal, tilePaddingH)
            .padding(.vertical, tilePaddingV)
        }
        .hudTileSurface(in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    private func summaryRow(_ model: SessionsViewModel, now: Date, open: Bool, canExpand: Bool) -> some View {
        let summary = model.stripSummary
        let hasSessions = summary?.hasSessions == true
        return HStack(alignment: .center, spacing: 8) {
            QuietStatusDot(
                color: hasSessions ? HudInk.ready(colorScheme) : HudInk.muted(colorScheme),
                size: 7,
                outlined: !hasSessions
            )
            Text(summary?.title ?? "Sessions")
                .font(.system(size: 12.5, weight: .semibold))
                .foregroundStyle(HudInk.primary(colorScheme))
                .lineLimit(1)
                .fixedSize()
            Text(model.stripDetail(now: now, expanded: open))
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(HudInk.muted(colorScheme))
                .lineLimit(1)
                .truncationMode(.tail)
            Spacer(minLength: 4)
            if canExpand {
                Image(systemName: open ? "chevron.down" : "chevron.right")
                    .font(.system(size: 9, weight: .bold))
                    .foregroundStyle(hovered ? HudInk.primary(colorScheme) : HudInk.muted(colorScheme))
                    .frame(width: 12)
            }
        }
        .contentShape(Rectangle())
    }

    @ViewBuilder
    private func expandedRows(_ model: SessionsViewModel, now: Date) -> some View {
        let sessions = model.sessions ?? []
        VStack(alignment: .leading, spacing: 0) {
            ForEach(sessions.prefix(Self.maxRows)) { s in
                HairlineDivider().padding(.vertical, 8)
                SessionRow(session: s, now: now)
            }
            if sessions.count > Self.maxRows {
                Text("+\(sessions.count - Self.maxRows) more running")
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(HudInk.muted(colorScheme))
                    .padding(.top, 7)
                    .padding(.leading, 15)
            }
            if !model.services.isEmpty {
                if sessions.isEmpty {
                    HairlineDivider().padding(.vertical, 8)
                }
                Text("also up: " + model.services.joined(separator: " · "))
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(HudInk.muted(colorScheme))
                    .lineLimit(1)
                    .padding(.top, sessions.isEmpty ? 0 : 7)
                    .padding(.leading, 15)
            }
        }
    }
}

/// Sessions for the selected host plus the strip's texts.
@MainActor
struct SessionsViewModel {
    let sessions: [T3Session]?
    let services: [String]
    private let isRemote: Bool
    private let t3Port: Int?
    private let updatedAt: Date?
    private let failed: Bool
    private let unreachableSince: Date??

    init(hosts: HostDataModel) {
        switch hosts.selectedHost {
        case .local:
            let c = hosts.localSessions
            sessions = c.value
            services = []
            isRemote = false
            t3Port = nil
            updatedAt = c.updatedAt
            failed = c.lastError != nil
            unreachableSince = nil
        case .remote(let alias):
            let c = hosts.remoteStats[alias] ?? Cached()
            let state = hosts.remoteState(alias)
            sessions = c.value?.sessionRows.map(T3SessionMapper.map)
            services = c.value?.services ?? []
            isRemote = true
            t3Port = c.value?.t3Port
            updatedAt = c.updatedAt
            failed = c.lastError != nil || (c.value != nil && c.value?.sessionRows == nil)
            unreachableSince = state?.reachable == false ? .some(state?.lastSeen) : nil
        }
    }

    /// Strip title/detail once sessions are known; nil while checking, unavailable or unreachable.
    var stripSummary: SessionStripSummary? {
        sessions.map(T3SessionMapper.stripSummary)
    }

    /// Rows or an "also up" line to unfold.
    var hasExpandableContent: Bool {
        guard let sessions else { return false }
        return !sessions.isEmpty || !services.isEmpty
    }

    /// Collapsed: models/efforts in use. Expanded: where the rows come from ("T3", "T3 :3783").
    /// Without sessions data: "checking…", "unavailable", "unreachable · last seen …".
    func stripDetail(now: Date, expanded: Bool) -> String {
        guard let summary = stripSummary, unreachableSince == nil else { return headerText(now: now) }
        var parts: [String] = []
        if expanded {
            parts.append(sourceText)
        } else if !summary.detail.isEmpty {
            parts.append(summary.detail)
        }
        if failed {
            parts.append("last seen " + (updatedAt.map { UsageMath.ago($0, now: now) } ?? "never"))
        }
        return parts.joined(separator: " · ")
    }

    func accessibilityLabel(now: Date) -> String {
        guard let summary = stripSummary, unreachableSince == nil else { return "Sessions, " + headerText(now: now) }
        return [summary.title, summary.detail].filter { !$0.isEmpty }.joined(separator: ", ")
    }

    func helpText(now: Date) -> String {
        guard let summary = stripSummary, unreachableSince == nil else { return "Sessions: " + headerText(now: now) }
        var first = [summary.title, sourceText]
        if failed {
            first.append("last seen " + (updatedAt.map { UsageMath.ago($0, now: now) } ?? "never"))
        }
        var lines = [first.joined(separator: " · ")]
        if !summary.detail.isEmpty { lines.append(summary.detail) }
        return lines.joined(separator: "\n")
    }

    /// "T3" on this Mac; "T3 :3783" or "T3 not running" on a remote host.
    private var sourceText: String {
        isRemote ? (t3Port.map { "T3 :\($0)" } ?? "T3 not running") : "T3"
    }

    func headerText(now: Date) -> String {
        if let since = unreachableSince {
            return "unreachable · last seen " + (since.map { UsageMath.ago($0, now: now) } ?? "never")
        }
        guard let sessions else {
            if failed { return "unavailable" }
            return "checking…"
        }
        var text = "\(sessions.count) running"
        if isRemote {
            text = (t3Port.map { "T3 :\($0)" } ?? "T3 not running") + " · " + text
        }
        if failed, let updatedAt {
            text += " · last seen \(UsageMath.ago(updatedAt, now: now))"
        }
        return text
    }
}

private struct SessionRow: View {
    let session: T3Session
    let now: Date

    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            QuietStatusDot(
                color: session.isRunning ? HudInk.ready(colorScheme) : HudInk.warning(colorScheme),
                size: 7,
                outlined: !session.isRunning
            )
            .padding(.top, 4)
            VStack(alignment: .leading, spacing: 2) {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Text(session.title)
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(HudInk.primary(colorScheme))
                        .lineLimit(1)
                        .truncationMode(.tail)
                    Spacer(minLength: 4)
                    Text(elapsedText)
                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                        .foregroundStyle(HudInk.muted(colorScheme))
                        .lineLimit(1)
                        .fixedSize()
                }
                Text(specText)
                    .font(.system(size: 11, design: .monospaced))
                    .lineLimit(1)
                    .truncationMode(.tail)
            }
        }
        .contentShape(Rectangle())
        .help(helpText)
    }

    private var elapsedText: String {
        let el = session.elapsed(now: now) ?? ""
        if session.isRunning { return el }
        return el.isEmpty ? session.status : "\(session.status) · \(el)"
    }

    private var specText: AttributedString {
        var out = AttributedString()
        if let model = session.model {
            var m = AttributedString(model)
            m.foregroundColor = HudInk.primary(colorScheme)
            m.font = .system(size: 11, weight: .semibold, design: .monospaced)
            out += m
        }
        let tail = session.specTail
        if !tail.isEmpty {
            var rest = AttributedString((session.model == nil ? "" : " · ") + tail.joined(separator: " · "))
            rest.foregroundColor = HudInk.muted(colorScheme)
            out += rest
        }
        return out
    }

    private var helpText: String {
        var parts = [session.title]
        let spec = ([session.model].compactMap { $0 } + session.specTail).joined(separator: " · ")
        if !spec.isEmpty { parts.append(spec) }
        if let p = session.provider { parts.append(p) }
        parts.append(session.status)
        return parts.joined(separator: "\n")
    }
}

// MARK: - Remote Host System Card (CPU / Memory / Disk)

struct RemoteSystemCard: View {
    let hosts: HostDataModel
    let alias: String
    let isDetailed: Bool

    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        let cached = hosts.remoteStats[alias] ?? Cached()
        let stats = cached.value
        let state = hosts.remoteState(alias)
        TimelineView(.periodic(from: .now, by: 15)) { ctx in
            VStack(alignment: .leading, spacing: 11) {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Text(stats?.cpuShortName ?? alias)
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(HudInk.primary(colorScheme))
                        .lineLimit(1)
                    Spacer(minLength: 4)
                    Text(headline(stats, cached: cached, state: state, now: ctx.date))
                        .font(.system(size: 12, weight: .medium, design: .monospaced).monospacedDigit())
                        .foregroundStyle(HudInk.secondary(colorScheme))
                        .lineLimit(1)
                }

                if let stats {
                    memorySection(stats)
                    diskSection(stats)
                    if isDetailed, let up = stats.uptime {
                        Text(up)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(HudInk.muted(colorScheme))
                            .padding(.top, -3)
                    }
                }
            }
            .padding(.horizontal, tilePaddingH)
            .padding(.vertical, tilePaddingV)
        }
        .hudTileSurface(in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    private func headline(_ stats: RemoteHostStats?, cached: Cached<RemoteHostStats>, state: RemoteHostState?, now: Date) -> String {
        if state?.reachable == false {
            return "unreachable · last seen " + (state?.lastSeen.map { UsageMath.ago($0, now: now) } ?? "never")
        }
        guard let stats else { return cached.lastError == nil ? "checking…" : "unavailable" }
        if cached.lastError != nil, let at = cached.updatedAt {
            return "unavailable · last seen \(UsageMath.ago(at, now: now))"
        }
        var parts: [String] = []
        if let c = stats.cores { parts.append("\(c) cores") }
        if let l = stats.load1 { parts.append(String(format: "load %.2f", l)) }
        return parts.joined(separator: " · ")
    }

    private func memorySection(_ stats: RemoteHostStats) -> some View {
        let total = stats.memTotalMB ?? 0
        let used = stats.memUsedMB ?? 0
        let availFrac = total > 0 ? Double(total - used) / Double(total) : 1
        let pressure: (String, Color) = {
            if availFrac < 0.10 { return ("Critical", HudInk.critical(colorScheme)) }
            if availFrac < 0.20 { return ("High", HudInk.warning(colorScheme)) }
            return ("Normal", HudInk.secondary(colorScheme))
        }()
        return VStack(alignment: .leading, spacing: 5.5) {
            HStack(alignment: .firstTextBaseline, spacing: 4) {
                Text("Memory")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(HudInk.primary(colorScheme))
                Spacer(minLength: 4)
                Text("\(HostSpec.gbLabel(Double(used) / 1024)) / \(HostSpec.gbLabel(Double(total) / 1024))")
                    .font(.system(size: 12, weight: .medium, design: .monospaced).monospacedDigit())
                    .foregroundStyle(HudInk.primary(colorScheme))
                Text("· \(pressure.0)")
                    .font(.system(size: 11, weight: pressure.0 == "Normal" ? .regular : .semibold, design: .monospaced))
                    .foregroundStyle(pressure.1)
            }
            QuietProgressBar(fraction: stats.memUsedFraction ?? 0, height: 5.5)
        }
        .help("Used = total − available (free -m)")
    }

    private func diskSection(_ stats: RemoteHostStats) -> some View {
        VStack(alignment: .leading, spacing: 5.5) {
            HStack(alignment: .firstTextBaseline, spacing: 4) {
                Text("Disk")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(HudInk.primary(colorScheme))
                Spacer(minLength: 4)
                Text("\(stats.diskUsedGB.map { "\($0) GB" } ?? "—") / \(stats.diskTotalGB.map { "\($0) GB" } ?? "—")")
                    .font(.system(size: 12, weight: .medium, design: .monospaced).monospacedDigit())
                    .foregroundStyle(HudInk.primary(colorScheme))
            }
            QuietProgressBar(fraction: stats.diskUsedFraction ?? 0, height: 5.5)
        }
        .help("Root filesystem (df /)")
    }
}

// MARK: - Jellyfin Card

struct JellyfinCard: View {
    let hosts: HostDataModel
    let alias: String
    let isDetailed: Bool

    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        let stats = (hosts.remoteStats[alias] ?? Cached()).value
        let jf = stats?.jellyfin
        VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                QuietStatusDot(
                    color: jf != nil ? HudInk.ready(colorScheme) : HudInk.muted(colorScheme),
                    size: 7,
                    outlined: jf == nil
                )
                .alignmentGuide(.firstTextBaseline) { d in d[.bottom] - 1 }
                Text("Jellyfin")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(HudInk.primary(colorScheme))
                Spacer(minLength: 4)
                Text(rightText(stats))
                    .font(.system(size: 11, design: .monospaced).monospacedDigit())
                    .foregroundStyle(HudInk.secondary(colorScheme))
                    .lineLimit(1)
            }

            if isDetailed, let stats, let jf {
                LazyVGrid(
                    columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)],
                    alignment: .leading,
                    spacing: 8
                ) {
                    KeyValueCell(key: "MEMORY", value: "\(HostSpec.bytesLabel(jf.memBytes)) · \(String(format: "%.1f", jf.memPercent))%")
                    KeyValueCell(key: "CPU", value: String(format: "%.1f%%", jf.cpuPercent))
                    KeyValueCell(key: "SHARED iGPU", value: stats.gpu?.busyPercent.map { "\($0)% busy" } ?? "—")
                    KeyValueCell(key: "VRAM", value: vramText(stats.gpu))
                }
                .padding(.top, 11)

                QuietProgressBar(fraction: jf.memPercent / 100, height: 5.5)
                    .padding(.top, 11)

                Text(footnote(stats))
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(HudInk.muted(colorScheme))
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .padding(.top, 6)
            }
        }
        .padding(.horizontal, tilePaddingH)
        .padding(.vertical, tilePaddingV)
        .hudTileSurface(in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .help(stats?.igpuName.map { "GPU: integrated Radeon \($0.capitalized), shared with the host" } ?? "")
    }

    private func rightText(_ stats: RemoteHostStats?) -> String {
        guard let stats else { return "—" }
        guard let jf = stats.jellyfin else { return "not running" }
        var parts: [String] = []
        if let p = stats.jellyfinPort { parts.append(":\(p)") }
        if let act = stats.jellyfinActivity { parts.append(act) }
        if !isDetailed {
            parts.append(HostSpec.bytesLabel(jf.memBytes))
            if let busy = stats.gpu?.busyPercent { parts.append("iGPU \(busy)%") }
        }
        return parts.joined(separator: " · ")
    }

    private func vramText(_ gpu: IGPUStats?) -> String {
        guard let used = gpu?.vramUsedBytes, let total = gpu?.vramTotalBytes else { return "—" }
        return "\(HostSpec.bytesLabel(used)) / \(HostSpec.bytesLabel(total))"
    }

    private func footnote(_ stats: RemoteHostStats) -> String {
        let mem = stats.memTotalMB.map { "memory of \(HostSpec.gbLabel(Double($0) / 1024))" }
        return [mem, "only Jellyfin uses the iGPU"].compactMap { $0 }.joined(separator: " · ")
    }
}
