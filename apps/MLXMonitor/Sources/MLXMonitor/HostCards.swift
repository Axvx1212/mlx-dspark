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
        func source(_ c: Cached<[UsageLimit]>) -> UsageSource {
            UsageSource(limits: c.value, refreshFailed: c.lastError != nil)
        }
        switch selectedHost {
        case .local:
            return UsageIndicator.bars(
                for: .local, claude: source(localClaude), antigravity: source(localAgy), hostUnreachable: false
            )
        case .remote(let alias):
            return UsageIndicator.bars(
                for: selectedHost,
                claude: source(remoteClaude[alias] ?? Cached()),
                antigravity: UsageSource(limits: nil, refreshFailed: false),
                hostUnreachable: remoteState(alias)?.reachable == false
            )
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
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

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
        .animation(reduceMotion ? nil : HudMotion.bar, value: fillWidth)
        .accessibilityHidden(true)
    }

    private var track: Color {
        // On the selected (accent) capsule a lighter track keeps amber/red fills legible.
        onAccent ? Color.white.opacity(0.42) : HudInk.barTrack(colorScheme)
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
                    Text("·")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(HudInk.muted(colorScheme))
                    RefreshLimitsButton(isRefreshing: hosts.isRefreshingSelectedLimits) {
                        hosts.refreshSelectedNow()
                    }
                    .alignmentGuide(.firstTextBaseline) { d in d[VerticalAlignment.center] + 4 }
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
        if hosts.isRefreshingSelectedLimits, blocks.contains(where: { $0.cached.value != nil }) { return "refreshing…" }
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

/// "↻" beside the card's "just now": fetch the limits now. Dimmed and inert while a fetch is running.
private struct RefreshLimitsButton: View {
    let isRefreshing: Bool
    let action: () -> Void

    @State private var hovered = false
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        Button(action: action) {
            Image(systemName: "arrow.clockwise")
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(
                    isRefreshing
                        ? HudInk.muted(colorScheme).opacity(0.5)
                        : (hovered ? HudInk.primary(colorScheme) : HudInk.muted(colorScheme))
                )
                .frame(width: 18, height: 18)
                .background(
                    hovered && !isRefreshing ? Color.primary.opacity(0.12) : Color.clear,
                    in: RoundedRectangle(cornerRadius: 5, style: .continuous)
                )
                .contentShape(Rectangle())
        }
        .buttonStyle(QuietPressButtonStyle(pressedScale: 0.9))
        .disabled(isRefreshing)
        .onHover { isOver in
            withAnimation(HudMotion.hover) { hovered = isOver }
        }
        .help(isRefreshing ? "Refreshing…" : "Refresh now (otherwise every 5 min while the HUD is open)")
        .accessibilityLabel(isRefreshing ? "Refreshing usage limits" : "Refresh usage limits")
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

extension HostDataModel {
    /// The selected host's sessions, with what the strip needs to describe stale or missing data.
    var sessionsStrip: SessionsStripState {
        switch selectedHost {
        case .local:
            let c = localSessions
            return SessionsStripState(
                sessions: c.value,
                isRemote: false,
                updatedAt: c.updatedAt,
                failed: c.lastError != nil
            )
        case .remote(let alias):
            let c = remoteStats[alias] ?? Cached()
            let state = remoteState(alias)
            return SessionsStripState(
                sessions: c.value?.sessionRows.map(T3SessionMapper.map),
                services: c.value?.services ?? [],
                isRemote: true,
                t3Port: c.value?.t3Port,
                updatedAt: c.updatedAt,
                failed: c.lastError != nil || (c.value != nil && c.value?.sessionRows == nil),
                unreachableSince: state?.reachable == false ? .some(state?.lastSeen) : nil
            )
        }
    }
}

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
            let state = hosts.sessionsStrip
            let open = isExpanded && state.canExpand
            VStack(alignment: .leading, spacing: 0) {
                if state.canExpand {
                    Button {
                        withAnimation(reduceMotion ? nil : HudMotion.expand) { isExpanded.toggle() }
                    } label: {
                        summaryRow(state, now: now, open: open)
                    }
                    .buttonStyle(QuietPressButtonStyle(pressedScale: 0.985))
                    .onHover { isOver in
                        withAnimation(HudMotion.hover) { hovered = isOver }
                    }
                    .help(state.helpText(now: now))
                    .accessibilityElement(children: .ignore)
                    .accessibilityLabel(state.accessibilityLabel(now: now, expanded: open))
                    .accessibilityValue(open ? "expanded" : "collapsed")
                    .accessibilityHint(open ? "Hides the sessions" : "Shows the sessions")
                    .accessibilityAddTraits(.isButton)
                } else {
                    // Nothing to unfold: plain text, not a button.
                    summaryRow(state, now: now, open: false)
                        .help(state.helpText(now: now))
                        .accessibilityElement(children: .ignore)
                        .accessibilityLabel(state.accessibilityLabel(now: now, expanded: false))
                }

                AccordionReveal(isExpanded: open) {
                    expandedRows(state, now: now)
                }
            }
            .padding(.horizontal, tilePaddingH)
            .padding(.vertical, tilePaddingV)
        }
        .hudTileSurface(in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    private func summaryRow(_ state: SessionsStripState, now: Date, open: Bool) -> some View {
        HStack(alignment: .center, spacing: 8) {
            QuietStatusDot(
                color: state.showsWorkingDot ? HudInk.ready(colorScheme) : HudInk.muted(colorScheme),
                size: 7,
                outlined: !state.showsWorkingDot
            )
            Text(state.title)
                .font(.system(size: 12.5, weight: .semibold))
                .foregroundStyle(HudInk.primary(colorScheme))
                .lineLimit(1)
                .fixedSize()
            Text(state.detail(now: now, expanded: open))
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(HudInk.muted(colorScheme))
                .lineLimit(1)
                .truncationMode(.tail)
            Spacer(minLength: 4)
            if state.canExpand {
                Image(systemName: open ? "chevron.down" : "chevron.right")
                    .font(.system(size: 9, weight: .bold))
                    .foregroundStyle(hovered ? HudInk.primary(colorScheme) : HudInk.muted(colorScheme))
                    .frame(width: 12)
            }
        }
        .contentShape(Rectangle())
    }

    @ViewBuilder
    private func expandedRows(_ state: SessionsStripState, now: Date) -> some View {
        let sessions = state.sessions ?? []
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
            if !state.services.isEmpty {
                if sessions.isEmpty {
                    HairlineDivider().padding(.vertical, 8)
                }
                Text("also up: " + state.services.joined(separator: " · "))
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(HudInk.muted(colorScheme))
                    .lineLimit(1)
                    .padding(.top, sessions.isEmpty ? 0 : 7)
                    .padding(.leading, 15)
            }
        }
    }
}

private struct SessionRow: View {
    let session: T3Session
    let now: Date

    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            QuietStatusDot(
                color: session.isWorking ? HudInk.ready(colorScheme) : HudInk.warning(colorScheme),
                size: 7,
                outlined: !session.isWorking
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
        session.elapsedLabel(now: now)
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
        parts.append(session.isWaitingOnSubagents
            ? "run finished; \(session.elapsedLabel(now: now).components(separatedBy: " · ").first ?? "agents") still working"
            : session.status)
        return parts.joined(separator: "\n")
    }
}

// MARK: - Remote Host System Card (CPU / Disk)

struct RemoteSystemCard: View {
    let hosts: HostDataModel
    let alias: String
    let isDetailed: Bool

    @State private var pollPickerOpen = false
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        let cached = hosts.remoteStats[alias] ?? Cached()
        let stats = cached.value
        let state = hosts.remoteState(alias)
        let usage = hosts.remoteHistory[alias]?.latestCPU
        TimelineView(.periodic(from: .now, by: 15)) { ctx in
            VStack(alignment: .leading, spacing: 11) {
                VStack(alignment: .leading, spacing: 5.5) {
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text(stats?.cpuShortName ?? alias)
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(HudInk.primary(colorScheme))
                            .lineLimit(1)
                        Spacer(minLength: 4)
                        Text(headline(stats, busy: usage?.busy, cached: cached, state: state, now: ctx.date))
                            .font(.system(size: 12, weight: (usage?.busy ?? 0) >= 80 ? .semibold : .medium, design: .monospaced).monospacedDigit())
                            .foregroundStyle(busyTint(usage?.busy, colorScheme))
                            .lineLimit(1)
                    }
                    if let stats {
                        if isDetailed {
                            HStack(spacing: 6) {
                                Text(subline(stats, usage: usage))
                                    .font(.system(size: 11, design: .monospaced).monospacedDigit())
                                    .foregroundStyle(HudInk.muted(colorScheme))
                                    .lineLimit(1)
                                Spacer(minLength: 4)
                                pollButton
                            }
                            AccordionReveal(isExpanded: pollPickerOpen) {
                                PollIntervalPicker(selection: hosts.remotePollInterval) { value in
                                    hosts.remotePollInterval = value
                                    withAnimation(HudMotion.expand) { pollPickerOpen = false }
                                }
                                .padding(.vertical, 2)
                            }
                        }
                        QuietProgressBar(
                            fraction: (usage?.busy ?? 0) / 100,
                            tint: (usage?.busy ?? 0) >= 92 ? HudInk.warning(colorScheme) : nil,
                            height: 5.5
                        )
                        .help("CPU use of all cores between the last two polls (every \(PollIntervalPicker.label(hosts.remotePollInterval)))")
                    }
                }

                if let stats {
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

    /// "every 5s ⌄": opens the interval chips. Detailed only (the choice is saved and applies in Compact too).
    private var pollButton: some View {
        Button {
            withAnimation(HudMotion.expand) { pollPickerOpen.toggle() }
        } label: {
            HStack(spacing: 3) {
                Text("every \(PollIntervalPicker.label(hosts.remotePollInterval))")
                Image(systemName: pollPickerOpen ? "chevron.up" : "chevron.down")
                    .font(.system(size: 7.5, weight: .bold))
            }
            .font(.system(size: 11, weight: .medium, design: .monospaced))
            .foregroundStyle(pollPickerOpen ? HudInk.primary(colorScheme) : HudInk.secondary(colorScheme))
            .contentShape(Rectangle())
        }
        .buttonStyle(QuietPressButtonStyle(pressedScale: 0.94))
        .help("How often \(alias) is polled (CPU, memory, disk, Jellyfin, sessions)")
        .accessibilityLabel("Poll \(alias) every \(PollIntervalPicker.spoken(hosts.remotePollInterval))")
        .accessibilityHint("Shows the interval choices")
    }

    /// "12% · load 0.34" (CPU % from the second poll on). Unreachable / failed states as text.
    private func headline(
        _ stats: RemoteHostStats?,
        busy: Double?,
        cached: Cached<RemoteHostStats>,
        state: RemoteHostState?,
        now: Date
    ) -> String {
        if state?.reachable == false {
            return "unreachable · last seen " + (state?.lastSeen.map { UsageMath.ago($0, now: now) } ?? "never")
        }
        guard let stats else { return cached.lastError == nil ? "checking…" : "unavailable" }
        if cached.lastError != nil, let at = cached.updatedAt {
            return "unavailable · last seen \(UsageMath.ago(at, now: now))"
        }
        var parts: [String] = []
        if let busy { parts.append("\(Int(busy.rounded()))%") }
        if let l = stats.load1 { parts.append(String(format: "load %.2f", l)) }
        if parts.isEmpty, let c = stats.cores { parts.append("\(c) cores") }
        return parts.joined(separator: " · ")
    }

    /// "Usr 8% · Sys 3% · IO 1% · 4 cores" ("4 cores · measuring…" until two polls are in).
    private func subline(_ stats: RemoteHostStats, usage: CPUUsage?) -> String {
        let cores = stats.cores.map { "\($0) cores" }
        guard let u = usage else {
            return ([cores, "CPU % after the next poll"].compactMap { $0 }).joined(separator: " · ")
        }
        func p(_ v: Double) -> String { "\(Int(v.rounded()))%" }
        return (["Usr \(p(u.user))", "Sys \(p(u.system))", "IO \(p(u.iowait))", cores].compactMap { $0 })
            .joined(separator: " · ")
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

/// Inline chips for the remote poll interval (2 s … 120 s), styled like the density switch.
private struct PollIntervalPicker: View {
    let selection: TimeInterval
    let onSelect: (TimeInterval) -> Void

    @Environment(\.colorScheme) private var colorScheme

    static func label(_ s: TimeInterval) -> String { "\(Int(s))s" }
    static func spoken(_ s: TimeInterval) -> String { Int(s) == 1 ? "1 second" : "\(Int(s)) seconds" }

    var body: some View {
        HStack(spacing: 2) {
            ForEach(HostDataModel.remotePollChoices, id: \.self) { value in
                chip(value)
            }
        }
        .padding(2.5)
        .background(
            Color.primary.opacity(colorScheme == .dark ? 0.12 : 0.09),
            in: RoundedRectangle(cornerRadius: 8, style: .continuous)
        )
    }

    private func chip(_ value: TimeInterval) -> some View {
        let selected = value == selection
        return Button {
            onSelect(value)
        } label: {
            Text(Self.label(value))
                .font(.system(size: 11, weight: selected ? .semibold : .medium, design: .monospaced))
                .foregroundStyle(selected ? HudInk.primary(colorScheme) : HudInk.secondary(colorScheme))
                .frame(maxWidth: .infinity)
                .padding(.vertical, 3.5)
                .background {
                    if selected {
                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                            .fill(Color.primary.opacity(colorScheme == .dark ? 0.24 : 0.16))
                    }
                }
                .contentShape(Rectangle())
        }
        .buttonStyle(QuietPressButtonStyle(pressedScale: 0.95))
        .accessibilityLabel("Every \(Self.spoken(value))")
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

/// Neutral below 80 %, bold primary from 80 %, amber from 92 % (This Mac's GPU headline rules).
private func busyTint(_ busy: Double?, _ scheme: ColorScheme) -> Color {
    guard let busy else { return HudInk.secondary(scheme) }
    if busy >= 92 { return HudInk.warning(scheme) }
    return busy >= 80 ? HudInk.primary(scheme) : HudInk.secondary(scheme)
}

// MARK: - Jellyfin Card (laid out like This Mac's GPU + Unified Memory tile)

/// iGPU and Jellyfin CPU trace, then the host's memory with Jellyfin's share drawn like MLX's on This Mac:
/// Jellyfin (primary) · other used (secondary) · free.
struct JellyfinCard: View {
    let hosts: HostDataModel
    let alias: String
    let isDetailed: Bool

    @State private var traceMode: TraceMode = .gpu
    @Environment(\.colorScheme) private var colorScheme

    enum TraceMode {
        case gpu
        case cpu
    }

    var body: some View {
        let stats = (hosts.remoteStats[alias] ?? Cached()).value
        let history = hosts.remoteHistory[alias] ?? RemoteHostHistory()
        VStack(alignment: .leading, spacing: 11) {
            serviceSection(stats, history: history)
            if let stats, stats.memTotalMB != nil {
                memorySection(stats)
            }
        }
        .padding(.horizontal, tilePaddingH)
        .padding(.vertical, tilePaddingV)
        .hudTileSurface(in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .animation(HudMotion.tabSwitch, value: isDetailed)
    }

    // MARK: iGPU / CPU

    @ViewBuilder
    private func serviceSection(_ stats: RemoteHostStats?, history: RemoteHostHistory) -> some View {
        let jf = stats?.jellyfin
        let busy = stats?.gpu?.busyPercent.map(Double.init)
        VStack(alignment: .leading, spacing: 5.5) {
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
                Text(headline(stats))
                    .font(.system(size: 12, weight: max(busy ?? 0, jf?.cpuPercent ?? 0) >= 80 ? .semibold : .medium, design: .monospaced).monospacedDigit())
                    .foregroundStyle(busyTint(max(busy ?? 0, jf?.cpuPercent ?? 0), colorScheme))
                    .lineLimit(1)
            }
            .help(stats?.igpuName.map { "iGPU: integrated Radeon \($0.capitalized), shared with the host; only Jellyfin uses it" } ?? "")

            if let stats {
                SmoothMorphLayout(activeTag: isDetailed ? "detailed" : "compact") {
                    if isDetailed {
                        VStack(alignment: .leading, spacing: 5.5) {
                            HStack(spacing: 6) {
                                Text(subline(stats))
                                    .font(.system(size: 11, design: .monospaced).monospacedDigit())
                                    .foregroundStyle(HudInk.muted(colorScheme))
                                    .lineLimit(1)
                                Spacer(minLength: 4)
                                traceToggle
                            }
                            TraceView(
                                values: traceMode == .gpu ? history.igpu : history.jellyfinCPU,
                                minMaxFloor: 100,
                                unitSuffix: "%",
                                showMidline: true,
                                interactiveScrub: true
                            )
                            .frame(height: 28)
                            .padding(.top, 1)
                            .help(traceMode == .gpu
                                ? "iGPU busy % (Jellyfin transcoding), one point per poll (every \(PollIntervalPicker.label(hosts.remotePollInterval))) while \(alias) is shown"
                                : "Jellyfin CPU % (docker stats, 100 = one core), one point per poll (every \(PollIntervalPicker.label(hosts.remotePollInterval)))")
                        }
                        .morphBranchTag("detailed")
                        .transition(.opacity)
                    } else {
                        QuietProgressBar(
                            fraction: (busy ?? 0) / 100,
                            tint: (busy ?? 0) >= 92 ? HudInk.warning(colorScheme) : nil,
                            height: 5.5
                        )
                        .help("iGPU busy %")
                        .morphBranchTag("compact")
                        .transition(.opacity)
                    }
                }
                .clipped()
            }
        }
    }

    private var traceToggle: some View {
        Button {
            withAnimation(HudMotion.hover) { traceMode = (traceMode == .gpu) ? .cpu : .gpu }
        } label: {
            HStack(spacing: 2) {
                Text("GPU")
                    .foregroundStyle(traceMode == .gpu ? HudInk.primary(colorScheme) : HudInk.muted(colorScheme))
                Text("/")
                    .foregroundStyle(HudInk.muted(colorScheme))
                Text("CPU")
                    .foregroundStyle(traceMode == .cpu ? HudInk.primary(colorScheme) : HudInk.muted(colorScheme))
            }
            .font(.system(size: 11, weight: .medium, design: .monospaced))
            .contentShape(Rectangle())
        }
        .buttonStyle(QuietPressButtonStyle(pressedScale: 0.94))
        .help("Switch the trace between the iGPU and Jellyfin's CPU")
        .accessibilityLabel(traceMode == .gpu ? "Trace shows the iGPU; switch to Jellyfin CPU" : "Trace shows Jellyfin CPU; switch to the iGPU")
    }

    /// "iGPU 0% · CPU 4.8% · 445 MB"; "not running" without the container.
    private func headline(_ stats: RemoteHostStats?) -> String {
        guard let stats else { return "—" }
        var parts: [String] = []
        if let busy = stats.gpu?.busyPercent { parts.append("iGPU \(busy)%") }
        guard let jf = stats.jellyfin else {
            parts.append("not running")
            return parts.joined(separator: " · ")
        }
        parts.append(String(format: "CPU %.1f%%", jf.cpuPercent))
        parts.append(HostSpec.bytesLabel(jf.memBytes))
        return parts.joined(separator: " · ")
    }

    /// ":8096 · idle · VRAM 24 MB / 2 GB".
    private func subline(_ stats: RemoteHostStats) -> String {
        var parts: [String] = []
        if let p = stats.jellyfinPort { parts.append(":\(p)") }
        if let act = stats.jellyfinActivity { parts.append(act) }
        if let used = stats.gpu?.vramUsedBytes, let total = stats.gpu?.vramTotalBytes {
            parts.append("VRAM \(HostSpec.bytesLabel(used)) / \(HostSpec.bytesLabel(total))")
        }
        return parts.joined(separator: " · ")
    }

    // MARK: Memory

    private func memorySection(_ stats: RemoteHostStats) -> some View {
        let total = stats.memTotalMB ?? 0
        let used = stats.memUsedMB ?? 0
        let jfMB = stats.jellyfin.map { Int($0.memBytes / 1_048_576) } ?? 0
        let otherMB = max(0, used - jfMB)
        let freeMB = max(0, total - used)
        let t = Double(max(1, total))
        let jfFrac = min(1, Double(min(jfMB, used)) / t)
        let otherFrac = min(max(0, 1 - jfFrac), Double(otherMB) / t)
        let availFrac = Double(freeMB) / t
        let pressure: (String, Color) = {
            if availFrac < 0.10 { return ("Critical", HudInk.critical(colorScheme)) }
            if availFrac < 0.20 { return ("High", HudInk.warning(colorScheme)) }
            return ("Normal", HudInk.secondary(colorScheme))
        }()
        let swapUsed = stats.swapUsedMB ?? 0
        return VStack(alignment: .leading, spacing: 5.5) {
            HStack(alignment: .firstTextBaseline, spacing: 4) {
                Text("Memory")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(HudInk.primary(colorScheme))
                Spacer(minLength: 4)
                Text("\(HostSpec.gbLabel(Double(used) / 1024)) / \(HostSpec.gbLabel(Double(total) / 1024))")
                    .font(.system(size: 12, weight: .medium, design: .monospaced).monospacedDigit())
                    .foregroundStyle(HudInk.primary(colorScheme))
                if isDetailed || pressure.0 != "Normal" {
                    Text("· \(pressure.0)")
                        .font(.system(size: 11, weight: pressure.0 == "Normal" ? .regular : .semibold, design: .monospaced))
                        .foregroundStyle(pressure.1)
                }
            }

            GeometryReader { geo in
                let w = geo.size.width
                ZStack(alignment: .leading) {
                    Capsule().fill(HudInk.barTrack(colorScheme))
                    HStack(spacing: 1.5) {
                        if jfFrac > 0.003 {
                            Rectangle()
                                .fill(HudInk.primary(colorScheme).opacity(0.92))
                                .frame(width: max(2, w * CGFloat(jfFrac)))
                        }
                        if otherFrac > 0.003 {
                            Rectangle()
                                .fill(Color.primary.opacity(colorScheme == .dark ? 0.48 : 0.42))
                                .frame(width: max(2, w * CGFloat(otherFrac)))
                        }
                        Spacer(minLength: 0)
                    }
                    .clipShape(Capsule())
                }
            }
            .frame(height: 5.5)
            .animation(HudMotion.bar, value: jfFrac)
            .animation(HudMotion.bar, value: otherFrac)

            HStack(spacing: 6) {
                Text("\(stats.jellyfin == nil ? "Jellyfin —" : "Jellyfin \(mbShort(jfMB))") · Other \(mbShort(otherMB)) · Free \(mbShort(freeMB))")
                    .font(.system(size: 11, design: .monospaced).monospacedDigit())
                    .foregroundStyle(HudInk.secondary(colorScheme))
                    .lineLimit(1)
                Spacer(minLength: 4)
                if !isDetailed && swapUsed > 64 { swapText(stats) }
            }
            if isDetailed {
                HStack(spacing: 6) {
                    Text(secondLine(stats))
                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                        .foregroundStyle(HudInk.muted(colorScheme))
                        .lineLimit(1)
                    Spacer(minLength: 4)
                    if swapUsed > 64 { swapText(stats) }
                }
            }
        }
        .help("Used = total − available (free -m); Jellyfin = its container (docker stats); Free = available")
    }

    /// "Cache 6.7G · Swap 4.0G".
    private func secondLine(_ stats: RemoteHostStats) -> String {
        var parts: [String] = []
        if let c = stats.memCacheMB { parts.append("Cache \(mbShort(c))") }
        if let t = stats.swapTotalMB, t > 0 { parts.append("Swap \(mbShort(t))") }
        return parts.joined(separator: " · ")
    }

    private func swapText(_ stats: RemoteHostStats) -> some View {
        Text("Swp \(mbShort(stats.swapUsedMB ?? 0))")
            .font(.system(size: 11, weight: .medium, design: .monospaced).monospacedDigit())
            .foregroundStyle(HudInk.warning(colorScheme))
            .help(stats.swapTotalMB.map { "Swap in use, of \(mbShort($0))" } ?? "Swap in use")
    }

    /// MiB → "0.4G" / "512M", like This Mac's breakdown lines.
    private func mbShort(_ mb: Int) -> String {
        mb >= 1000 || mb == 0 ? String(format: "%.1fG", Double(mb) / 1024) : "\(mb)M"
    }
}
