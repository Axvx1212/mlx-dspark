import AppKit
import MLXMonitorCore
import SwiftUI

// MARK: - High-Contrast Adaptive Ink & Surface Tokens

enum HudInk {
    static func primary(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color.white : Color(white: 0.08)
    }

    static func secondary(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color.white.opacity(0.80) : Color.black.opacity(0.74)
    }

    static func muted(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? Color.white.opacity(0.64) : Color.black.opacity(0.58)
    }

    static func accent(_ scheme: ColorScheme) -> Color {
        scheme == .dark
            ? Color(red: 0.42, green: 0.68, blue: 1.0)
            : Color(red: 0.08, green: 0.40, blue: 0.86)
    }

    static func warning(_ scheme: ColorScheme) -> Color {
        scheme == .dark
            ? Color(red: 1.0, green: 0.72, blue: 0.25)
            : Color(red: 0.74, green: 0.38, blue: 0.0)
    }

    static func critical(_ scheme: ColorScheme) -> Color {
        scheme == .dark
            ? Color(red: 1.0, green: 0.42, blue: 0.42)
            : Color(red: 0.78, green: 0.12, blue: 0.14)
    }

    static func ready(_ scheme: ColorScheme) -> Color {
        scheme == .dark
            ? Color(red: 0.28, green: 0.86, blue: 0.56)
            : Color(red: 0.06, green: 0.48, blue: 0.24)
    }

    static func barTrack(_ scheme: ColorScheme) -> Color {
        Color.primary.opacity(scheme == .dark ? 0.22 : 0.16)
    }

    static func divider(_ scheme: ColorScheme) -> Color {
        Color.primary.opacity(scheme == .dark ? 0.18 : 0.14)
    }
}

// MARK: - Unified Motion Curves & Tactile Button Style

enum HudMotion {
    static let tabSwitch: Animation = .snappy(duration: 0.22, extraBounce: 0.0)
    static let expand: Animation = .snappy(duration: 0.22, extraBounce: 0.0)
    static let hover: Animation = .easeOut(duration: 0.12)
    static let press: Animation = .easeOut(duration: 0.08)
    static let bar: Animation = .snappy(duration: 0.24, extraBounce: 0.0)
}

struct QuietPressButtonStyle: ButtonStyle {
    var pressedScale: CGFloat = 0.975

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? pressedScale : 1.0)
            .opacity(configuration.isPressed ? 0.84 : 1.0)
            .animation(HudMotion.press, value: configuration.isPressed)
    }
}

struct HudTileSurface<S: InsettableShape>: ViewModifier {
    let shape: S
    @Environment(\.colorScheme) private var colorScheme

    func body(content: Content) -> some View {
        content
            .clipShape(shape)
            .background {
                ZStack {
                    shape.fill(.regularMaterial)
                    shape.fill(
                        Color(nsColor: .windowBackgroundColor)
                            .opacity(colorScheme == .dark ? 0.88 : 0.90)
                    )
                }
                .clipShape(shape)
                // Attach shadow strictly to the simple rounded shape (never the composite text subtree)
                // so CoreAnimation never re-rasterizes the tile silhouette during height animations.
                .shadow(
                    color: Color.black.opacity(colorScheme == .dark ? 0.40 : 0.16),
                    radius: 10,
                    x: 0,
                    y: 4
                )
            }
            .overlay {
                shape.strokeBorder(
                    Color.primary.opacity(colorScheme == .dark ? 0.22 : 0.16),
                    lineWidth: 1.0
                )
                .allowsHitTesting(false)
            }
    }
}

extension View {
    func hudTileSurface<S: InsettableShape>(in shape: S) -> some View {
        modifier(HudTileSurface(shape: shape))
    }
}

// MARK: - Quiet Semantic Status Dot (Zero Halo, Zero Idle Animation)

struct QuietStatusDot: View {
    let color: Color
    var size: CGFloat = 7
    var outlined: Bool = false

    var body: some View {
        if outlined {
            Circle()
                .strokeBorder(color, lineWidth: 1.3)
                .frame(width: size, height: size)
        } else {
            Circle()
                .fill(color)
                .frame(width: size, height: size)
        }
    }
}

// MARK: - Crisp Monochrome Vector Trace (Zero Blur, Solid Hover Badge)

struct TraceView: View {
    let values: [Double]
    let minMaxFloor: Double
    let unitSuffix: String
    var showMidline: Bool = true
    var interactiveScrub: Bool = true

    @State private var hoverX: CGFloat? = nil
    @Environment(\.colorScheme) private var colorScheme

    private var peakValue: Double {
        values.max() ?? 0
    }

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let h = geo.size.height
            let maxVal = max(minMaxFloor, peakValue * 1.12)
            let count = values.count
            let hoverIndex: Int? = {
                guard interactiveScrub, let hx = hoverX, count > 1, w > 1 else { return nil }
                let frac = min(1.0, max(0.0, hx / w))
                return Int((frac * CGFloat(count - 1)).rounded())
            }()

            ZStack(alignment: .topTrailing) {
                if count > 1 && w > 4 && h > 4 {
                    Canvas { ctx, size in
                        let cw = size.width
                        let ch = size.height
                        let padTop: CGFloat = 3
                        let padBottom: CGFloat = 2
                        let usableH = max(1, ch - padTop - padBottom)

                        if showMidline {
                            let midY = padTop + usableH * 0.5
                            var mid = Path()
                            mid.move(to: CGPoint(x: 0, y: midY))
                            mid.addLine(to: CGPoint(x: cw, y: midY))
                            ctx.stroke(
                                mid,
                                with: .color(HudInk.divider(colorScheme)),
                                style: StrokeStyle(lineWidth: 0.6, dash: [2, 3])
                            )
                        }

                        let pts: [CGPoint] = values.enumerated().map { idx, val in
                            let x = cw * CGFloat(idx) / CGFloat(count - 1)
                            let norm = min(1.0, max(0.0, val / maxVal))
                            let y = padTop + usableH * (1.0 - CGFloat(norm))
                            return CGPoint(x: x, y: y)
                        }

                        let curve = smoothCurvePath(points: pts)
                        ctx.stroke(
                            curve,
                            with: .color(HudInk.primary(colorScheme).opacity(0.90)),
                            style: StrokeStyle(lineWidth: 1.4, lineCap: .round, lineJoin: .round)
                        )

                        if let idx = hoverIndex, idx >= 0 && idx < pts.count {
                            let pt = pts[idx]
                            var vLine = Path()
                            vLine.move(to: CGPoint(x: pt.x, y: 0))
                            vLine.addLine(to: CGPoint(x: pt.x, y: ch))
                            ctx.stroke(
                                vLine,
                                with: .color(HudInk.muted(colorScheme).opacity(0.65)),
                                style: StrokeStyle(lineWidth: 0.75, dash: [2, 2])
                            )
                            let dotRect = CGRect(x: pt.x - 2.4, y: pt.y - 2.4, width: 4.8, height: 4.8)
                            ctx.fill(Path(ellipseIn: dotRect), with: .color(HudInk.primary(colorScheme)))
                        }
                    }

                    if let idx = hoverIndex, idx >= 0 && idx < values.count {
                        Text(formatSample(values[idx]))
                            .font(.system(size: 11, weight: .semibold, design: .monospaced).monospacedDigit())
                            .foregroundStyle(HudInk.primary(colorScheme))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 1.5)
                            .background {
                                ZStack {
                                    Capsule().fill(.regularMaterial)
                                    Capsule().fill(
                                        Color(nsColor: .windowBackgroundColor)
                                            .opacity(colorScheme == .dark ? 0.90 : 0.92)
                                    )
                                }
                            }
                            .clipShape(Capsule())
                            .overlay(
                                Capsule()
                                    .strokeBorder(
                                        Color.primary.opacity(colorScheme == .dark ? 0.24 : 0.18),
                                        lineWidth: 0.75
                                    )
                            )
                    }
                }
            }
            .contentShape(Rectangle())
            .onContinuousHover { phase in
                guard interactiveScrub else { return }
                switch phase {
                case .active(let loc):
                    hoverX = loc.x
                case .ended:
                    hoverX = nil
                }
            }
        }
    }

    private func formatSample(_ value: Double) -> String {
        if unitSuffix == "%" {
            return "\(Int(value.rounded()))%"
        }
        if value >= 100 {
            return String(format: "%.0f%@", value, unitSuffix)
        }
        return String(format: "%.1f%@", value, unitSuffix)
    }

    private func smoothCurvePath(points: [CGPoint]) -> Path {
        var path = Path()
        guard points.count >= 2 else { return path }
        path.move(to: points[0])
        if points.count == 2 {
            path.addLine(to: points[1])
            return path
        }
        for i in 0..<(points.count - 1) {
            let p0 = points[max(0, i - 1)]
            let p1 = points[i]
            let p2 = points[i + 1]
            let p3 = points[min(points.count - 1, i + 2)]

            let cp1x = p1.x + (p2.x - p0.x) / 6.0
            let cp1y = clampY(p1.y + (p2.y - p0.y) / 6.0, a: p1.y, b: p2.y)
            let cp2x = p2.x - (p3.x - p1.x) / 6.0
            let cp2y = clampY(p2.y - (p3.y - p1.y) / 6.0, a: p1.y, b: p2.y)

            path.addCurve(to: p2, control1: CGPoint(x: cp1x, y: cp1y), control2: CGPoint(x: cp2x, y: cp2y))
        }
        return path
    }

    private func clampY(_ y: CGFloat, a: CGFloat, b: CGFloat) -> CGFloat {
        min(max(a, b), max(min(a, b), y))
    }
}

// MARK: - Speculative Draft Acceptance Pips (High-Contrast Monochrome)

struct SpecDraftPips: View {
    let maxSlots: Int
    let acceptedAvg: Double

    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        let slots = max(1, min(12, maxSlots))
        let fillLevel = min(Double(slots), max(0, acceptedAvg))
        HStack(spacing: 3) {
            ForEach(0..<slots, id: \.self) { idx in
                let pipFill = min(1.0, max(0.0, fillLevel - Double(idx)))
                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(HudInk.barTrack(colorScheme))
                    if pipFill > 0.05 {
                        Capsule()
                            .fill(HudInk.primary(colorScheme).opacity(0.90))
                            .scaleEffect(x: CGFloat(pipFill), y: 1.0, anchor: .leading)
                    }
                }
                .frame(height: 4.5)
            }
        }
        .animation(HudMotion.bar, value: fillLevel)
    }
}

// MARK: - Quiet Linear Bar (Monochrome or Semantic Tint, Zero Shimmer)

struct QuietProgressBar: View {
    let fraction: Double
    var tint: Color? = nil
    var height: CGFloat = 5.5

    @Environment(\.colorScheme) private var colorScheme

    private var clamped: CGFloat {
        CGFloat(min(1.0, max(0.0, fraction)))
    }

    var body: some View {
        let fillTint = tint ?? HudInk.primary(colorScheme).opacity(0.90)
        ZStack(alignment: .leading) {
            Capsule()
                .fill(HudInk.barTrack(colorScheme))
            Rectangle()
                .fill(fillTint)
                .scaleEffect(x: clamped > 0.005 ? clamped : 0.0, y: 1.0, anchor: .leading)
        }
        .clipShape(Capsule())
        .frame(height: height)
        .animation(HudMotion.bar, value: clamped)
    }
}

// MARK: - Compact Quiet Segmented Switch (Anchor-Gliding Pill)

private struct DensitySegmentAnchorKey: PreferenceKey {
    static var defaultValue: Anchor<CGRect>? = nil
    static func reduce(value: inout Anchor<CGRect>?, nextValue: () -> Anchor<CGRect>?) {
        if let next = nextValue() {
            value = next
        }
    }
}

struct CompactSegmentedSwitch: View {
    @Binding var selection: DisplayDensity
    @State private var hoveredDensity: DisplayDensity? = nil
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        HStack(spacing: 2) {
            segment(.compact, label: "Compact")
            segment(.detailed, label: "Detailed")
        }
        .padding(2.5)
        .backgroundPreferenceValue(DensitySegmentAnchorKey.self) { anchor in
            GeometryReader { proxy in
                if let anchor {
                    let rect = proxy[anchor]
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .fill(Color.primary.opacity(colorScheme == .dark ? 0.24 : 0.16))
                        .overlay(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .strokeBorder(Color.primary.opacity(colorScheme == .dark ? 0.22 : 0.14), lineWidth: 0.5)
                        )
                        .frame(width: rect.width, height: rect.height)
                        .offset(x: rect.minX, y: rect.minY)
                        .animation(HudMotion.tabSwitch, value: selection)
                }
            }
            .allowsHitTesting(false)
        }
        .background(
            Color.primary.opacity(colorScheme == .dark ? 0.12 : 0.09),
            in: RoundedRectangle(cornerRadius: 8, style: .continuous)
        )
    }

    private func segment(_ value: DisplayDensity, label: String) -> some View {
        let selected = (selection == value)
        let hovered = (hoveredDensity == value && !selected)
        return Button {
            guard selection != value else { return }
            withAnimation(HudMotion.tabSwitch) {
                selection = value
            }
        } label: {
            Text(label)
                .font(.system(size: 11.5, weight: selected ? .semibold : .medium))
                .foregroundStyle(
                    selected || hovered ? HudInk.primary(colorScheme) : HudInk.secondary(colorScheme)
                )
                .padding(.horizontal, 9)
                .padding(.vertical, 3.5)
                .background {
                    if hovered {
                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                            .fill(Color.primary.opacity(colorScheme == .dark ? 0.08 : 0.06))
                    }
                }
                .anchorPreference(key: DensitySegmentAnchorKey.self, value: .bounds) { bounds in
                    selected ? bounds : nil
                }
                .contentShape(Rectangle())
        }
        .buttonStyle(QuietPressButtonStyle(pressedScale: 0.97))
        .onHover { isOver in
            withAnimation(HudMotion.hover) {
                hoveredDensity = isOver ? value : (hoveredDensity == value ? nil : hoveredDensity)
            }
        }
    }
}

// MARK: - Quiet Controls

struct BorderlessIconButton: View {
    let systemName: String
    var tint: Color? = nil
    var isDisabled: Bool = false
    let help: String
    let action: () -> Void

    @State private var hovered = false
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        Button(action: action) {
            Image(systemName: systemName)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(foreground)
                .frame(width: 24, height: 24)
                .background(
                    hovered && !isDisabled ? Color.primary.opacity(0.14) : Color.clear,
                    in: RoundedRectangle(cornerRadius: 6, style: .continuous)
                )
                .contentShape(Rectangle())
        }
        .buttonStyle(QuietPressButtonStyle(pressedScale: 0.92))
        .disabled(isDisabled)
        .onHover { isOver in
            withAnimation(HudMotion.hover) {
                hovered = isOver
            }
        }
        .help(help)
    }

    private var foreground: Color {
        if isDisabled { return HudInk.muted(colorScheme).opacity(0.55) }
        if let tint { return hovered ? tint : tint.opacity(0.90) }
        return hovered ? HudInk.primary(colorScheme) : HudInk.secondary(colorScheme)
    }
}

struct QuietCapsuleButton: View {
    let title: String
    var systemName: String? = nil
    var tint: Color? = nil
    var isDisabled: Bool = false
    let help: String
    let action: () -> Void

    @State private var hovered = false
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        Button(action: action) {
            HStack(spacing: 4) {
                if let systemName {
                    Image(systemName: systemName)
                        .font(.system(size: 10, weight: .semibold))
                }
                Text(title)
                    .font(.system(size: 11.5, weight: .medium))
            }
            .foregroundStyle(labelColor)
            .padding(.horizontal, 10)
            .padding(.vertical, 4)
            .background(
                bgColor,
                in: Capsule()
            )
            .overlay(
                Capsule()
                    .strokeBorder(borderColor, lineWidth: 0.85)
            )
            .contentShape(Capsule())
        }
        .buttonStyle(QuietPressButtonStyle(pressedScale: 0.96))
        .disabled(isDisabled)
        .onHover { isOver in
            withAnimation(HudMotion.hover) {
                hovered = isOver
            }
        }
        .help(help)
    }

    private var labelColor: Color {
        if isDisabled { return HudInk.muted(colorScheme).opacity(0.55) }
        return tint ?? HudInk.primary(colorScheme)
    }

    private var bgColor: Color {
        if let tint, !isDisabled {
            return tint.opacity(hovered ? 0.26 : 0.16)
        }
        return Color.primary.opacity(hovered && !isDisabled ? 0.22 : 0.13)
    }

    private var borderColor: Color {
        if let tint, !isDisabled {
            return tint.opacity(hovered ? 0.55 : 0.34)
        }
        return Color.primary.opacity(hovered && !isDisabled ? 0.36 : 0.26)
    }
}

struct FooterTextButton: View {
    let title: String
    var isActive: Bool = false
    let help: String
    let action: () -> Void

    @State private var hovered = false
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        Button(action: action) {
            HStack(spacing: 4) {
                if isActive {
                    Circle()
                        .fill(HudInk.accent(colorScheme))
                        .frame(width: 5, height: 5)
                }
                Text(title)
                    .font(.system(size: 11.5, weight: isActive ? .semibold : .medium))
                    .foregroundStyle(isActive || hovered ? HudInk.primary(colorScheme) : HudInk.secondary(colorScheme))
            }
            .padding(.horizontal, 6)
            .padding(.vertical, 3.5)
            .background(
                hovered ? Color.primary.opacity(0.12) : Color.clear,
                in: RoundedRectangle(cornerRadius: 6, style: .continuous)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(QuietPressButtonStyle(pressedScale: 0.96))
        .onHover { isOver in
            withAnimation(HudMotion.hover) {
                hovered = isOver
            }
        }
        .help(help)
    }
}

struct HairlineDivider: View {
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        Rectangle()
            .fill(HudInk.divider(colorScheme))
            .frame(height: 0.75)
    }
}

// MARK: - Zero-Overlap Clipped Accordion Reveal

struct AccordionReveal<Content: View>: View {
    let isExpanded: Bool
    @ViewBuilder let content: () -> Content

    var body: some View {
        AccordionContainer(progress: isExpanded ? 1.0 : 0.0, content: content)
    }
}

private struct AccordionContainer<Content: View>: View, Animatable {
    var progress: CGFloat
    @ViewBuilder let content: () -> Content

    var animatableData: CGFloat {
        get { progress }
        set { progress = newValue }
    }

    var body: some View {
        if progress > 0.001 {
            AccordionLayout(progress: progress) {
                content()
                    .opacity(Double(min(1.0, progress * 1.35)))
            }
            .clipped()
            .allowsHitTesting(progress > 0.5)
        }
    }
}

private struct AccordionLayout: Layout {
    var progress: CGFloat

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        guard let first = subviews.first else { return .zero }
        let natural = first.sizeThatFits(proposal)
        return CGSize(
            width: proposal.width ?? natural.width,
            height: max(0, natural.height * progress)
        )
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        guard let first = subviews.first else { return }
        let natural = first.sizeThatFits(proposal)
        first.place(
            at: CGPoint(x: bounds.minX, y: bounds.minY),
            anchor: .topLeading,
            proposal: ProposedViewSize(width: bounds.width, height: natural.height)
        )
    }
}

// MARK: - Smooth Tab / Scope Morph Layout (Zero Stacking, Zero Height Stall)

private struct MorphBranchTagKey: LayoutValueKey {
    static let defaultValue: String = ""
}

extension View {
    func morphBranchTag(_ tag: String) -> some View {
        layoutValue(key: MorphBranchTagKey.self, value: tag)
    }
}

struct SmoothMorphLayout: Layout {
    let activeTag: String

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let target = subviews.first(where: { $0[MorphBranchTagKey.self] == activeTag }) ?? subviews.last
        guard let target else { return .zero }
        return target.sizeThatFits(proposal)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        for subview in subviews {
            let natural = subview.sizeThatFits(ProposedViewSize(width: bounds.width, height: nil))
            subview.place(
                at: CGPoint(x: bounds.minX, y: bounds.minY),
                anchor: .topLeading,
                proposal: ProposedViewSize(width: bounds.width, height: natural.height)
            )
        }
    }
}

// MARK: - Usage Limit Bar (Remaining Share + Pace Tick)

/// Fill = share LEFT (full bar = untouched). The optional tick marks the share expected to be left at an even
/// pace (time to reset / window); a fill ending left of the tick means the limit is burning faster than pace.
struct LimitBar: View {
    let fraction: Double
    var pace: Double? = nil
    var tint: Color? = nil
    var barHeight: CGFloat = 5.5
    var tickHeight: CGFloat = 11

    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let h = geo.size.height
            ZStack(alignment: .topLeading) {
                QuietProgressBar(fraction: fraction, tint: tint, height: barHeight)
                    .frame(width: w, height: h, alignment: .center)
                if let pace, w > 6 {
                    let x = min(w - 1.5, max(1.5, w * CGFloat(min(1, max(0, pace)))))
                    // A gap in the tile colour keeps the tick readable over the bright neutral fill.
                    RoundedRectangle(cornerRadius: 1.5, style: .continuous)
                        .fill(Color(nsColor: .windowBackgroundColor))
                        .frame(width: 4.5, height: tickHeight)
                        .position(x: x, y: h / 2)
                    RoundedRectangle(cornerRadius: 1, style: .continuous)
                        .fill(HudInk.primary(colorScheme))
                        .frame(width: 1.6, height: tickHeight)
                        .position(x: x, y: h / 2)
                }
            }
        }
        .frame(height: max(barHeight, tickHeight))
        .accessibilityElement()
        .accessibilityLabel("\(Int((fraction * 100).rounded()))% left")
    }
}

// MARK: - Uppercase Mono Key / Value Cell (2×2 spec grids)

struct KeyValueCell: View {
    let key: String
    let value: String
    var valueTint: Color? = nil

    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(key)
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .foregroundStyle(HudInk.muted(colorScheme))
                .lineLimit(1)
            Text(value)
                .font(.system(size: 12, design: .monospaced).monospacedDigit())
                .foregroundStyle(valueTint ?? HudInk.primary(colorScheme))
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}
