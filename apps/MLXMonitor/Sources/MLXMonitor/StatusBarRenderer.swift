import AppKit
import MLXMonitorCore

/// Zero-SwiftUI AppKit renderer for `NSStatusBarButton`.
/// Draws a cached Retina circle dot + `NSAttributedString` directly onto the button,
/// eliminating the status bar `NSHostingView` and SwiftUI idle overhead.
@MainActor
final class StatusBarRenderer {
    private struct DotCacheKey: Hashable {
        let tone: MenuBarTone
        let outlined: Bool
        let sizeTenths: Int
    }

    private var lastPresentation: MenuBarPresentation?
    private var dotCache: [DotCacheKey: NSImage] = [:]

    func apply(_ presentation: MenuBarPresentation, to button: NSStatusBarButton) {
        guard presentation != lastPresentation else { return }
        lastPresentation = presentation

        button.image = dotImage(
            tone: presentation.tone,
            outlined: presentation.outlinedDot,
            dotSize: presentation.dotSize
        )
        button.imagePosition = .imageLeading
        button.imageHugsTitle = true
        button.attributedTitle = makeAttributedTitle(for: presentation)
    }

    private func makeAttributedTitle(for presentation: MenuBarPresentation) -> NSAttributedString {
        if presentation.outlinedDot {
            return NSAttributedString(
                string: presentation.text,
                attributes: [
                    .font: NSFont.monospacedSystemFont(ofSize: 11, weight: .medium),
                    .foregroundColor: NSColor.secondaryLabelColor,
                ]
            )
        }

        let primaryWeight: NSFont.Weight = (presentation.tone == .active) ? .semibold : .medium
        let primarySize: CGFloat = (presentation.tone == .critical) ? 11 : 11.5
        let result = NSMutableAttributedString(
            string: presentation.text,
            attributes: [
                .font: NSFont.monospacedSystemFont(ofSize: primarySize, weight: primaryWeight),
                .foregroundColor: NSColor.labelColor,
            ]
        )

        if let sec = presentation.secondaryText, !sec.isEmpty {
            result.append(
                NSAttributedString(
                    string: " \(sec)",
                    attributes: [
                        .font: NSFont.monospacedSystemFont(ofSize: 11, weight: .regular),
                        .foregroundColor: NSColor.secondaryLabelColor,
                    ]
                )
            )
        }
        return result
    }

    private func dotImage(tone: MenuBarTone, outlined: Bool, dotSize: Double) -> NSImage {
        let sizeTenths = Int((dotSize * 10.0).rounded())
        let key = DotCacheKey(tone: tone, outlined: outlined, sizeTenths: sizeTenths)
        if let cached = dotCache[key] {
            return cached
        }

        let canvas = NSSize(width: 8, height: 8)
        let img = NSImage(size: canvas, flipped: false) { bounds in
            let d = CGFloat(dotSize)
            let rect = NSRect(
                x: (bounds.width - d) * 0.5,
                y: (bounds.height - d) * 0.5,
                width: d,
                height: d
            )

            let color: NSColor
            switch tone {
            case .neutral:
                color = NSColor.black
            case .muted:
                color = NSColor.black.withAlphaComponent(0.60)
            case .active:
                color = NSColor(srgbRed: 0.36, green: 0.65, blue: 1.0, alpha: 1.0)
            case .warning:
                color = NSColor.systemOrange
            case .critical:
                color = NSColor.systemRed
            }

            if outlined {
                let path = NSBezierPath(ovalIn: rect.insetBy(dx: 0.55, dy: 0.55))
                path.lineWidth = 1.1
                color.setStroke()
                path.stroke()
            } else {
                color.setFill()
                NSBezierPath(ovalIn: rect).fill()
            }
            return true
        }

        img.isTemplate = (tone == .neutral || tone == .muted)
        dotCache[key] = img
        return img
    }
}
