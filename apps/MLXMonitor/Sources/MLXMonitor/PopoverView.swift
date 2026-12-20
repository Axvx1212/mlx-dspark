import AppKit
import MLXMonitorCore
import SwiftUI

/// Two-Tile High-Contrast Frosted HUD (`376 pt` content width + `16 pt` outer gutter).
/// Zero scrollbars, 3-size typographic hierarchy (`13 / 12 / 11 pt`), tabular numbers.
struct PopoverView: View {
    @Bindable var store: MonitorStore
    var onContentSizeChange: ((CGSize) -> Void)? = nil

    @State private var expandedPorts: Set<Int> = []
    @State private var snippetPort: Int? = nil
    @State private var switcherPort: Int? = nil
    @State private var customModelRepo: String = ""
    @State private var gpuChartMode: GPUChartMode = .utilization
    @State private var hostMenuOpen: Bool = false
    @State private var topChromeHeight: CGFloat = 0
    @State private var footerHeight: CGFloat = 0
    @State private var cardsNaturalHeight: CGFloat = 0
    @State private var usageButtonMidX: CGFloat = 0
    @AppStorage("mlxMonitor.sessionsExpanded") private var sessionsExpanded: Bool = false
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    enum GPUChartMode {
        case utilization
        case power
    }

    var body: some View {
        let hosts = store.hosts
        VStack(spacing: 8) {
            VStack(spacing: 8) {
                HostBar(
                    hosts: hosts,
                    menuOpen: $hostMenuOpen,
                    usageOpen: store.usageViewOpen,
                    onToggleUsage: toggleUsageView,
                    onUsageButtonMidX: { usageButtonMidX = $0 }
                )

                AccordionReveal(isExpanded: hostMenuOpen) {
                    HostMenu(hosts: hosts, localSpec: store.localHostSpec) { host in
                        withAnimation(HudMotion.expand) {
                            hostMenuOpen = false
                            hosts.selectedHost = host
                        }
                    }
                    .padding(.horizontal, 6)
                }

                if let banner = store.statusBanner {
                    statusBannerPill(banner)
                        .transition(.opacity.combined(with: .move(edge: .top)))
                }
            }
            .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { topChromeHeight = $0 }
            .zIndex(1)

            cardsSection

            footerBar
                .hudTileSurface(in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { footerHeight = $0 }
                .zIndex(1)
        }
        .animation(HudMotion.tabSwitch, value: store.statusBanner != nil)
        .animation(HudMotion.tabSwitch, value: hosts.selectedHost)
        .animation(HudMotion.tabSwitch, value: store.displayDensity)
        // Set by the usage button and by Esc (AppDelegate); Reduce Motion gets a plain crossfade.
        .animation(reduceMotion ? .easeInOut(duration: 0.15) : HudMotion.expand, value: store.usageViewOpen)
        .frame(width: 376)
        .coordinateSpace(.named(HudSpace.content))
        // Clear outer gutter so tile shadows and crisp rims never clip
        .padding(16)
        .fixedSize(horizontal: false, vertical: true)
        .onGeometryChange(for: CGSize.self) { proxy in
            proxy.size
        } action: { newSize in
            onContentSizeChange?(newSize)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .background(Color.clear)
        .onChange(of: store.isPopoverOpen) { _, open in
            if !open {
                snippetPort = nil
                switcherPort = nil
                hostMenuOpen = false
            }
        }
    }

    // MARK: - Host Cards (scroll only when they would not fit on screen)

    /// Room left for the cards between the host bar and the footer.
    private var cardsMaxHeight: CGFloat {
        guard store.hudMaxContentHeight > 0 else { return 0 }
        return max(220, store.hudMaxContentHeight - topChromeHeight - footerHeight - 16)
    }

    @ViewBuilder
    private var cardsSection: some View {
        let limit = cardsMaxHeight
        if limit > 0 && cardsNaturalHeight > limit + 0.5 {
            // Overlay scrollers only appear while scrolling, so the at-rest look is unchanged.
            // The viewport starts 8 pt higher (into the gap below the host bar) with 10 pt of top inset, so the
            // first card sits where it would unscrolled and the usage view's caret is not clipped.
            ScrollView(.vertical, showsIndicators: true) {
                cardsStack
                    .frame(width: 376)
                    .padding(.horizontal, 16)
                    .padding(.top, 10)
                    .padding(.bottom, 2)
            }
            .padding(.horizontal, -16)
            .frame(height: limit + 8)
            .padding(.top, -8)
        } else {
            cardsStack
        }
    }

    /// The usage view (from the host bar's usage button) or the host's cards. Both branches sit at the top of
    /// one slot sized to the active one, so the swap crossfades without stacking; the clip (padded for tile
    /// shadows) keeps the taller outgoing branch from showing below the footer while it fades.
    private var cardsStack: some View {
        let usageOpen = store.usageViewOpen
        return SmoothMorphLayout(activeTag: usageOpen ? "usage" : "cards") {
            if usageOpen {
                // The caret only points at the button when nothing (host menu, banner) sits between them.
                UsageLimitsCard(
                    hosts: store.hosts,
                    caretX: (hostMenuOpen || store.statusBanner != nil) ? nil : usageButtonMidX
                )
                    .morphBranchTag("usage")
                    .transition(reduceMotion ? .opacity : .opacity.combined(with: .offset(y: -8)))
            } else {
                hostCards
                    .morphBranchTag("cards")
                    .transition(.opacity)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 18)
        .clipped()
        .padding(.horizontal, -16)
        .padding(.vertical, -18)
        .fixedSize(horizontal: false, vertical: true)
        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { cardsNaturalHeight = $0 }
    }

    private var hostCards: some View {
        let hosts = store.hosts
        let isDetailed = (store.displayDensity == .detailed)
        return VStack(spacing: 8) {
            switch hosts.selectedHost {
            case .local:
                inferenceTile
                siliconTile
            case .remote(let alias):
                // Mirrors This Mac: system card, then the GPU + memory tile (Jellyfin's iGPU and memory share).
                RemoteSystemCard(hosts: hosts, alias: alias, isDetailed: isDetailed)
                JellyfinCard(hosts: hosts, alias: alias, isDetailed: isDetailed)
            }
            // Last on every host and density, where the mockup puts it.
            SessionsStrip(hosts: hosts, isExpanded: $sessionsExpanded)
        }
    }

    private func toggleUsageView() {
        if !store.usageViewOpen && hostMenuOpen {
            withAnimation(HudMotion.expand) { hostMenuOpen = false }
        }
        store.usageViewOpen.toggle()
    }

    // MARK: - Transient Banner

    private func statusBannerPill(_ text: String) -> some View {
        HStack(spacing: 6) {
            Text(text)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(HudInk.primary(colorScheme))
                .lineLimit(1)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .hudTileSurface(in: Capsule())
    }

    // MARK: - Tile 1: Inference Instances

    private var inferenceTile: some View {
        let isMulti = store.instances.count > 1

        return VStack(spacing: 0) {
            if isMulti {
                multiInstanceHeader
                HairlineDivider()
            }

            if store.instances.isEmpty {
                HStack {
                    Text("No MLX servers detected")
                        .font(.system(size: 12))
                        .foregroundStyle(HudInk.secondary(colorScheme))
                    Spacer()
                    QuietCapsuleButton(
                        title: "Start",
                        systemName: "play.fill",
                        help: "Start local.inkling-mlx (:18129)"
                    ) {
                        store.startPrimary()
                    }
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 11)
            } else {
                ForEach(Array(store.instances.enumerated()), id: \.element.id) { idx, inst in
                    if idx > 0 {
                        HairlineDivider()
                    }
                    if isMulti {
                        multiInstanceRow(inst)
                    } else {
                        singleInstanceSection(inst)
                    }
                }
            }
        }
        .hudTileSurface(in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .animation(HudMotion.tabSwitch, value: store.displayDensity)
        .animation(HudMotion.expand, value: store.instances.count)
    }

    private var multiInstanceHeader: some View {
        let ready = store.readyInstances.count
        let loading = store.loadingInstances.count
        let liveTps = store.aggregateLiveTps
        let freeSlots = store.estimatedParallelSlotsRemaining

        return HStack(spacing: 6) {
            Text("MLX Spark")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(HudInk.primary(colorScheme))

            if liveTps > 0.5 {
                Text(String(format: "%.1f t/s", liveTps))
                    .font(.system(size: 12, weight: .semibold, design: .monospaced).monospacedDigit())
                    .foregroundStyle(HudInk.primary(colorScheme))
                    .contentTransition(.numericText())
                if freeSlots > 0 {
                    Text("· +\(freeSlots) free")
                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                        .foregroundStyle(HudInk.muted(colorScheme))
                }
            } else if loading > 0 {
                Text("\(ready) ready · \(loading) loading")
                    .font(.system(size: 11, design: .monospaced).monospacedDigit())
                    .foregroundStyle(HudInk.secondary(colorScheme))
            } else {
                Text("\(ready) ready" + (freeSlots > 0 ? " · +\(freeSlots) free" : ""))
                    .font(.system(size: 11, design: .monospaced).monospacedDigit())
                    .foregroundStyle(HudInk.secondary(colorScheme))
            }

            Spacer(minLength: 4)

            QuietCapsuleButton(
                title: "Parallel",
                systemName: "plus",
                isDisabled: !store.canSafelySpawnParallel,
                help: store.canSafelySpawnParallel
                    ? "Spawn a parallel \(store.parallelTargetName) server on the next free port (:18130+)"
                    : "Needs at least \(store.parallelRequiredLabel) free RAM and normal memory pressure"
            ) {
                store.spawnParallelInstance()
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(Color.primary.opacity(colorScheme == .dark ? 0.05 : 0.03))
    }

    // MARK: - Single Instance Layout (Cleanest Possible Daily View)

    private func singleInstanceSection(_ inst: ModelInstanceSnapshot) -> some View {
        let showGrid = (store.displayDensity == .detailed || expandedPorts.contains(inst.port)) && inst.state != .stopped

        return VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 0) {
                // Row 1: Dot + Model Name + Port + Right Metric
                HStack(spacing: 6) {
                    QuietStatusDot(
                        color: dotColor(inst.state),
                        size: 7,
                        outlined: inst.state == .stopped || inst.state == .noModel
                    )

                    Text(DefaultModel.displayName(reported: inst.modelName))
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(HudInk.primary(colorScheme))
                        .lineLimit(1)

                    Text(":\(String(inst.port))")
                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                        .foregroundStyle(HudInk.muted(colorScheme))
                        .lineLimit(1)

                    Spacer(minLength: 6)

                    rightMetric(inst, preferAvgInDetailed: store.displayDensity == .detailed)
                }
                .contentShape(Rectangle())
                .onTapGesture {
                    guard inst.state != .stopped, store.displayDensity == .compact else { return }
                    toggleExpanded(inst.port)
                }

                // Row 2: Quiet Monospace Spec Line + Headroom
                HStack(spacing: 6) {
                    Text(singleMetaLine(inst))
                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                        .foregroundStyle(HudInk.secondary(colorScheme))
                        .lineLimit(1)

                    Spacer(minLength: 4)

                    if inst.state == .generating {
                        if inst.effectiveMemoryBytes > 0 {
                            Text(ByteFormatter.gbTenth(inst.effectiveMemoryBytes))
                                .font(.system(size: 11, design: .monospaced).monospacedDigit())
                                .foregroundStyle(HudInk.secondary(colorScheme))
                        }
                    } else if store.estimatedParallelSlotsRemaining > 0 {
                        Text("+\(store.estimatedParallelSlotsRemaining) free")
                            .font(.system(size: 11, design: .monospaced).monospacedDigit())
                            .foregroundStyle(HudInk.muted(colorScheme))
                    }
                }
                .padding(.top, 3)

                // Active-only or Loading-only Visual (Zero Dead Box at Idle)
                instanceTransientVisual(inst, traceHeight: 26, showDraftPips: true)

                // Row 3: + Parallel on Left, Quiet Borderless Actions on Right
                HStack(spacing: 6) {
                    QuietCapsuleButton(
                        title: "Parallel",
                        systemName: "plus",
                        isDisabled: !store.canSafelySpawnParallel,
                        help: store.canSafelySpawnParallel
                            ? "Spawn a parallel \(store.parallelTargetName) server on the next free port (:18130+)"
                            : "Needs at least \(store.parallelRequiredLabel) free RAM and normal memory pressure"
                    ) {
                        store.spawnParallelInstance()
                    }

                    Spacer(minLength: 4)

                    instanceActionIcons(inst)
                }
                .padding(.top, 9)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 11)

            // Inline Query Example Drawer (opens when Copy is clicked)
            AccordionReveal(isExpanded: snippetPort == inst.port && inst.state != .stopped) {
                VStack(spacing: 0) {
                    HairlineDivider()
                    querySnippetDrawer(inst)
                }
            }

            // Inline Model Switcher Drawer (opens when Switch is clicked)
            AccordionReveal(isExpanded: switcherPort == inst.port && inst.state != .stopped) {
                VStack(spacing: 0) {
                    HairlineDivider()
                    modelSwitcherDrawer(inst)
                }
            }

            // Detailed 2×2 Spec Grid (Hairline Separated, Zero Nested Boxes)
            AccordionReveal(isExpanded: showGrid) {
                VStack(spacing: 0) {
                    HairlineDivider()
                    instanceSpecGrid(inst)
                }
            }
        }
    }

    // MARK: - Multi-Instance Row

    private func multiInstanceRow(_ inst: ModelInstanceSnapshot) -> some View {
        let isExpanded = expandedPorts.contains(inst.port)

        return VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 0) {
                HStack(spacing: 6) {
                    QuietStatusDot(
                        color: dotColor(inst.state),
                        size: 6.5,
                        outlined: inst.state == .stopped || inst.state == .noModel
                    )

                    Text(DefaultModel.displayName(reported: inst.modelName))
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(HudInk.primary(colorScheme))
                        .lineLimit(1)

                    Text(":\(String(inst.port)) · \(inst.isPrimary ? "main" : "parallel")")
                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                        .foregroundStyle(HudInk.muted(colorScheme))
                        .lineLimit(1)

                    Spacer(minLength: 4)

                    rightMetric(inst, preferAvgInDetailed: false)
                }
                .contentShape(Rectangle())
                .onTapGesture {
                    guard inst.state != .stopped else { return }
                    toggleExpanded(inst.port)
                }

                if inst.state.isLoadingLike {
                    instanceTransientVisual(inst, traceHeight: 18, showDraftPips: false)
                } else {
                    HStack(spacing: 6) {
                        Text(multiMetaLine(inst))
                            .font(.system(size: 11, design: .monospaced).monospacedDigit())
                            .foregroundStyle(HudInk.secondary(colorScheme))
                            .lineLimit(1)

                        Spacer(minLength: 4)

                        instanceActionIcons(inst)
                    }
                    .padding(.top, 2)

                    instanceTransientVisual(
                        inst,
                        traceHeight: 18,
                        showDraftPips: store.displayDensity == .compact
                    )

                    AccordionReveal(isExpanded: store.displayDensity == .detailed && !isExpanded && inst.state.isReadyLike) {
                        HStack(spacing: 6) {
                            Text(compactEngineSummary(inst))
                                .font(.system(size: 11, design: .monospaced).monospacedDigit())
                                .foregroundStyle(HudInk.muted(colorScheme))
                                .lineLimit(1)
                            Spacer(minLength: 4)
                            Text(compactPeakCacheSummary(inst))
                                .font(.system(size: 11, design: .monospaced).monospacedDigit())
                                .foregroundStyle(HudInk.muted(colorScheme))
                                .lineLimit(1)
                        }
                        .padding(.top, 4)
                    }
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)

            AccordionReveal(isExpanded: snippetPort == inst.port && inst.state != .stopped) {
                VStack(spacing: 0) {
                    HairlineDivider()
                    querySnippetDrawer(inst)
                }
            }

            AccordionReveal(isExpanded: switcherPort == inst.port && inst.state != .stopped) {
                VStack(spacing: 0) {
                    HairlineDivider()
                    modelSwitcherDrawer(inst)
                }
            }

            AccordionReveal(isExpanded: isExpanded && inst.state != .stopped) {
                VStack(spacing: 0) {
                    HairlineDivider()
                    instanceSpecGrid(inst)
                }
            }
        }
    }

    // MARK: - Conditional Live Trace / Progress Bar (Never Shown at Idle)

    @ViewBuilder
    private func instanceTransientVisual(
        _ inst: ModelInstanceSnapshot,
        traceHeight: CGFloat,
        showDraftPips: Bool
    ) -> some View {
        if inst.state.isLoadingLike {
            VStack(alignment: .leading, spacing: 4) {
                QuietProgressBar(
                    fraction: inst.effectiveLoadPercent,
                    tint: HudInk.warning(colorScheme),
                    height: 5.5
                )
                HStack(spacing: 6) {
                    Text(loadingCaption(inst))
                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                        .foregroundStyle(HudInk.secondary(colorScheme))
                        .lineLimit(1)
                    Spacer(minLength: 4)
                    BorderlessIconButton(
                        systemName: "xmark.circle",
                        help: "Cancel in-flight download or model load"
                    ) {
                        store.cancelLoad(port: inst.port)
                    }
                    if !inst.isPrimary {
                        instanceActionIcons(inst)
                    }
                }
            }
            .padding(.top, 6)
        } else if case .error(let msg) = inst.state {
            Text(msg)
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(HudInk.critical(colorScheme))
                .lineLimit(2)
                .padding(.top, 5)
        } else if inst.state == .prefilling, let pf = inst.prefillProgress {
            VStack(alignment: .leading, spacing: 3) {
                QuietProgressBar(
                    fraction: pf.fraction,
                    tint: HudInk.accent(colorScheme),
                    height: 5.5
                )
                HStack {
                    Text("Prefilling \(pf.doneTokens) / \(pf.totalTokens) tok")
                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                        .foregroundStyle(HudInk.secondary(colorScheme))
                    Spacer()
                    Text("\(Int((pf.fraction * 100).rounded()))%")
                        .font(.system(size: 11, weight: .medium, design: .monospaced).monospacedDigit())
                        .foregroundStyle(HudInk.secondary(colorScheme))
                }
            }
            .padding(.top, 6)
        } else if inst.state == .generating {
            VStack(spacing: 5) {
                TraceView(
                    values: inst.tpsHistory,
                    minMaxFloor: 100,
                    unitSuffix: " t/s",
                    showMidline: traceHeight >= 22,
                    interactiveScrub: true
                )
                .frame(height: traceHeight)

                if showDraftPips, let maxD = inst.maxDraft.flatMap(Int.init), maxD > 1, inst.liveAcceptLen > 0.1 {
                    HStack(spacing: 7) {
                        Text("DRAFT")
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                            .foregroundStyle(HudInk.muted(colorScheme))
                        SpecDraftPips(maxSlots: maxD, acceptedAvg: inst.liveAcceptLen)
                        Text(String(format: "%.1f / %d", inst.liveAcceptLen, maxD))
                            .font(.system(size: 11, weight: .medium, design: .monospaced).monospacedDigit())
                            .foregroundStyle(HudInk.secondary(colorScheme))
                    }
                }
            }
            .padding(.top, 7)
        }
    }

    // MARK: - Inline Query Snippet Drawer

    private func querySnippetDrawer(_ inst: ModelInstanceSnapshot) -> some View {
        let snippet = store.snippetFormat.snippet(port: inst.port, model: inst.modelName)
        let isCopied = (store.copiedPort == inst.port)

        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 4) {
                ForEach(QuerySnippetFormat.allCases) { fmt in
                    let active = (store.snippetFormat == fmt)
                    Button {
                        withAnimation(HudMotion.tabSwitch) {
                            store.copyQuerySnippet(port: inst.port, model: inst.modelName, format: fmt)
                        }
                    } label: {
                        Text(fmt.label)
                            .font(.system(size: 11, weight: active ? .semibold : .medium, design: .monospaced))
                            .foregroundStyle(active ? HudInk.primary(colorScheme) : HudInk.muted(colorScheme))
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2.5)
                            .background(
                                active ? Color.primary.opacity(colorScheme == .dark ? 0.18 : 0.12) : Color.clear,
                                in: Capsule()
                            )
                            .contentShape(Capsule())
                    }
                    .buttonStyle(QuietPressButtonStyle(pressedScale: 0.96))
                }

                Spacer(minLength: 4)

                if isCopied {
                    Text("Copied")
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .foregroundStyle(HudInk.ready(colorScheme))
                }

                BorderlessIconButton(systemName: "xmark", help: "Close snippet") {
                    withAnimation(HudMotion.expand) {
                        snippetPort = nil
                    }
                }
            }

            Text(snippet)
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(HudInk.primary(colorScheme))
                .lineSpacing(2.5)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .contentShape(Rectangle())
                .onTapGesture {
                    store.copyQuerySnippet(port: inst.port, model: inst.modelName)
                }
                .help("Click to copy snippet again")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(Color.primary.opacity(colorScheme == .dark ? 0.08 : 0.05))
    }

    // MARK: - Inline Model Switcher Drawer

    private func modelSwitcherDrawer(_ inst: ModelInstanceSnapshot) -> some View {
        let entries = Array(store.modelCatalog.prefix(8))

        return VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 6) {
                Text("Switch Model")
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .foregroundStyle(HudInk.primary(colorScheme))

                if store.isLoadingCatalog {
                    Text("scanning…")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(HudInk.muted(colorScheme))
                }

                Spacer(minLength: 4)

                BorderlessIconButton(systemName: "xmark", help: "Close model switcher") {
                    withAnimation(HudMotion.expand) {
                        switcherPort = nil
                    }
                }
            }

            VStack(spacing: 3) {
                ForEach(entries) { entry in
                    Button {
                        withAnimation(HudMotion.expand) {
                            switcherPort = nil
                        }
                        store.reloadInstance(port: inst.port, modelRepo: entry.repo, mode: entry.mode)
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: entry.isLoaded ? "checkmark" : "circle")
                                .font(.system(size: entry.isLoaded ? 10 : 6, weight: .semibold))
                                .foregroundStyle(
                                    entry.isLoaded
                                        ? HudInk.ready(colorScheme)
                                        : HudInk.muted(colorScheme).opacity(0.6)
                                )
                                .frame(width: 11)

                            Text(entry.displayName)
                                .font(.system(size: 11.5, weight: entry.isLoaded ? .semibold : .medium))
                                .foregroundStyle(
                                    entry.fits
                                        ? HudInk.primary(colorScheme)
                                        : HudInk.muted(colorScheme)
                                )
                                .lineLimit(1)

                            Spacer(minLength: 4)

                            if entry.cached {
                                Text("cached")
                                    .font(.system(size: 10.5, design: .monospaced))
                                    .foregroundStyle(HudInk.ready(colorScheme))
                            }

                            Text(entry.ramLabel)
                                .font(.system(size: 10.5, design: .monospaced).monospacedDigit())
                                .foregroundStyle(
                                    entry.fits ? HudInk.secondary(colorScheme) : HudInk.warning(colorScheme)
                                )
                        }
                        .padding(.horizontal, 7)
                        .padding(.vertical, 4.5)
                        .background(
                            entry.isLoaded
                                ? Color.primary.opacity(colorScheme == .dark ? 0.14 : 0.09)
                                : Color.primary.opacity(colorScheme == .dark ? 0.04 : 0.03),
                            in: RoundedRectangle(cornerRadius: 6, style: .continuous)
                        )
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(QuietPressButtonStyle(pressedScale: 0.985))
                    .help(
                        entry.fits
                            ? "Hot-swap :\(String(inst.port)) to \(entry.repo)"
                            : "\(entry.repo) (\(entry.ramLabel)) may exceed free RAM on this Mac"
                    )
                }
            }

            HStack(spacing: 6) {
                TextField("org/hf-model-repo", text: $customModelRepo)
                    .textFieldStyle(.plain)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(HudInk.primary(colorScheme))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4.5)
                    .background(
                        Color.primary.opacity(colorScheme == .dark ? 0.09 : 0.06),
                        in: RoundedRectangle(cornerRadius: 6, style: .continuous)
                    )
                    .onSubmit {
                        submitCustomModel(port: inst.port)
                    }

                QuietCapsuleButton(
                    title: "Load",
                    systemName: "arrow.down.circle",
                    isDisabled: customModelRepo.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                    help: "Load custom Hugging Face MLX repo on :\(String(inst.port))"
                ) {
                    submitCustomModel(port: inst.port)
                }
            }
            .padding(.top, 2)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(Color.primary.opacity(colorScheme == .dark ? 0.08 : 0.05))
    }

    private func submitCustomModel(port: Int) {
        let trimmed = customModelRepo.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        customModelRepo = ""
        withAnimation(HudMotion.expand) {
            switcherPort = nil
        }
        store.reloadInstance(port: port, modelRepo: trimmed, mode: "dflash")
    }

    // MARK: - Clean 2×2 Engine Spec Grid (Detailed / Click-to-Inspect)

    private func instanceSpecGrid(_ inst: ModelInstanceSnapshot) -> some View {
        let drafterText: String = {
            let short = (inst.drafterName ?? "None")
                .replacingOccurrences(of: "Inkling-2-Mini-", with: "")
            if let d = inst.maxDraft, !d.isEmpty {
                return "\(short) · ×\(d)"
            }
            return short
        }()

        let contextText: String = {
            var parts: [String] = []
            if let ctx = inst.contextWindowShort { parts.append(ctx) }
            if let re = inst.reasoningEffort { parts.append("reason \(re)") }
            return parts.isEmpty ? "—" : parts.joined(separator: " · ")
        }()

        let kernelText: String = {
            var tags: [String] = []
            if inst.megaMoe { tags.append("Mega-MoE") }
            if inst.qrsg { tags.append("QRSG") }
            if let spd = inst.cpuSplitSpeedup, spd > 1.01, tags.count < 2 {
                tags.append(String(format: "CPU +%.1f%%", (spd - 1.0) * 100))
            }
            if tags.isEmpty, let prec = inst.turboPrecision { tags.append(prec) }
            return tags.isEmpty ? "Standard" : tags.joined(separator: " · ")
        }()

        let peakCacheText: String = {
            let pk = inst.mlxPeakBytes > 0
                ? ByteFormatter.gbCompact(inst.mlxPeakBytes)
                : ByteFormatter.gbCompact(inst.effectiveMemoryBytes)
            let cacheStr = inst.prefixCachedTokens > 0
                ? "\(ByteFormatter.tokensCompact(inst.prefixCachedTokens))t · \(inst.prefixCacheHits)h"
                : "\(inst.prefixCacheHits) hits"
            return "\(pk) · \(cacheStr)"
        }()

        return LazyVGrid(
            columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)],
            alignment: .leading,
            spacing: 8
        ) {
            kvItem("DRAFTER", drafterText)
            kvItem("CONTEXT", contextText)
            kvItem("KERNELS", kernelText)
            kvItem("PEAK / CACHE", peakCacheText)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
    }

    private func kvItem(_ key: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(key)
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .foregroundStyle(HudInk.muted(colorScheme))
            Text(value)
                .font(.system(size: 12, design: .monospaced).monospacedDigit())
                .foregroundStyle(HudInk.primary(colorScheme))
                .lineLimit(1)
        }
    }

    // MARK: - Tile 2: Apple Silicon Telemetry & Footer

    private var siliconTile: some View {
        let hw = store.hardware
        let totalBytes = max(1.0, Double(hw.totalMemoryBytes))
        let mlxBytes = min(hw.usedMemoryBytes, store.totalMlxMemoryBytes)
        let macOSBytes = hw.usedMemoryBytes > mlxBytes ? (hw.usedMemoryBytes - mlxBytes) : 0
        let freeBytes = hw.totalMemoryBytes > hw.usedMemoryBytes ? (hw.totalMemoryBytes - hw.usedMemoryBytes) : 0

        let mlxFrac = min(1.0, Double(mlxBytes) / totalBytes)
        let macFrac = min(max(0, 1.0 - mlxFrac), Double(macOSBytes) / totalBytes)
        let isDetailed = (store.displayDensity == .detailed)

        return VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 11) {
                // GPU Section
                VStack(alignment: .leading, spacing: 5.5) {
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text("\(shortChipName) GPU")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(HudInk.primary(colorScheme))

                        Spacer(minLength: 4)

                        Text(gpuHeadlineStat)
                            .font(.system(size: 12, weight: hw.gpuDevicePct >= 80 ? .semibold : .medium, design: .monospaced).monospacedDigit())
                            .foregroundStyle(
                                hw.gpuDevicePct >= 92
                                    ? HudInk.warning(colorScheme)
                                    : (hw.gpuDevicePct >= 80 ? HudInk.primary(colorScheme) : HudInk.secondary(colorScheme))
                            )
                    }

                    SmoothMorphLayout(activeTag: isDetailed ? "detailed" : "compact") {
                        if isDetailed {
                            VStack(alignment: .leading, spacing: 5.5) {
                                HStack(spacing: 6) {
                                    Text(gpuDetailedSubline)
                                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                                        .foregroundStyle(HudInk.muted(colorScheme))
                                        .lineLimit(1)

                                    Spacer(minLength: 4)

                                    if hw.gpuPowerWatts != nil {
                                        Button {
                                            withAnimation(HudMotion.hover) {
                                                gpuChartMode = (gpuChartMode == .utilization) ? .power : .utilization
                                            }
                                        } label: {
                                            HStack(spacing: 2) {
                                                Text("%")
                                                    .foregroundStyle(gpuChartMode == .utilization ? HudInk.primary(colorScheme) : HudInk.muted(colorScheme))
                                                Text("/")
                                                    .foregroundStyle(HudInk.muted(colorScheme))
                                                Text("W")
                                                    .foregroundStyle(gpuChartMode == .power ? HudInk.primary(colorScheme) : HudInk.muted(colorScheme))
                                            }
                                            .font(.system(size: 11, weight: .medium, design: .monospaced))
                                            .contentShape(Rectangle())
                                        }
                                        .buttonStyle(QuietPressButtonStyle(pressedScale: 0.94))
                                        .help("Switch GPU trace between Utilization (%) and Power (Watts)")
                                    }
                                }

                                TraceView(
                                    values: gpuChartMode == .power ? hw.gpuPowerHistory : hw.gpuHistory,
                                    minMaxFloor: gpuChartMode == .power ? 35 : 100,
                                    unitSuffix: gpuChartMode == .power ? "W" : "%",
                                    showMidline: true,
                                    interactiveScrub: true
                                )
                                .frame(height: 28)
                                .padding(.top, 1)
                            }
                            .morphBranchTag("detailed")
                            .transition(.opacity)
                        } else {
                            QuietProgressBar(
                                fraction: hw.gpuDevicePct / 100.0,
                                tint: hw.gpuDevicePct >= 92 ? HudInk.warning(colorScheme) : nil,
                                height: 5.5
                            )
                            .morphBranchTag("compact")
                            .transition(.opacity)
                        }
                    }
                    .clipped()
                }

                if MonitorStore.hasFans {
                    fansRow
                }

                // Unified Memory Section
                VStack(alignment: .leading, spacing: 5.5) {
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text("Unified Memory")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(HudInk.primary(colorScheme))

                        Spacer(minLength: 4)

                        HStack(spacing: 4) {
                            Text("\(ByteFormatter.gbCompact(hw.usedMemoryBytes)) / \(ByteFormatter.gbCompact(hw.totalMemoryBytes))")
                                .font(.system(size: 12, weight: .medium, design: .monospaced).monospacedDigit())
                                .foregroundStyle(HudInk.primary(colorScheme))

                            if isDetailed || hw.memoryPressure != .normal {
                                Text("· \(hw.memoryPressure.rawValue.capitalized)")
                                    .font(.system(size: 11, weight: hw.memoryPressure == .normal ? .regular : .semibold, design: .monospaced))
                                    .foregroundStyle(pressureColor(hw.memoryPressure))
                            }
                        }
                    }

                    // High-contrast two-tone monochrome bar (MLX primary, OS secondary)
                    GeometryReader { geo in
                        let w = geo.size.width
                        ZStack(alignment: .leading) {
                            Capsule()
                                .fill(HudInk.barTrack(colorScheme))

                            HStack(spacing: 1.5) {
                                if mlxFrac > 0.003 {
                                    Rectangle()
                                        .fill(HudInk.primary(colorScheme).opacity(0.92))
                                        .frame(width: max(2, w * CGFloat(mlxFrac)))
                                }
                                if macFrac > 0.003 {
                                    Rectangle()
                                        .fill(Color.primary.opacity(colorScheme == .dark ? 0.48 : 0.42))
                                        .frame(width: max(2, w * CGFloat(macFrac)))
                                }
                                Spacer(minLength: 0)
                            }
                            .clipShape(Capsule())
                        }
                    }
                    .frame(height: 5.5)
                    .animation(HudMotion.bar, value: mlxFrac)
                    .animation(HudMotion.bar, value: macFrac)

                    // Zero-truncation memory breakdown
                    SmoothMorphLayout(activeTag: isDetailed ? "detailed" : "compact") {
                        if isDetailed {
                            VStack(alignment: .leading, spacing: 4) {
                                HStack(spacing: 0) {
                                    Text("MLX \(ByteFormatter.gbTenth(mlxBytes)) · OS \(ByteFormatter.gbTenth(macOSBytes)) · Free \(ByteFormatter.gbTenth(freeBytes))")
                                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                                        .foregroundStyle(HudInk.secondary(colorScheme))
                                    Spacer(minLength: 0)
                                }

                                HStack(spacing: 6) {
                                    Text("App \(ByteFormatter.gbShort(hw.appMemoryBytes)) · Wir \(ByteFormatter.gbShort(hw.wiredMemoryBytes)) · Cmp \(ByteFormatter.gbShort(hw.compressedMemoryBytes))")
                                        .font(.system(size: 11, design: .monospaced).monospacedDigit())
                                        .foregroundStyle(HudInk.muted(colorScheme))
                                    Spacer(minLength: 4)
                                    if hw.swapUsedBytes > 64 * 1_048_576 {
                                        Text("Swp \(ByteFormatter.gbTenth(hw.swapUsedBytes))")
                                            .font(.system(size: 11, weight: .medium, design: .monospaced).monospacedDigit())
                                            .foregroundStyle(HudInk.warning(colorScheme))
                                    }
                                }
                            }
                            .morphBranchTag("detailed")
                            .transition(.opacity)
                        } else {
                            HStack(spacing: 6) {
                                Text("MLX \(ByteFormatter.gbTenth(mlxBytes)) · OS \(ByteFormatter.gbTenth(macOSBytes)) · Free \(ByteFormatter.gbTenth(freeBytes))")
                                    .font(.system(size: 11, design: .monospaced).monospacedDigit())
                                    .foregroundStyle(HudInk.secondary(colorScheme))
                                Spacer(minLength: 4)
                                if hw.swapUsedBytes > 64 * 1_048_576 {
                                    Text("Swp \(ByteFormatter.gbTenth(hw.swapUsedBytes))")
                                        .font(.system(size: 11, weight: .medium, design: .monospaced).monospacedDigit())
                                        .foregroundStyle(HudInk.warning(colorScheme))
                                }
                            }
                            .morphBranchTag("compact")
                            .transition(.opacity)
                        }
                    }
                    .clipped()
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 12)
        }
        .hudTileSurface(in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .animation(HudMotion.tabSwitch, value: store.displayDensity)
    }

    private var fansRow: some View {
        VStack(alignment: .leading, spacing: 3.5) {
            HStack {
                Label("Fans", systemImage: "fanblades")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(HudInk.primary(colorScheme))
                Spacer()
                Text(store.fanStatus)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(HudInk.secondary(colorScheme))
            }
            if !store.fanDetail.isEmpty {
                Text(store.fanDetail)
                    .font(.system(size: 11).monospacedDigit())
                    .foregroundStyle(HudInk.muted(colorScheme))
            }
        }
        .help("MLX Spark requests 60% fan speed when two or more model instances are ready.")
    }

    private var footerBar: some View {
        let totalSheds = store.instances.reduce(0) { $0 + $1.memoryGuardSheds }
        return HStack(spacing: 6) {
            CompactSegmentedSwitch(selection: $store.displayDensity)

            if totalSheds > 0 {
                Text("\(totalSheds)s")
                    .font(.system(size: 11, weight: .medium, design: .monospaced).monospacedDigit())
                    .foregroundStyle(HudInk.warning(colorScheme))
                    .help("\(totalSheds) memory guard cache shed(s)")
            }

            Spacer(minLength: 4)

            FooterTextButton(
                title: "Pin",
                isActive: store.isPinned,
                help: store.isPinned ? "Unpin HUD (return to menu bar)" : "Pin HUD floating on screen (draggable)"
            ) {
                withAnimation(HudMotion.hover) {
                    store.isPinned.toggle()
                }
            }

            FooterTextButton(
                title: "Restart",
                help: "Restart primary local.inkling-mlx LaunchAgent (:18129)"
            ) {
                store.restartPrimary()
            }

            FooterTextButton(
                title: "Quit",
                help: "Quit MLX Spark"
            ) {
                NSApp.terminate(nil)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8.5)
        .background(Color.primary.opacity(colorScheme == .dark ? 0.06 : 0.04))
    }

    // MARK: - Formatting & Helpers

    private func toggleExpanded(_ port: Int) {
        withAnimation(HudMotion.expand) {
            if expandedPorts.contains(port) {
                expandedPorts.remove(port)
            } else {
                expandedPorts.insert(port)
            }
        }
    }

    private var shortChipName: String {
        store.hardware.chipName.replacingOccurrences(of: "Apple ", with: "")
    }

    private var gpuHeadlineStat: String {
        var parts = ["\(Int(store.hardware.gpuDevicePct.rounded()))%"]
        if let w = store.hardware.gpuPowerWatts {
            parts.append(String(format: w >= 10 ? "%.0fW" : "%.1fW", w))
        }
        if let mhz = store.hardware.gpuFreqMHz, mhz > 10 {
            if mhz >= 1000 {
                parts.append(String(format: "%.2fG", mhz / 1000.0))
            } else {
                parts.append(String(format: "%.0fM", mhz))
            }
        }
        return parts.joined(separator: " · ")
    }

    private var gpuDetailedSubline: String {
        let hw = store.hardware
        var parts = [
            "Rnd \(Int(hw.gpuRendererPct.rounded()))%",
            "Til \(Int(hw.gpuTilerPct.rounded()))%"
        ]
        if hw.gpuAllocBytes > 0 {
            parts.append("Alloc \(ByteFormatter.gbShort(hw.gpuAllocBytes))")
        }
        return parts.joined(separator: " · ")
    }

    private func singleMetaLine(_ inst: ModelInstanceSnapshot) -> String {
        if inst.state == .stopped { return "offline" }
        if inst.state == .generating {
            let streams = max(1, max(inst.activeRequests, inst.activeStreamIds))
            var parts = ["\(streams) stream\(streams == 1 ? "" : "s")"]
            if let m = inst.mode { parts.insert(m, at: 0) }
            if inst.liveAcceptLen > 0.1 {
                parts.append(String(format: "%.1f tok/rd", inst.liveAcceptLen))
            }
            return parts.joined(separator: " · ")
        }
        var parts: [String] = []
        if let m = inst.mode { parts.append(m) }
        if let p = inst.turboPrecision { parts.append(p) }
        if inst.effectiveMemoryBytes > 0 {
            parts.append(ByteFormatter.gbTenth(inst.effectiveMemoryBytes))
        }
        return parts.isEmpty ? "mlx-dspark" : parts.joined(separator: " · ")
    }

    private func multiMetaLine(_ inst: ModelInstanceSnapshot) -> String {
        if inst.state == .stopped { return "offline" }
        var parts: [String] = []
        if let m = inst.mode { parts.append(m) }
        if inst.state == .generating && inst.liveAcceptLen > 0.1 {
            parts.append(String(format: "%.1f tok/rd", inst.liveAcceptLen))
        } else if let p = inst.turboPrecision {
            parts.append(p)
        }
        if inst.effectiveMemoryBytes > 0 {
            parts.append(ByteFormatter.gbTenth(inst.effectiveMemoryBytes))
        }
        return parts.isEmpty ? "mlx-dspark" : parts.joined(separator: " · ")
    }

    private func loadingCaption(_ inst: ModelInstanceSnapshot) -> String {
        var text = inst.loadStatusText
        if let el = inst.loadProgress?.elapsedSec {
            text += String(format: " · %.1fs", el)
        }
        return text
    }

    private func compactEngineSummary(_ inst: ModelInstanceSnapshot) -> String {
        var parts: [String] = []
        if let dr = inst.drafterName {
            let short = dr.replacingOccurrences(of: "Inkling-2-Mini-", with: "")
            if let d = inst.maxDraft { parts.append("\(short) ×\(d)") }
            else { parts.append(short) }
        }
        if let ctx = inst.contextWindowShort {
            parts.append(ctx.replacingOccurrences(of: " ctx", with: ""))
        }
        if inst.megaMoe { parts.append("Mega-MoE") }
        return parts.isEmpty ? "mlx-dspark" : parts.joined(separator: " · ")
    }

    private func compactPeakCacheSummary(_ inst: ModelInstanceSnapshot) -> String {
        var parts: [String] = []
        if inst.mlxPeakBytes > 0 {
            parts.append("pk \(ByteFormatter.gbShort(inst.mlxPeakBytes))")
        }
        if inst.prefixCachedTokens > 0 {
            parts.append("\(ByteFormatter.tokensCompact(inst.prefixCachedTokens)) cache")
        }
        return parts.joined(separator: " · ")
    }

    @ViewBuilder
    private func rightMetric(_ inst: ModelInstanceSnapshot, preferAvgInDetailed: Bool) -> some View {
        switch inst.state {
        case .booting, .loading, .warmingUp:
            Text("\(Int((inst.effectiveLoadPercent * 100).rounded()))%")
                .font(.system(size: 12, weight: .semibold, design: .monospaced).monospacedDigit())
                .foregroundStyle(HudInk.warning(colorScheme))
                .contentTransition(.numericText())
        case .generating:
            Text(String(format: "%.1f t/s", inst.liveTps))
                .font(.system(size: 12, weight: .semibold, design: .monospaced).monospacedDigit())
                .foregroundStyle(HudInk.primary(colorScheme))
                .contentTransition(.numericText())
        case .prefilling:
            if let pf = inst.prefillProgress {
                Text("pf \(Int((pf.fraction * 100).rounded()))%")
                    .font(.system(size: 11, weight: .medium, design: .monospaced).monospacedDigit())
                    .foregroundStyle(HudInk.accent(colorScheme))
            } else {
                Text("Prefill")
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundStyle(HudInk.accent(colorScheme))
            }
        case .ready:
            let readyLabel: String = {
                if preferAvgInDetailed && inst.meanDecodeTps > 0 {
                    return String(format: "avg %.1f t/s", inst.meanDecodeTps)
                } else if store.instances.count == 1 {
                    return "0.0 t/s"
                } else {
                    return "Idle"
                }
            }()
            Text(readyLabel)
                .font(.system(size: 11, design: .monospaced).monospacedDigit())
                .foregroundStyle(HudInk.secondary(colorScheme))
        case .noModel:
            Text("Unloaded")
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(HudInk.muted(colorScheme))
        case .error:
            Text("Error")
                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                .foregroundStyle(HudInk.critical(colorScheme))
        case .stopped:
            Text("Stopped")
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(HudInk.muted(colorScheme))
        }
    }

    @ViewBuilder
    private func instanceActionIcons(_ inst: ModelInstanceSnapshot) -> some View {
        HStack(spacing: 2) {
            if inst.state == .stopped && inst.isPrimary {
                BorderlessIconButton(systemName: "play.fill", help: "Start local.inkling-mlx") {
                    store.startPrimary()
                }
            } else {
                if inst.state.isReadyLike {
                    let isVerifying = (store.verifyingPort == inst.port)
                    let isVerified = (store.verifiedPort == inst.port)
                    BorderlessIconButton(
                        systemName: isVerified ? "checkmark.seal.fill" : "checkmark.shield",
                        tint: isVerified
                            ? HudInk.ready(colorScheme)
                            : (isVerifying ? HudInk.accent(colorScheme) : nil),
                        help: isVerifying
                            ? "Running live verification prompt…"
                            : "Verify model health & live tok/s on :\(String(inst.port))"
                    ) {
                        store.verifyInstance(port: inst.port)
                    }
                }

                if !inst.state.isLoadingLike {
                    BorderlessIconButton(
                        systemName: "arrow.left.arrow.right",
                        tint: switcherPort == inst.port ? HudInk.primary(colorScheme) : nil,
                        help: "Switch or download a model on :\(String(inst.port))"
                    ) {
                        let opening = (switcherPort != inst.port)
                        if opening {
                            store.refreshModelCatalog(port: inst.port)
                        }
                        withAnimation(HudMotion.expand) {
                            snippetPort = nil
                            switcherPort = opening ? inst.port : nil
                        }
                    }

                    BorderlessIconButton(
                        systemName: store.copiedPort == inst.port ? "checkmark" : "doc.on.doc",
                        tint: store.copiedPort == inst.port
                            ? HudInk.ready(colorScheme)
                            : (snippetPort == inst.port ? HudInk.primary(colorScheme) : nil),
                        help: "Copy runnable \(store.snippetFormat.label) query for :\(String(inst.port)) and show examples"
                    ) {
                        store.copyQuerySnippet(port: inst.port, model: inst.modelName)
                        withAnimation(HudMotion.expand) {
                            switcherPort = nil
                            snippetPort = inst.port
                        }
                    }
                }

                BorderlessIconButton(systemName: "doc.text", help: "Open server log in Console") {
                    store.openLog(path: inst.logPath)
                }

                if inst.state == .noModel {
                    BorderlessIconButton(systemName: "arrow.down.circle", help: "Load \(store.loadTargetName(for: inst))") {
                        store.reloadInstance(port: inst.port)
                    }
                } else if inst.state.isReadyLike {
                    BorderlessIconButton(systemName: "eject", help: "Unload model (free RAM, keep port)") {
                        store.unloadInstance(port: inst.port)
                    }
                }

                if inst.isPrimary {
                    BorderlessIconButton(systemName: "arrow.clockwise", help: "Restart primary LaunchAgent (:18129)") {
                        store.restartPrimary()
                    }
                } else {
                    BorderlessIconButton(systemName: "xmark", help: "Stop parallel instance :\(String(inst.port))") {
                        store.stopParallelInstance(port: inst.port, pid: inst.pid)
                    }
                }
            }
        }
    }

    private func dotColor(_ state: InstanceState) -> Color {
        switch state {
        case .booting, .loading, .warmingUp: return HudInk.warning(colorScheme)
        case .generating, .prefilling: return HudInk.accent(colorScheme)
        case .ready: return HudInk.ready(colorScheme)
        case .noModel, .stopped: return HudInk.muted(colorScheme)
        case .error: return HudInk.critical(colorScheme)
        }
    }

    private func pressureColor(_ level: MemoryPressureLevel) -> Color {
        switch level {
        case .normal: return HudInk.secondary(colorScheme)
        case .warn: return HudInk.warning(colorScheme)
        case .critical: return HudInk.critical(colorScheme)
        case .unknown: return HudInk.muted(colorScheme)
        }
    }
}
