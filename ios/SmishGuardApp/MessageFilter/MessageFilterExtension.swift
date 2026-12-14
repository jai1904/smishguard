//
//  MessageFilterExtension.swift
//  MessageFilter
//
//  Created by Jai Padmakar Telang on 10/12/2026.
//

import Dispatch
import Foundation
import IdentityLookup
import SmishGuardCore
import os

/// Message Filter extension. Scores unknown-sender SMS entirely on device.
///
/// API verified against the iOS 27.2 SDK headers:
///   ILMessageFilterExtension                     (iOS 11+)
///   ILMessageFilterQueryHandling                 (iOS 11+, completion-block)
///   ILMessageFilterQueryRequest.sender/.messageBody/.receiverISOCountryCode (iOS 16+)
///   ILMessageFilterQueryResponse.action/.subAction                         (iOS 16+)
///
/// Deliberately offline. `context.deferQueryRequestToNetwork` exists, but
/// using it would send message text to a server and destroy the privacy claim
/// this project is built on. Everything here runs locally.
final class MessageFilterExtension: ILMessageFilterExtension {

    private static let log = Logger(subsystem: "com.smishguard.filter", category: "classify")

    /// Loaded once per extension process. The extension is short-lived and
    /// memory-constrained, so a 2.1 MB JSON model matters: a 45 MB Core ML
    /// transformer would be far riskier here. It was 1.4 MB while the bundle
    /// held the text-only arm; arm D's vocabulary is larger because it trains
    /// on the modern malicious and real benign corpora too.
    ///
    /// Arm D also brings the structural URL features, which means the first
    /// call parses 7,315 public-suffix rules and compiles 66 brand regexes.
    /// That cost is paid once per process, and the extension gets a fresh
    /// process often, so it belongs in the latency budget rather than being
    /// assumed negligible. Measured on device 2026-12-14, in the APP target
    /// on a physical iPhone: 44 ms to load the model, 7 ms for the first
    /// score with a link, which is both lazy tables and the dot product. An
    /// Xcode Run build is Debug unless the scheme says otherwise, so treat
    /// those as upper bounds. Steady state after that is 1.8-2 ms a message,
    /// so the lazy tables are paid once and the per-message cost is the dot
    /// product, as intended.
    ///
    /// Arm F, the same day, on the same device: 43 ms load and 6 ms cold
    /// score. The concern was that arm F reaches the suffix list for every
    /// dotted token - `$4.87`, `e.g.`, `1.2.3` - where arm D rejected them on
    /// a TLD list first, and at the first call that costs nothing measurable.
    ///
    /// Steady state, seven taps on the SAME toll-scam message arm D's 1.8-2 ms
    /// came from: 0.8, 1.6, 2.0, 2.1, 1.9, 2.0, 1.4 ms. Median 1.9, min 0.8,
    /// **2.6x spread on byte-identical input**. The clock is not the cause -
    /// `DispatchTime` is nanosecond resolution and brackets only the predict
    /// call - so the work itself varies, with core scheduling, clock ramping
    /// and a Debug build the likely causes in that order. The app's figure is
    /// an upper bound twice over: Debug, and `explain: true`, which this
    /// extension does not pass.
    ///
    /// So the conclusion is a non-difference, not a number: arm F's steady
    /// state is indistinguishable from arm D's, both inside 1-2 ms, and the
    /// suffix-list concern is answered by finding no detectable cost. Arm D's
    /// "1.8-2 ms" was itself two samples of this same distribution and should
    /// never have been quoted as a point. A min-of-50 harness would settle it
    /// and is deliberately not built - it would measure this app's overhead,
    /// not the detector. This extension logs its own equivalents and
    /// they have NOT been read yet - a different process, with a tighter
    /// memory limit, so the app's 51 ms is an indication and not this
    /// target's number.
    ///
    /// MEMORY, app target, physical iPhone, 2026-12-14, Debug build, n=1
    /// process: footprint 25.4 MB, peak 25.4 MB, **model +11.3 MB**, limit
    /// 3072 MB, headroom 3047 MB.
    ///
    /// Three things follow, and the second is the one that matters.
    ///
    /// 1. The limit IS readable on iOS 27.2 via `task_info`, so the method
    ///    works. 3072 MB is exactly 3 x 1024, a device-class app jetsam
    ///    limit.
    ///
    /// 2. **The 2.07 MB JSON occupies 11.3 MB resident - 5.5x its file
    ///    size.** Every memory argument in this repo, including the comment
    ///    above, has quoted the file size as though it were the cost. It is
    ///    not: the vocabulary parses into a 34,148-entry Swift dictionary
    ///    with per-String heap allocations, which no file size predicts.
    ///    Note this multiplier does NOT transfer to the transformer. Core ML
    ///    memory-maps fp16 weights instead of parsing them into dictionaries,
    ///    so 45.2 MB on disk will not become 250 MB resident - the direction
    ///    and size of ITS expansion are unmeasured and must be measured, not
    ///    scaled from this number.
    ///
    /// 3. Footprint equals peak to the decimal, so nothing allocated during
    ///    the load has been returned. The 11.3 MB is therefore an upper bound
    ///    that may still include JSON parse intermediates, not a settled
    ///    steady state.
    ///
    /// What this does NOT answer: the extension's own limit, which is the
    /// whole question. At 3072 MB the app target is useless as a proxy - a
    /// 45 MB model fits it 60 times over - so "tighter than the app" remains
    /// measured on one side only. The `mem` lines below report the same
    /// fields from the same helper for this process, and need the system to
    /// hand this extension a real message.
    ///
    /// The verified-brand override (arm E) is NOT enabled: `predict` defaults
    /// to `.off` and nothing here asks for it. See `LinearModel
    /// .StructuralOverride` for why that is a decision and not an oversight.
    private static let model: LinearModel? = {
        guard let url = Bundle.main.url(forResource: "model", withExtension: "json") else {
            log.error("model.json missing from extension bundle")
            return nil
        }
        let memBefore = MemoryFootprint.current()
        let t0 = DispatchTime.now().uptimeNanoseconds
        do {
            let model = try LinearModel(contentsOf: url)
            let ms = msSince(t0)
            let memAfter = MemoryFootprint.current()
            // Signed delta: the allocator can hand pages back between the two
            // reads, so a negative value is a real reading and not an error.
            let delta: String = {
                guard let b = memBefore, let a = memAfter else { return "unreadable" }
                let d = Int64(bitPattern: a.physFootprint) - Int64(bitPattern: b.physFootprint)
                return String(format: "%+.2fMB", MemoryFootprint.mb(d))
            }()
            log.notice("""
            model loaded in \(ms, format: .fixed(precision: 1), privacy: .public) ms \
            features=\(model.featureCount, privacy: .public) \
            url_block=\(model.usesURLFeatures, privacy: .public) \
            arm=\(model.armDescription, privacy: .public) \
            mem_delta=\(delta, privacy: .public) \
            mem_after=[\(memAfter?.logLine ?? "unreadable", privacy: .public)]
            """)
            return model
        }
        catch { log.error("model load failed: \(String(describing: error))"); return nil }
    }()

    /// Timing, because the first-call cost was asserted and never measured.
    /// An extension process is short-lived enough that "once per process" is
    /// not the same as "once".
    ///
    /// `call=1` is NOT reliably the cold number. The 2.07 MB JSON load is
    /// paid on the first query, but the 7,315 public-suffix rules and 66
    /// brand regexes are built lazily on the first host that gets parsed, and
    /// `UrlFeatureExtractor.features` returns before touching either when the
    /// message has no link. A first message without a URL therefore reports a
    /// cheap `call=1` and leaves the real cost for whichever later message
    /// carries one. The app's "Cold score (with link)" row scores a fixed
    /// synthetic link at launch and is the number to trust.
    ///
    /// Durations and counts only. The message body, and any host taken out of
    /// it, are never logged: the unified log is a persistent store, and the
    /// privacy claim this project makes is that scored text is never written
    /// to one. `action` is annotated `.public` because os_log redacts
    /// interpolated strings by default and it would otherwise print
    /// `<private>`; it is one of two fixed literals.
    ///
    /// These are `.notice`, not `.info`, and that is a measurement decision
    /// rather than a style one. An `.info` line never reaches disk: it lives
    /// in a ring buffer, so reading it requires something to be watching at
    /// the instant the message arrives. This extension cannot be driven by
    /// hand - iOS invokes it when an SMS from an unknown sender happens to
    /// land - so an `.info` line is a number that is only readable by luck.
    /// `.notice` is persisted, which makes these retrievable afterwards. The
    /// first attempt to measure this extension failed on exactly that point.
    ///
    /// What persisting them discloses, since the privacy claim is the reason
    /// to think about it at all: a probability, an action, a two-letter
    /// country code, two durations and some byte totals. No message text, no
    /// host, nothing from which text could be reconstructed. The claim this
    /// project makes is that scored TEXT never reaches a persistent store,
    /// and that is unaffected.
    ///
    /// Reading them from a physical iPhone, two routes:
    ///   - live: Console.app (/System/Applications/Utilities), pick the phone
    ///     in the sidebar, filter the subsystem to com.smishguard.filter.
    ///     Info Messages no longer need enabling now these are `.notice`.
    ///   - after the fact: `sudo log collect --device-udid <udid> --last 1h
    ///     --output phone.logarchive`, then `log show phone.logarchive
    ///     --predicate 'subsystem == "com.smishguard.filter"'`. Needs root;
    ///     without it the collect fails with "Must be root to collect logs
    ///     from attached device".
    ///
    /// `log stream` on the Mac shows the Mac's log, not the phone's.
    private static func msSince(_ start: UInt64) -> Double {
        Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
    }

    private static let callLock = NSLock()
    nonisolated(unsafe) private static var callCount = 0

/// The decision threshold lives in SmishGuardCore so the shipped number is
    /// the measured one. See reports/threshold.md: raising it above 0.5 buys no
    /// precision on cross-corpus transfer (already 0 ham false positives at
    /// 0.5) while cutting recall from 0.708 to 0.549.
    private static let junkThreshold = LinearModel.defaultThreshold
}

// MARK: - Capabilities

extension MessageFilterExtension: ILMessageFilterCapabilitiesQueryHandling {

    /// Declares which Transactional/Promotional SUB-categories this filter can
    /// produce. We deliberately declare none.
    ///
    /// `ILMessageFilterCapabilitiesQueryResponse` carries only
    /// `transactionalSubActions` and `promotionalSubActions`. This filter
    /// answers `.junk` or `.none`, which are top-level actions and not
    /// sub-actions, so an empty response is the accurate answer rather than a
    /// stub. Sorting scams into "Offers" or "Finance" would be claiming a
    /// taxonomy the model was never trained to produce.
    func handle(
        _ capabilitiesQueryRequest: ILMessageFilterCapabilitiesQueryRequest,
        context: ILMessageFilterExtensionContext,
        completion: @escaping (ILMessageFilterCapabilitiesQueryResponse) -> Void
    ) {
        completion(ILMessageFilterCapabilitiesQueryResponse())
    }
}

// MARK: - Classification

extension MessageFilterExtension: ILMessageFilterQueryHandling {

    // NB: the Objective-C selector is handleQueryRequest:context:completion:,
    // but IdentityLookup.apinotes renames it for Swift. Using the ObjC spelling
    // compiles as a plain method and silently never gets called.
    func handle(
        _ queryRequest: ILMessageFilterQueryRequest,
        context: ILMessageFilterExtensionContext,
        completion: @escaping (ILMessageFilterQueryResponse) -> Void
    ) {
        // Before the guard: `Self.model` is lazy, so the JSON load is paid
        // inside whichever query arrives first and belongs in that query's
        // wall time.
        // Read BEFORE `t0`, deliberately. This is the memory floor for the
        // process, and on a fresh one it is taken before the lazy
        // `Self.model` load in the guard below. Putting it ahead of the clock
        // keeps `handle_ms` meaning exactly what it meant when the numbers
        // already in this file were recorded; a snapshot inside the timed
        // region would silently inflate it.
        let memEntry = MemoryFootprint.current()

        let t0 = DispatchTime.now().uptimeNanoseconds
        let response = ILMessageFilterQueryResponse()

        guard let body = queryRequest.messageBody, let model = Self.model else {
            // .none allows the message through. Failing open is correct: a
            // broken classifier must never silently swallow messages.
            response.action = .none
            completion(response)
            return
        }

        let t = DispatchTime.now().uptimeNanoseconds
        let prediction = model.predict(body, threshold: Self.junkThreshold)
        let scoreMS = Self.msSince(t)
        response.action = prediction.isMalicious ? .junk : .none

        Self.callLock.lock()
        Self.callCount += 1
        let call = Self.callCount
        Self.callLock.unlock()

        // Computed before the memory reads so the cost of those reads is not
        // charged to it.
        let handleMS = Self.msSince(t0)
        let memAfter = MemoryFootprint.current()

        // Log the score but never the message body.
        Self.log.notice("""
        scored p=\(prediction.probability, format: .fixed(precision: 3)) \
        action=\(response.action == .junk ? "junk" : "none", privacy: .public) \
        country=\(queryRequest.receiverISOCountryCode ?? "??", privacy: .public) \
        call=\(call, privacy: .public) \
        score_ms=\(scoreMS, format: .fixed(precision: 1), privacy: .public) \
        handle_ms=\(handleMS, format: .fixed(precision: 1), privacy: .public)
        """)

        // Memory on its own line, so a grep for `mem` gets only these and the
        // score line keeps the shape the recorded numbers were read from.
        // `entry` is the floor before this handler allocated anything; on
        // call=1 the difference between the two spans the whole model load.
        // Counts and byte totals only - nothing here is derived from the body.
        Self.log.notice("""
        mem call=\(call, privacy: .public) \
        entry=[\(memEntry?.logLine ?? "unreadable", privacy: .public)] \
        after=[\(memAfter?.logLine ?? "unreadable", privacy: .public)]
        """)

        completion(response)
    }
}
