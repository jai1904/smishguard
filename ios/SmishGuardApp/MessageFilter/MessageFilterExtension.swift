//
//  MessageFilterExtension.swift
//  MessageFilter
//
//  Created by Jai Padmakar Telang on 10/12/2026.
//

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
    /// assumed negligible - unmeasured on device as of 2026-12-13.
    ///
    /// The verified-brand override (arm E) is NOT enabled: `predict` defaults
    /// to `.off` and nothing here asks for it. See `LinearModel
    /// .StructuralOverride` for why that is a decision and not an oversight.
    private static let model: LinearModel? = {
        guard let url = Bundle.main.url(forResource: "model", withExtension: "json") else {
            log.error("model.json missing from extension bundle")
            return nil
        }
        do { return try LinearModel(contentsOf: url) }
        catch { log.error("model load failed: \(String(describing: error))"); return nil }
    }()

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
        let response = ILMessageFilterQueryResponse()

        guard let body = queryRequest.messageBody, let model = Self.model else {
            // .none allows the message through. Failing open is correct: a
            // broken classifier must never silently swallow messages.
            response.action = .none
            completion(response)
            return
        }

        let prediction = model.predict(body, threshold: Self.junkThreshold)
        response.action = prediction.isMalicious ? .junk : .none

        // Log the score but never the message body.
        Self.log.info("""
        scored p=\(prediction.probability, format: .fixed(precision: 3)) \
        action=\(response.action == .junk ? "junk" : "none") \
        country=\(queryRequest.receiverISOCountryCode ?? "??", privacy: .public)
        """)

        completion(response)
    }
}
