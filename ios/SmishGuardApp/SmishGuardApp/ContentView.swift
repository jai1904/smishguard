//
//  ContentView.swift
//  SmishGuardApp
//
//  Created by Jai Padmakar Telang on 10/12/2026.
//

import Dispatch
import SwiftUI
import SmishGuardCore

/// Scores pasted text with the same `LinearModel` the Message Filter extension
/// uses. The extension cannot be exercised in the Simulator - it only fires for
/// real SMS from unknown senders - so this screen is the demonstrable path.
struct ContentView: View {
    @State private var message = ""
    @State private var model: LinearModel?
    @State private var loadError: String?
    @State private var prediction: LinearModel.Prediction?

    // Arm D parses 7,315 public-suffix rules and compiles 66 brand regexes on
    // top of a 2.07 MB JSON load. The extension is where that matters - it
    // gets a fresh, short-lived process - but it cannot be driven by hand, so
    // the numbers are read here and the extension logs its own.
    //
    // `coldScoreMS` scores a fixed synthetic link at launch rather than
    // trusting whatever the user does first. Both lazy tables are built on the
    // first host that gets parsed, and `UrlFeatureExtractor.features` returns
    // early when there is no link, so a first keystroke or a tap on "Benign
    // OTP" would report a cheap number and hide the cost in a later score.
    @State private var loadMS: Double?
    @State private var coldScoreMS: Double?
    @State private var firstScoreMS: Double?
    @State private var lastScoreMS: Double?

    // Memory, for the one open question that could actually block a
    // transformer: how much headroom the extension process has. The repo has
    // claimed since the first commit that the extension's limit is tighter
    // than the app's and has never measured either. These rows measure the
    // app's side; the extension logs the same fields from the same helper, so
    // the two LIMITS are comparable. The two footprints are not - this
    // process carries SwiftUI and the extension does not - so only the limits
    // should ever be quoted side by side.
    @State private var memBefore: MemoryFootprint?
    @State private var memAfterLoad: MemoryFootprint?
    @State private var memAfterCold: MemoryFootprint?

    /// Scoring used to be a computed property, which recomputed on every
    /// keystroke and could not record how long it took. It is now explicit, so
    /// the cost is both bounded and visible.
    private func score() {
        guard let model, !message.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { prediction = nil; return }
        let t = DispatchTime.now().uptimeNanoseconds
        prediction = model.predict(message, explain: true)
        let ms = Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6
        if firstScoreMS == nil { firstScoreMS = ms }
        lastScoreMS = ms
    }

    var body: some View {
        NavigationStack {
            Form {
                if let loadError {
                    Section {
                        Label(loadError, systemImage: "exclamationmark.triangle.fill")
                            .foregroundStyle(.red)
                    }
                }

                Section("Message") {
                    TextEditor(text: $message)
                        .onChange(of: message) { score() }
                        .frame(minHeight: 110)
                        .font(.body)
                        .overlay(alignment: .topLeading) {
                            if message.isEmpty {
                                Text("Paste an SMS…")
                                    .foregroundStyle(.secondary)
                                    .padding(.top, 8)
                                    .allowsHitTesting(false)
                            }
                        }
                }

                if let p = prediction {
                    Section("Verdict") {
                        VerdictRow(prediction: p)
                        ProbabilityBar(probability: p.probability, threshold: p.threshold)
                            .frame(height: 26)
                            .listRowSeparator(.hidden)
                    }

                    if !p.topContributions.isEmpty {
                        Section("Why") {
                            ForEach(p.topContributions, id: \.feature) { item in
                                HStack {
                                    Text(item.feature).font(.system(.body, design: .monospaced))
                                    Spacer()
                                    Text(String(format: "%+.3f", item.weight))
                                        .foregroundStyle(.secondary)
                                        .font(.system(.footnote, design: .monospaced))
                                }
                            }
                            Text(model?.usesURLFeatures == true
                                 ? "Highest-weighted features pushing the score up. A `url:` prefix is one of the 12 structural link features; the rest are text. Register words still rank high: the 2005–2012 UK corpus is 30% of the training text, and much of the 2025 corpus is a relabelled copy of it."
                                 : "Highest-weighted features pushing the score up. These are register words as often as scam words — this model was trained on 2005–2012 UK SMS spam only, and scores the link itself not at all.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                }

                Section("Try one") {
                    ForEach(Samples.all, id: \.text) { sample in
                        Button {
                            message = sample.text
                        } label: {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(sample.label).font(.subheadline.weight(.medium))
                                Text(sample.text).font(.caption).foregroundStyle(.secondary)
                                    .lineLimit(2)
                            }
                        }
                        .buttonStyle(.plain)
                    }
                }

                if let model {
                    Section {
                        LabeledContent("Features", value: "\(model.featureCount)")
                        // Derived from the file's `url_parser`, never written
                        // by hand: arm D and arm F are indistinguishable from
                        // the model otherwise - same format version, same 12
                        // feature names, same 34,148 tokens - so this row is
                        // the only on-device evidence of which one is loaded.
                        LabeledContent("Link features",
                                       value: model.usesURLFeatures
                                       ? "12 (\(model.armDescription))"
                                       : "none (text only)")
                        LabeledContent("Threshold",
                                       value: String(format: "%.2f", LinearModel.defaultThreshold))
                        LabeledContent("Runs", value: "fully on device")
                        if let loadMS {
                            LabeledContent("Model load",
                                           value: String(format: "%.0f ms", loadMS))
                        }
                        if let coldScoreMS {
                            LabeledContent("Cold score (with link)",
                                           value: String(format: "%.0f ms", coldScoreMS))
                        }
                        if let firstScoreMS {
                            LabeledContent("Your first score",
                                           value: String(format: "%.0f ms", firstScoreMS))
                        }
                        if let lastScoreMS {
                            LabeledContent("Latest score",
                                           value: String(format: "%.1f ms", lastScoreMS))
                        }
                        if let after = memAfterCold {
                            LabeledContent("Footprint now",
                                           value: String(format: "%.1f MB",
                                                         MemoryFootprint.mb(after.physFootprint)))
                            LabeledContent("Peak footprint",
                                           value: String(format: "%.1f MB",
                                                         MemoryFootprint.mb(after.peak)))
                            if let before = memBefore, let loaded = memAfterLoad {
                                // Signed, because the allocator can return
                                // pages between the two reads and a negative
                                // delta is a real reading, not an error.
                                let d = Int64(bitPattern: loaded.physFootprint)
                                    - Int64(bitPattern: before.physFootprint)
                                LabeledContent("Model costs",
                                               value: String(format: "%+.1f MB",
                                                             MemoryFootprint.mb(d)))
                            }
                            // The row this whole exercise exists for. Printed
                            // as "unknown" rather than guessed when the
                            // kernel reports no limit for this process.
                            LabeledContent("Process limit",
                                           value: after.limit.map {
                                               String(format: "%.0f MB", MemoryFootprint.mb($0))
                                           } ?? "not reported")
                            if let head = after.headroomFromPeak {
                                LabeledContent("Headroom from peak",
                                               value: String(format: "%.0f MB",
                                                             MemoryFootprint.mb(head)))
                            }
                        }
                    } footer: {
                        Text(model.usesURLFeatures
                             ? "No message text leaves this phone. The extension does not use network deferral. The cold score pays for parsing 7,315 public-suffix rules and compiling 66 brand regexes; both are lazy, so only a message containing a link pays it."
                             : "No message text leaves this phone. The extension does not use network deferral.")
                    }
                }
            }
            .navigationTitle("SmishGuard")
            .task { load() }
        }
    }

    private func load() {
        guard model == nil, loadError == nil else { return }
        guard let url = Bundle.main.url(forResource: "model", withExtension: "json") else {
            loadError = "model.json is not in the app bundle. Add artifacts/model.json to the SmishGuardApp target."
            return
        }
        // Read before the load, so the model's cost is a delta rather than a
        // figure that silently includes SwiftUI's own startup.
        memBefore = MemoryFootprint.current()
        let t = DispatchTime.now().uptimeNanoseconds
        do {
            let loaded = try LinearModel(contentsOf: url)
            loadMS = Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6
            memAfterLoad = MemoryFootprint.current()
            // A fixed string, not user text, scored once to pay for both lazy
            // tables and record what that costs.
            let cold = DispatchTime.now().uptimeNanoseconds
            _ = loaded.predict("verify at https://example-bank.id-check.com/a")
            coldScoreMS = Double(DispatchTime.now().uptimeNanoseconds - cold) / 1e6
            // After the cold score, because the suffix and brand tables are
            // lazy: a reading taken before it would miss both.
            memAfterCold = MemoryFootprint.current()
            model = loaded
        }
        catch { loadError = String(describing: error) }
    }
}

private struct VerdictRow: View {
    let prediction: LinearModel.Prediction
    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: prediction.isMalicious
                  ? "exclamationmark.shield.fill" : "checkmark.shield.fill")
                .font(.title)
                .foregroundStyle(prediction.isMalicious ? .red : .green)
            VStack(alignment: .leading) {
                Text(prediction.isMalicious ? "Filtered as Junk" : "Allowed")
                    .font(.headline)
                Text(String(format: "p(scam) = %.3f", prediction.probability))
                    .font(.system(.subheadline, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
        }
    }
}

/// Shows the score against the decision threshold, because on this corpus the
/// margins are thin and a bare verdict overstates the model's confidence.
private struct ProbabilityBar: View {
    let probability: Double
    let threshold: Double

    var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .leading) {
                Capsule().fill(.quaternary)
                Capsule()
                    .fill(probability >= threshold ? Color.red : Color.green)
                    .frame(width: max(4, geo.size.width * probability))
                Rectangle()
                    .fill(.primary)
                    .frame(width: 2)
                    .offset(x: geo.size.width * threshold)
                    .overlay(alignment: .top) {
                        Text("0.50").font(.system(size: 9, design: .monospaced))
                            .fixedSize().offset(y: -2)
                    }
            }
        }
    }
}

/// The labels used to quote probabilities - "clears the line by 0.003",
/// "scores 0.449". Those were arm A's numbers and the arm D deploy falsified
/// both on the same day, in a screen whose whole purpose is showing a real
/// score. Nothing checks a string, so the numbers are gone: tapping a sample
/// prints the live probability, which cannot go stale. Current values for all
/// ten probe messages, both arms, come from the "Australian threat-model
/// probe" suite in `swift test`.
private enum Samples {
    static let all: [(label: String, text: String)] = [
        ("Toll scam",
         "Linkt: You have an unpaid toll of $4.87. Avoid a $195 fine, pay now at linkt-au.pay-toll.com"),
        ("Parcel scam",
         "AusPost: Your parcel is on hold due to an unpaid shipping fee. Reschedule: auspost-redelivery.net/tr"),
        ("Benign OTP",
         "Your Commonwealth Bank NetCode is 442891. Never share this code."),
        ("Benign appointment",
         "Your appointment at Newtown Medical is confirmed for Tue 3:15pm. Reschedule: nmc.com.au/booking"),
        // The arm the phone runs exists for this one. The host carries no
        // `https://` and sits on `.co`, which `data._BARE_TLDS` omits because
        // two-letter TLDs collide with English after a missing space. Arm D
        // therefore extracts no host at all and reads all 12 structural
        // features as their benign zero, scoring it 0.215 - under the
        // threshold. Arm F parses the host and scores it 0.992. Verified on
        // device 2026-12-14; the same text on `.com` scores 0.997 either way.
        ("ATO scam, the .co bypass",
         "ATO: You have an outstanding infringement notice. Failure to pay may result in court action. ato-gov.pay-now.co"),
    ]
}

#Preview {
    ContentView()
}
