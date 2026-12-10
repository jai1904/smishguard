//
//  ContentView.swift
//  SmishGuardApp
//
//  Created by Jai Padmakar Telang on 10/12/2026.
//

import SwiftUI
import SmishGuardCore

/// Scores pasted text with the same `LinearModel` the Message Filter extension
/// uses. The extension cannot be exercised in the Simulator - it only fires for
/// real SMS from unknown senders - so this screen is the demonstrable path.
struct ContentView: View {
    @State private var message = ""
    @State private var model: LinearModel?
    @State private var loadError: String?

    private var prediction: LinearModel.Prediction? {
        guard let model, !message.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { return nil }
        return model.predict(message, explain: true)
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
                            Text("Highest-weighted features pushing the score up. These are register words as often as scam words — the model was trained on 2005–2012 UK SMS spam.")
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
                        LabeledContent("Threshold",
                                       value: String(format: "%.2f", LinearModel.defaultThreshold))
                        LabeledContent("Runs", value: "fully on device")
                    } footer: {
                        Text("No message text leaves this phone. The extension does not use network deferral.")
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
        do { model = try LinearModel(contentsOf: url) }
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

private enum Samples {
    static let all: [(label: String, text: String)] = [
        ("Toll scam (clears the line by 0.003)",
         "Linkt: You have an unpaid toll of $4.87. Avoid a $195 fine, pay now at linkt-au.pay-toll.com"),
        ("Parcel scam",
         "AusPost: Your parcel is on hold due to an unpaid shipping fee. Reschedule: auspost-redelivery.net/tr"),
        ("Benign OTP",
         "Your Commonwealth Bank NetCode is 442891. Never share this code."),
        ("Benign appointment (scores 0.449)",
         "Your appointment at Newtown Medical is confirmed for Tue 3:15pm. Reschedule: nmc.com.au/booking"),
    ]
}

#Preview {
    ContentView()
}
