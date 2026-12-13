import Testing
import Foundation
@testable import SmishGuardCore

@Suite("Arm D parity with scikit-learn")
struct UrlModelParityTests {

    @Test("arm D probabilities match sklearn, text block plus url block")
    func armDParity() throws {
        guard let modelData = Fixtures.load("model_url.json"),
              let scoreData = Fixtures.load("parity_url_scores.json") else {
            print("SKIP: artifacts/model_url.json missing - run scripts/export_url_model.py")
            return
        }
        let model = try LinearModel(data: modelData)
        #expect(model.usesURLFeatures, "model_url.json should carry the url block")

        let fixture = try JSONSerialization.jsonObject(with: scoreData) as! [String: Any]
        let texts = fixture["texts"] as! [String]
        let probs = fixture["probs"] as! [Double]
        let vectors = fixture["url_vectors"] as! [[Double]]
        #expect(fixture["url_feature_names"] as! [String] == UrlFeatures.names)

        var maxDelta = 0.0
        var labelDisagreements = 0
        var vectorMismatches = 0
        var worst: [String] = []

        for (i, (text, expected)) in zip(texts, probs).enumerated() {
            // The url vector is checked here too, on the same rows that feed
            // the probability, so a parity failure can be attributed to the
            // features or to the scoring rather than to "somewhere".
            if UrlFeatureExtractor.features(text).vector != vectors[i] {
                vectorMismatches += 1
            }
            let got = model.predict(text).probability
            let delta = abs(got - expected)
            if delta > maxDelta {
                maxDelta = delta
                worst = ["  Δ=\(delta) sklearn=\(expected) swift=\(got)  \(text.prefix(90))"]
            }
            if (got >= 0.5) != (expected >= 0.5) {
                labelDisagreements += 1
                if worst.count < 8 {
                    worst.append("  LABEL sklearn=\(expected) swift=\(got)  \(text.prefix(90))")
                }
            }
        }

        print("""
        arm D parity over \(texts.count) rows:
          max |Δp|            \(maxDelta)
          label disagreements \(labelDisagreements)
          url vector mismatch \(vectorMismatches)
        """)
        if !worst.isEmpty { print(worst.joined(separator: "\n")) }

        #expect(vectorMismatches == 0)
        #expect(labelDisagreements == 0)
        // Same bar the text-only port is held to.
        #expect(maxDelta < 1e-9, "max |Δp| \(maxDelta) is too large for a port")
    }

    @Test("arm E - the override - matches Python's StructuralOverride")
    func armEParity() throws {
        guard let modelData = Fixtures.load("model_url.json"),
              let scoreData = Fixtures.load("parity_url_scores.json") else {
            print("SKIP: artifacts/model_url.json missing - run scripts/export_url_model.py")
            return
        }
        let model = try LinearModel(data: modelData)
        let fixture = try JSONSerialization.jsonObject(with: scoreData) as! [String: Any]
        let texts = fixture["texts"] as! [String]
        guard let wanted = fixture["probs_override"] as? [Double] else {
            print("SKIP: fixture has no probs_override - re-run scripts/export_url_model.py")
            return
        }

        var maxDelta = 0.0
        var disagreements = 0
        var clearedSwift = 0, clearedPython = 0
        var examples: [String] = []

        for (text, expected) in zip(texts, wanted) {
            let p = model.predict(text, override: .clearStrictlyVerified)
            maxDelta = max(maxDelta, abs(p.probability - expected))
            if expected == 0.0 { clearedPython += 1 }
            if p.clearedByOverride { clearedSwift += 1 }
            // `clearedByOverride` and a zero probability have to agree, or the
            // flag is reporting something other than what happened.
            if (p.probability == 0.0) != (expected == 0.0) {
                disagreements += 1
                if examples.count < 8 {
                    examples.append("  python=\(expected) swift=\(p.probability) \(text.prefix(80))")
                }
            }
        }

        print("""
        arm E parity over \(texts.count) rows:
          max |Δp|             \(maxDelta)
          cleared, python      \(clearedPython)
          cleared, swift       \(clearedSwift)
          clearing disagreements \(disagreements)
        """)
        if !examples.isEmpty { print(examples.joined(separator: "\n")) }

        #expect(disagreements == 0)
        #expect(clearedSwift == clearedPython)
        #expect(maxDelta < 1e-9)
        // Without this the suite would pass on a fixture that never exercises
        // the override, which is what the corpus alone produces: strict
        // verification clears 0 of the 3,329 real campaigns.
        #expect(clearedPython > 0, "fixture exercises no override path")
    }

    @Test("the override never condemns, only clears")
    func overrideIsOneDirectional() throws {
        guard let data = Fixtures.load("model_url.json") else { return }
        let model = try LinearModel(data: data)
        let samples = [
            "CommBank: verify now https://commbank.com.au@evil.ru/login",
            "ANZ: confirm at https://anz.com.au.verify42.ga/login",
            "AusPost: your parcel is ready. Track at https://auspost.com.au/track",
            "running 10 mins late, see you there",
        ]
        for s in samples {
            let off = model.predict(s, override: .off).probability
            let on = model.predict(s, override: .clearStrictlyVerified).probability
            #expect(on <= off,
                    "the override raised a score, which it must never do: \(s)")
        }
    }

    @Test("a format_version 2 export is refused by a loader that ignores the url block")
    func urlBlockIsNotOptional() throws {
        // The failure this guards against: loading arm D and scoring only its
        // text half. Every probability would be plausible and every one wrong,
        // because the text coefficients were fitted alongside the url block.
        guard let data = Fixtures.load("model_url.json") else { return }
        var raw = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        raw.removeValue(forKey: "url_coef")
        let stripped = try JSONSerialization.data(withJSONObject: raw)
        #expect(throws: ModelError.self) { _ = try LinearModel(data: stripped) }

        // ...and a reordered url block must be refused, not silently applied
        // with each weight on the wrong feature.
        var reordered = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        // Array(...), not `.reversed()`: a ReversedCollection is not a
        // Foundation type and JSONSerialization aborts the process on it.
        reordered["url_feature_names"] = Array(UrlFeatures.names.reversed())
        let swapped = try JSONSerialization.data(withJSONObject: reordered)
        #expect(throws: ModelError.self) { _ = try LinearModel(data: swapped) }
    }

    @Test("the text-only artifact still loads and reports no url block")
    func textOnlyModelUnaffected() throws {
        guard let data = Fixtures.load("model.json") else { return }
        let model = try LinearModel(data: data)
        #expect(!model.usesURLFeatures,
                "the shipped text-only artifact must not claim url features")
    }
}
