import Testing
import Foundation
@testable import SmishGuardCore

@Suite("Arm D and arm F parity with scikit-learn")
struct UrlModelParityTests {

    /// What one arm's parity run found. Returned rather than asserted so the
    /// hybrid control below can demand that the same measurement FAIL.
    struct ParityResult {
        var maxDelta = 0.0
        var labelDisagreements = 0
        var vectorMismatches = 0
        var rows = 0
        var worst: [String] = []
    }

    /// Score every fixture row with `model` and compare against sklearn.
    ///
    /// The url vector is checked on the same rows that feed the probability,
    /// so a failure can be attributed to the features or to the scoring
    /// rather than to "somewhere" - and it is computed with the MODEL's
    /// parser, not the default, because that is the thing under test.
    static func runParity(_ model: LinearModel,
                          fixture: [String: Any]) -> ParityResult {
        let texts = fixture["texts"] as! [String]
        let probs = fixture["probs"] as! [Double]
        let vectors = fixture["url_vectors"] as! [[Double]]
        var r = ParityResult()
        r.rows = texts.count
        for (i, (text, expected)) in zip(texts, probs).enumerated() {
            let got = model.predict(text).probability
            let vec = UrlFeatureExtractor.features(
                text, anyTLD: model.urlParser.parsesAnyTLD).vector
            if vec != vectors[i] { r.vectorMismatches += 1 }
            let delta = abs(got - expected)
            if delta > r.maxDelta {
                r.maxDelta = delta
                r.worst = ["  Δ=\(delta) sklearn=\(expected) swift=\(got)  \(text.prefix(90))"]
            }
            if (got >= 0.5) != (expected >= 0.5) {
                r.labelDisagreements += 1
                if r.worst.count < 8 {
                    r.worst.append("  LABEL sklearn=\(expected) swift=\(got)  \(text.prefix(90))")
                }
            }
        }
        return r
    }

    static func report(_ arm: String, _ r: ParityResult) {
        print("""
        \(arm) parity over \(r.rows) rows:
          max |Δp|            \(r.maxDelta)
          label disagreements \(r.labelDisagreements)
          url vector mismatch \(r.vectorMismatches)
        """)
        if !r.worst.isEmpty { print(r.worst.joined(separator: "\n")) }
    }

    @Test(arguments: [
        ("arm D", "model_url.json", "parity_url_scores.json", UrlParser.bareTLDs),
        ("arm F", "model_url_any_tld.json", "parity_url_any_tld_scores.json", UrlParser.anyTLD),
    ])
    func armParity(arm: String, modelFile: String, scoreFile: String,
                   parser: UrlParser) throws {
        guard let modelData = Fixtures.load(modelFile),
              let scoreData = Fixtures.load(scoreFile) else {
            print("SKIP: artifacts/\(modelFile) missing - run scripts/export_url_model.py")
            return
        }
        let model = try LinearModel(data: modelData)
        #expect(model.usesURLFeatures, "\(modelFile) should carry the url block")
        // The export must declare its parser, and declare the right one. Arm
        // D's predates the field, so an absent value reads as `.bareTLDs`.
        #expect(model.urlParser == parser,
                "\(modelFile) declares \(model.urlParser.rawValue), expected \(parser.rawValue)")

        let fixture = try JSONSerialization.jsonObject(with: scoreData) as! [String: Any]
        #expect(fixture["url_feature_names"] as! [String] == UrlFeatures.names)
        let r = Self.runParity(model, fixture: fixture)
        Self.report(arm, r)

        #expect(r.vectorMismatches == 0)
        #expect(r.labelDisagreements == 0)
        // Same bar the text-only port is held to.
        #expect(r.maxDelta < 1e-9, "max |Δp| \(r.maxDelta) is too large for a port")
    }

    /// Prove the test above can catch the failure it exists for.
    ///
    /// Arm D and arm F are indistinguishable from the model file alone: same
    /// format version, same 12 feature names, same 34,148-token vocabulary.
    /// The only thing separating them is `url_parser`. So take arm F's real
    /// export, flip that one field to `bare_tlds`, and score it against arm
    /// F's own expected probabilities - which is precisely the hybrid a file
    /// swap would have produced before the field existed. Feature-vector
    /// parity cannot see this; only score parity can, and a test that cannot
    /// fail is not evidence.
    @Test("a mismatched url_parser is caught, not absorbed")
    func hybridArmIsDetected() throws {
        guard let modelData = Fixtures.load("model_url_any_tld.json"),
              let scoreData = Fixtures.load("parity_url_any_tld_scores.json") else {
            print("SKIP: artifacts/model_url_any_tld.json missing")
            return
        }
        var raw = try JSONSerialization.jsonObject(with: modelData) as! [String: Any]
        raw["url_parser"] = UrlParser.bareTLDs.rawValue
        let hybrid = try LinearModel(
            data: JSONSerialization.data(withJSONObject: raw))
        #expect(hybrid.urlParser == .bareTLDs)
        #expect(hybrid.armDescription == "arm D",
                "the UI label follows the file, so it would mislabel this too")

        let fixture = try JSONSerialization.jsonObject(with: scoreData) as! [String: Any]
        let r = Self.runParity(hybrid, fixture: fixture)
        Self.report("HYBRID (arm F weights, arm D parser)", r)

        // Both failures, stated separately: the probabilities move, and the
        // vectors stop matching. Either alone would be enough to fail the
        // real test; the point is that the real test is not vacuous.
        #expect(r.maxDelta > 1e-3,
                "scoring arm F's weights with arm D's parser changed nothing, so the parity test above proves nothing either")
        #expect(r.vectorMismatches > 0)
        #expect(r.labelDisagreements > 0,
                "the mismatch should flip verdicts, not just nudge probabilities")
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
