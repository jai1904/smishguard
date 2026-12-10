import Testing
import Foundation
@testable import SmishGuardCore

@Suite("Scorer parity with scikit-learn")
struct ParityTests {

    @Test("probabilities match sklearn across the whole corpus")
    func corpusParity() throws {
        guard let modelData = Fixtures.load("model.json"),
              let scoreData = Fixtures.load("parity_scores.json") else {
            print("SKIP: artifacts/ missing - run scripts/export_linear_model.py")
            return
        }
        let model = try LinearModel(data: modelData)
        let fixture = try JSONSerialization.jsonObject(with: scoreData) as! [String: Any]
        let texts = fixture["texts"] as! [String]
        let probs = fixture["probs"] as! [Double]

        var maxDelta = 0.0
        var labelDisagreements = 0
        var examples: [String] = []

        for (text, expected) in zip(texts, probs) {
            let got = model.predict(text).probability
            let delta = abs(got - expected)
            maxDelta = max(maxDelta, delta)
            if (got >= 0.5) != (expected >= 0.5) {
                labelDisagreements += 1
                if examples.count < 10 {
                    examples.append("  sklearn=\(expected) swift=\(got)  \(text.prefix(90))")
                }
            }
        }

        print("""
        parity over \(texts.count) rows:
          max |Δp|            \(maxDelta)
          label disagreements \(labelDisagreements)
        """)
        if !examples.isEmpty { print(examples.joined(separator: "\n")) }

        let report = examples.joined(separator: "\n")
        #expect(labelDisagreements == 0,
                "\(labelDisagreements) rows classified differently:\n\(report)")
        #expect(maxDelta < 1e-9, "max |Δp| = \(maxDelta), expected < 1e-9")
    }

    @Test("refuses to load an export it does not implement")
    func rejectsMismatch() throws {
        let bad = """
        {"format_version":1,"vectorizer_params":{"analyzer":"char","lowercase":true,
        "strip_accents":"unicode","norm":"l2","token_pattern":"(?u)\\\\b\\\\w\\\\w+\\\\b",
        "sublinear_tf":true,"ngram_min":1,"ngram_max":2},
        "vocabulary":{},"idf":[],"coef":[],"intercept":0.0}
        """.data(using: .utf8)!
        #expect(throws: ModelError.self) { _ = try LinearModel(data: bad) }
    }
}

@Suite("Loader rejects bad exports")
struct LoaderTests {
    private static let goodParams = """
    {"analyzer":"word","lowercase":true,"strip_accents":"unicode","norm":"l2",
    "token_pattern":"(?u)\\\\b\\\\w\\\\w+\\\\b","sublinear_tf":true,"ngram_min":1,"ngram_max":2}
    """

    @Test("missing ngram_max throws instead of silently scoring unigrams")
    func missingNgramMax() {
        let params = Self.goodParams.replacingOccurrences(of: #""ngram_max":2"#, with: #""x":2"#)
        let json = """
        {"format_version":1,"vectorizer_params":\(params),
        "vocabulary":{},"idf":[],"coef":[],"intercept":0.0}
        """.data(using: .utf8)!
        #expect(throws: ModelError.self) { _ = try LinearModel(data: json) }
    }

    @Test("malformed JSON throws rather than trapping")
    func malformed() {
        #expect(throws: (any Error).self) { _ = try LinearModel(data: Data("[1,2,3]".utf8)) }
    }

    @Test("vocabulary/coef length mismatch throws")
    func lengthMismatch() {
        let json = """
        {"format_version":1,"vectorizer_params":\(Self.goodParams),
        "vocabulary":{"a":0,"b":1},"idf":[1.0,1.0],"coef":[0.5],"intercept":0.0}
        """.data(using: .utf8)!
        #expect(throws: ModelError.self) { _ = try LinearModel(data: json) }
    }
}
