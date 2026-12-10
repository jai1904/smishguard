import Testing
import Foundation
@testable import SmishGuardCore

/// Locates the gitignored artifacts/ directory produced by
/// `scripts/export_linear_model.py`. Tests skip rather than fail when it is
/// absent, so a fresh clone can still build.
enum Fixtures {
    static var dir: URL? {
        var url = URL(fileURLWithPath: #filePath)
        for _ in 0..<6 {
            url = url.deletingLastPathComponent()
            let candidate = url.appendingPathComponent("artifacts")
            if FileManager.default.fileExists(atPath: candidate.path) { return candidate }
        }
        return nil
    }
    static func load(_ name: String) -> Data? {
        guard let d = dir else { return nil }
        return try? Data(contentsOf: d.appendingPathComponent(name))
    }
}

@Suite("Analyzer matches scikit-learn")
struct AnalyzerTests {

    @Test("single-character tokens are dropped")
    func dropsShortTokens() {
        #expect(Analyzer.tokenize(Analyzer.preprocess("ok lar joking wif u oni"))
                == ["ok", "lar", "joking", "wif", "oni"])
    }

    @Test("lowercase happens before accent stripping")
    func caseBeforeAccents() {
        #expect(Analyzer.tokenize(Analyzer.preprocess("CAFÉ NAÏVE")) == ["cafe", "naive"])
    }

    @Test("underscore is a word character")
    func underscoreIsWord() {
        #expect(Analyzer.tokenize(Analyzer.preprocess("under_score and snake_case"))
                == ["under_score", "and", "snake_case"])
    }

    @Test("astral-plane emoji are not word characters")
    func emojiDropped() {
        #expect(Analyzer.tokenize(Analyzer.preprocess("emoji 😀 💰 test")) == ["emoji", "test"])
    }

    @Test("single-scalar numerics are dropped for being length 1")
    func vulgarFractions() {
        #expect(Analyzer.tokenize(Analyzer.preprocess("half ½ and ⅕ fifth"))
                == ["half", "and", "fifth"])
    }

    @Test("ngrams are unigrams then bigrams in document order")
    func ngramOrder() {
        #expect(Analyzer.ngrams(["a", "b", "c"], min: 1, max: 2)
                == ["a", "b", "c", "a b", "b c"])
    }

    /// The load-bearing test: every fixture string compared against the output
    /// of scikit-learn's own `build_analyzer()`.
    @Test("full parity with sklearn build_analyzer() on edge cases")
    func fixtureParity() throws {
        guard let data = Fixtures.load("parity_tokens.json") else {
            print("SKIP: artifacts/parity_tokens.json missing - run scripts/export_linear_model.py")
            return
        }
        let expected = try JSONSerialization.jsonObject(with: data) as! [String: [String]]
        var failures: [String] = []
        for (input, want) in expected {
            let got = Analyzer.analyze(input, ngramMin: 1, ngramMax: 2)
            if got != want {
                failures.append("""
                  input:    \(input.debugDescription)
                  expected: \(want)
                  got:      \(got)
                """)
            }
        }
        let report = failures.joined(separator: "\n")
        #expect(failures.isEmpty, "\(failures.count) mismatches:\n\(report)")
    }
}
