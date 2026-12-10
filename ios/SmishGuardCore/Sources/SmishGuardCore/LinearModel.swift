import Foundation

public enum ModelError: Error, CustomStringConvertible {
    case malformedJSON
    case missingField(String)
    case unsupportedFormat(Int)
    /// The export was produced by a configuration this Swift code does not
    /// implement. Scoring anyway would silently produce wrong answers.
    case parameterMismatch(String, expected: String, got: String)

    public var description: String {
        switch self {
        case .malformedJSON:
            return "model.json is not a JSON object"
        case .missingField(let f):
            return "model.json is missing required field '\(f)'"
        case .unsupportedFormat(let v):
            return "model.json format_version \(v) is not supported"
        case .parameterMismatch(let name, let expected, let got):
            return """
            model.json was exported with \(name)=\(got), but SmishGuardCore \
            implements \(name)=\(expected). Refusing to score: the result \
            would be wrong rather than merely different.
            """
        }
    }
}

/// TF-IDF + logistic regression scorer matching the exported scikit-learn model.
public struct LinearModel: Sendable {

    /// The single decision threshold, shared by `Prediction.isMalicious`, the
    /// Message Filter extension and the test probes. Defined once so the number
    /// quoted in a report is always the number that ships.
    ///
    /// 0.5 is the measured operating point (`reports/threshold.md`). Raising it
    /// is tempting for a filter that hides messages, but the data does not
    /// support it: on cross-corpus transfer there are already **0 ham false
    /// positives out of 109 at 0.5**, so a higher threshold buys no precision
    /// and costs a great deal of recall (0.708 -> 0.549 at 0.70). In-distribution
    /// it trades 6 fewer ham false positives for 37 more missed scams.
    public static let defaultThreshold = 0.50

    public struct Prediction: Sendable {
        public let probability: Double
        public let threshold: Double
        /// Scored against `threshold`, not a hardcoded 0.5.
        public var isMalicious: Bool { probability >= threshold }
        /// Features that pushed the score up, largest contribution first.
        public let topContributions: [(feature: String, weight: Double)]
    }

    private let vocabulary: [String: Int]
    private let inverseVocabulary: [Int: String]
    private let idf: [Double]
    private let coef: [Double]
    private let intercept: Double
    private let ngramMin: Int
    private let ngramMax: Int
    private let sublinearTF: Bool

    public let featureCount: Int

    // MARK: - Loading

    public init(contentsOf url: URL) throws {
        try self.init(data: Data(contentsOf: url))
    }

    /// Throws on anything unexpected. Never force-unwraps: the extension's
    /// fail-open path depends on getting an error rather than a crash.
    public init(data: Data) throws {
        guard let raw = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw ModelError.malformedJSON
        }

        func required<T>(_ key: String, in dict: [String: Any]) throws -> T {
            guard let v = dict[key] as? T else { throw ModelError.missingField(key) }
            return v
        }

        let version: Int = try required("format_version", in: raw)
        guard version == 1 else { throw ModelError.unsupportedFormat(version) }

        // Refuse to run against an export we do not implement. A silent
        // mismatch here is the likeliest source of a model that "works" on
        // device while scoring differently from the one that was evaluated.
        let p: [String: Any] = try required("vectorizer_params", in: raw)
        // JSONSerialization decodes booleans as NSNumber, so comparing via
        // String(describing:) would render `true` as "1". Check by type.
        func checkString(_ name: String, _ expected: String) throws {
            guard let got = p[name] as? String else {
                throw ModelError.missingField("vectorizer_params.\(name)")
            }
            guard got == expected else {
                throw ModelError.parameterMismatch(name, expected: expected, got: got)
            }
        }
        func checkBool(_ name: String, _ expected: Bool) throws {
            guard let got = p[name] as? Bool else {
                throw ModelError.missingField("vectorizer_params.\(name)")
            }
            guard got == expected else {
                throw ModelError.parameterMismatch(
                    name, expected: String(expected), got: String(got))
            }
        }
        try checkString("analyzer", "word")
        try checkBool("lowercase", true)
        try checkString("strip_accents", "unicode")
        try checkString("norm", "l2")
        try checkString("token_pattern", #"(?u)\b\w\w+\b"#)

        // Required, not defaulted: a missing ngram_max would silently score
        // unigrams only and quietly disagree with the trained model.
        self.sublinearTF = try required("sublinear_tf", in: p)
        self.ngramMin = try required("ngram_min", in: p)
        self.ngramMax = try required("ngram_max", in: p)

        self.vocabulary = try required("vocabulary", in: raw)
        self.idf = try required("idf", in: raw)
        self.coef = try required("coef", in: raw)
        self.intercept = try required("intercept", in: raw)

        guard idf.count == vocabulary.count, coef.count == vocabulary.count else {
            throw ModelError.missingField("idf/coef length must equal vocabulary size")
        }

        // Built once at load, not rebuilt on every explained prediction.
        var inverse = [Int: String](minimumCapacity: vocabulary.count)
        for (token, idx) in vocabulary { inverse[idx] = token }
        self.inverseVocabulary = inverse
        self.featureCount = vocabulary.count
    }

    // MARK: - Scoring

    /// Mirrors sklearn: count -> sublinear tf -> * idf -> L2 normalise -> dot(coef) + intercept.
    public func predict(
        _ text: String,
        threshold: Double = LinearModel.defaultThreshold,
        explain: Bool = false
    ) -> Prediction {
        let features = Analyzer.analyze(text, ngramMin: ngramMin, ngramMax: ngramMax)

        var counts: [Int: Double] = [:]
        for f in features {
            if let idx = vocabulary[f] { counts[idx, default: 0] += 1 }
        }

        var weights: [Int: Double] = [:]
        var sumSquares = 0.0
        for (idx, count) in counts {
            let tf = sublinearTF ? (1.0 + log(count)) : count
            let w = tf * idf[idx]
            weights[idx] = w
            sumSquares += w * w
        }
        let norm = sumSquares > 0 ? sqrt(sumSquares) : 1.0

        var score = intercept
        var contributions: [(String, Double)] = []
        for (idx, w) in weights {
            let contribution = (w / norm) * coef[idx]
            score += contribution
            if explain { contributions.append((inverseVocabulary[idx] ?? "?", contribution)) }
        }

        return Prediction(
            probability: 1.0 / (1.0 + exp(-score)),
            threshold: threshold,
            topContributions: explain
                ? contributions.sorted { $0.1 > $1.1 }.prefix(5).map { (feature: $0.0, weight: $0.1) }
                : []
        )
    }
}
