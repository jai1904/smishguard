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

/// Which url pattern an export's structural features were computed over.
///
/// This is part of the scoring contract, not a preference. The 12 feature
/// names, the format version and the vocabulary size are all identical
/// between arm D and arm F, so a file swap alone cannot be detected: arm F's
/// weights would be applied to arm D's features and the result would look
/// entirely plausible. The exporter records the parser; this refuses anything
/// it does not implement.
public enum UrlParser: String, Sendable {
    /// `data.URL_RE` - a scheme-less host matches only on a TLD in
    /// `_BARE_TLDS`. Arm D, and the only behaviour exports predating this
    /// field can have had.
    case bareTLDs = "bare_tlds"
    /// `urlfeat.URL_RE_ANY_TLD` - any dotted token is a candidate and the
    /// public suffix list decides. Arm F.
    case anyTLD = "any_tld"

    var parsesAnyTLD: Bool { self == .anyTLD }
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
        /// True when the structural override cleared this message, so the
        /// probability above is 0 by rule and not by scoring.
        public let clearedByOverride: Bool
    }

    /// Whether verified structure may overrule the text model (`arm E`).
    ///
    /// **Off by default, and deliberately not a detail.** The override takes
    /// Australian false positives from 34.5% to 22.4% at no cost to recall on
    /// observed phishing, which is the best precision this project has
    /// measured. It also creates a miss that arm D does not have:
    /// `reports/adversarial.md` section 4 scores a vishing message - genuine
    /// brand link, attacker's phone number as the call to action - at 0.8341
    /// under arm D and **0.0000** under arm E. Every ingredient of that
    /// message is legitimate on its own, so strict verification holds and the
    /// text is never consulted.
    ///
    /// Enabling it is therefore a judgement about which failure is worse on a
    /// real phone, not a tuning knob, and the caller has to say so explicitly.
    public enum StructuralOverride: Sendable {
        /// Score arm D as fitted. Structure votes; it does not decide.
        case off
        /// Force ham when `brand_verified_strict` holds. One-directional: it
        /// can only clear a message, never condemn one, so a bug here costs
        /// recall rather than manufacturing a false accusation.
        case clearStrictlyVerified
    }

    private let vocabulary: [String: Int]
    private let inverseVocabulary: [Int: String]
    private let idf: [Double]
    private let coef: [Double]
    private let intercept: Double
    private let ngramMin: Int
    private let ngramMax: Int
    private let sublinearTF: Bool

    /// Weights for the 12 structural URL features, in `UrlFeatures.names`
    /// order. Empty for a format_version 1 export, which has no url block;
    /// scoring then behaves exactly as before.
    private let urlCoef: [Double]

    /// How this export's url features were parsed. Meaningless, and left at
    /// `.bareTLDs`, when `urlCoef` is empty.
    public let urlParser: UrlParser

    public let featureCount: Int

    /// True when this export carries the structural URL block (arm D or F).
    public var usesURLFeatures: Bool { !urlCoef.isEmpty }

    /// What the UI and the probes should call this configuration. The only
    /// on-device evidence of which arm is actually running, so it is derived
    /// from the file rather than written by hand.
    public var armDescription: String {
        guard usesURLFeatures else { return "text only" }
        switch urlParser {
        case .bareTLDs: return "arm D"
        case .anyTLD: return "arm F"
        }
    }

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

        // 1 = text only. 2 = text plus the structural URL block. Anything
        // else is refused rather than scored on the half we understand.
        let version: Int = try required("format_version", in: raw)
        guard version == 1 || version == 2 else {
            throw ModelError.unsupportedFormat(version)
        }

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

        if version >= 2 {
            // The names are checked, not assumed. Python indexes this block
            // positionally, so a reordering between the two sides would apply
            // `confusable_word`'s weight to `brand_verified_strict` and still
            // produce a plausible-looking probability.
            let names: [String] = try required("url_feature_names", in: raw)
            guard names == UrlFeatures.names else {
                throw ModelError.parameterMismatch(
                    "url_feature_names",
                    expected: UrlFeatures.names.joined(separator: ","),
                    got: names.joined(separator: ","))
            }
            let weights: [Double] = try required("url_coef", in: raw)
            guard weights.count == names.count else {
                throw ModelError.missingField("url_coef length must equal url_feature_names")
            }
            // The text block is L2-normalised by the vectoriser; the url block
            // is raw, because FeatureUnion hstacks without rescaling. If a
            // future export normalises it, this code would be wrong.
            let normalised = raw["url_block_normalised"] as? Bool ?? false
            guard normalised == false else {
                throw ModelError.parameterMismatch(
                    "url_block_normalised", expected: "false", got: "true")
            }
            // Absent means arm D: every export written before this field
            // existed used `data.URL_RE`, so that is the only value they can
            // have had. An unknown value is refused rather than guessed.
            let parserName = raw["url_parser"] as? String ?? UrlParser.bareTLDs.rawValue
            guard let parser = UrlParser(rawValue: parserName) else {
                throw ModelError.parameterMismatch(
                    "url_parser",
                    expected: "bare_tlds|any_tld",
                    got: parserName)
            }
            self.urlCoef = weights
            self.urlParser = parser
        } else {
            self.urlCoef = []
            self.urlParser = .bareTLDs
        }

        // Built once at load, not rebuilt on every explained prediction.
        var inverse = [Int: String](minimumCapacity: vocabulary.count)
        for (token, idx) in vocabulary { inverse[idx] = token }
        self.inverseVocabulary = inverse
        self.featureCount = vocabulary.count
    }

    // MARK: - Scoring

    /// Mirrors sklearn: count -> sublinear tf -> * idf -> L2 normalise ->
    /// dot(coef) + intercept, plus `dot(url vector, url coef)` when this
    /// export carries the url block. The url block is added AFTER the text
    /// block is normalised and is not itself normalised - that is what
    /// FeatureUnion does, and the exporter records it in
    /// `url_block_normalised`.
    public func predict(
        _ text: String,
        threshold: Double = LinearModel.defaultThreshold,
        explain: Bool = false,
        override: StructuralOverride = .off
    ) -> Prediction {
        let features = Analyzer.analyze(text, ngramMin: ngramMin, ngramMax: ngramMax)

        var counts: [Int: Double] = [:]
        for f in features {
            if let idx = vocabulary[f] { counts[idx, default: 0] += 1 }
        }

        // Both sums below run in ascending feature-index order rather than
        // in `counts`' own order. A Swift Dictionary iterates in a
        // per-process seeded hash order and floating-point addition is not
        // associative, so summing in that order moved the last bits of the
        // score from one run to the next: the parity figure this repo
        // publishes came out a different multiple of eps each time it was
        // measured (4.4e-16 to 7.8e-16 observed). Sorting buys
        // reproducibility, not accuracy: it holds the text figure at
        // 4.4e-16 but pins arm D's at 1.4e-15, above the range hash order
        // happened to draw from. Which run-to-run draw is smallest is not a
        // property worth optimising; being the same number twice is.
        var weights: [(idx: Int, w: Double)] = []
        weights.reserveCapacity(counts.count)
        var sumSquares = 0.0
        for idx in counts.keys.sorted() {
            let count = counts[idx]!
            let tf = sublinearTF ? (1.0 + log(count)) : count
            let w = tf * idf[idx]
            weights.append((idx, w))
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

        var strictlyVerified = false
        if !urlCoef.isEmpty {
            let urlFeatures = UrlFeatureExtractor.features(
                text, anyTLD: urlParser.parsesAnyTLD)
            strictlyVerified = urlFeatures.brandVerifiedStrict == 1.0
            for (i, value) in urlFeatures.vector.enumerated() where value != 0 {
                let contribution = value * urlCoef[i]
                score += contribution
                if explain {
                    contributions.append(("url:\(UrlFeatures.names[i])", contribution))
                }
            }
        } else if override == .clearStrictlyVerified {
            // Arm E is arm D plus the override. Applying it to a text-only
            // model would clear messages using a feature that model never
            // saw, which is not a configuration anything here has measured.
            strictlyVerified = false
        }

        let cleared = override == .clearStrictlyVerified && strictlyVerified
        return Prediction(
            probability: cleared ? 0.0 : 1.0 / (1.0 + exp(-score)),
            threshold: threshold,
            topContributions: explain
                ? contributions.sorted { $0.1 > $1.1 }.prefix(5).map { (feature: $0.0, weight: $0.1) }
                : [],
            clearedByOverride: cleared
        )
    }
}
