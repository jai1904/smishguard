import Foundation

/// Reimplementation of scikit-learn's `TfidfVectorizer` analyzer.
///
/// This must match `sklearn.feature_extraction.text` exactly, because the
/// coefficients were learned against its output. The traps, each verified
/// against `build_analyzer()` output in `parity_tokens.json`:
///
/// 1. **Order matters.** sklearn lowercases *first*, then strips accents.
///    "CAFÉ" -> "café" -> "cafe". Reversing the order changes results.
/// 2. **strip_accents="unicode"** is NFKD decomposition followed by dropping
///    scalars whose *canonical combining class* is non-zero. That is what
///    Python's `unicodedata.combining()` tests - it is NOT the same as
///    general category Mn.
/// 3. **Iterate unicode scalars, not Characters.** A Swift `Character` is a
///    grapheme cluster; Python iterates code points. "e" + U+0301 is one
///    Character but two scalars, and only the scalar view strips correctly.
/// 4. **`\w` in Python is `isalnum() or "_"`** - general categories L* and N*,
///    plus underscore. ICU's `\w` disagrees, so the predicate is hand-rolled.
/// 5. **`\b\w\w+\b` means maximal runs of word scalars of length >= 2.**
///    Single-character tokens are dropped: "u" and "½" both vanish.
public enum Analyzer {

    /// Python's `str.isalnum() or ch == "_"`.
    @inlinable
    static func isWordScalar(_ s: Unicode.Scalar) -> Bool {
        if s == "_" { return true }
        switch s.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter,
             .modifierLetter, .otherLetter,          // isalpha()
             .decimalNumber, .letterNumber, .otherNumber:  // isnumeric()
            return true
        default:
            return false
        }
    }

    /// sklearn's `strip_accents_unicode`: NFKD, then drop combining marks.
    static func stripAccents(_ text: String) -> String {
        let decomposed = text.decomposedStringWithCompatibilityMapping  // NFKD
        var out = String.UnicodeScalarView()
        for scalar in decomposed.unicodeScalars
        where scalar.properties.canonicalCombiningClass == .notReordered {
            out.append(scalar)
        }
        return String(out)
    }

    /// sklearn's preprocessor: lowercase, then strip accents.
    public static func preprocess(_ text: String) -> String {
        stripAccents(text.lowercased())
    }

    /// sklearn's default `token_pattern` of `(?u)\b\w\w+\b`.
    public static func tokenize(_ preprocessed: String) -> [String] {
        var tokens: [String] = []
        var current = String.UnicodeScalarView()
        for scalar in preprocessed.unicodeScalars {
            if isWordScalar(scalar) {
                current.append(scalar)
            } else {
                if current.count >= 2 { tokens.append(String(current)) }
                current = String.UnicodeScalarView()
            }
        }
        if current.count >= 2 { tokens.append(String(current)) }
        return tokens
    }

    /// sklearn's `_word_ngrams`: unigrams first, then each higher order in
    /// document order, joined by a single space.
    public static func ngrams(_ tokens: [String], min: Int, max: Int) -> [String] {
        var out: [String] = []
        if min <= 1 && max >= 1 { out.append(contentsOf: tokens) }
        let upper = Swift.min(max, tokens.count)
        var n = Swift.max(min, 2)
        while n <= upper {
            for i in 0...(tokens.count - n) {
                out.append(tokens[i..<(i + n)].joined(separator: " "))
            }
            n += 1
        }
        return out
    }

    /// Full analyzer: preprocess -> tokenize -> n-grams.
    public static func analyze(_ text: String, ngramMin: Int = 1, ngramMax: Int = 2) -> [String] {
        ngrams(tokenize(preprocess(text)), min: ngramMin, max: ngramMax)
    }
}
