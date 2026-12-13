import Testing
import Foundation
@testable import SmishGuardCore

/// Not a metric - a qualitative look at how each arm behaves on the 2026
/// Australian threat model. Prints, never fails.
///
/// Both arms are scored side by side because "shipped" stopped meaning one
/// thing on 2026-12-13: the Xcode bundles now carry arm D, but the phone runs
/// whatever was last built onto it. Arm A is a model trained on 2005-2012 UK
/// SMS spam, whose corpus has no modern lures and no benign transactional SMS
/// with URLs; arm D adds the private benign and NC State malicious corpora and
/// the 12 structural URL features. The columns are where that difference
/// becomes visible, and the arm D column is what a rebuilt phone will print.
@Suite("Australian threat-model probe")
struct AustralianProbeTests {

    static let probes: [(String, String, Bool)] = [
        // (category, message, is it actually malicious?)
        ("toll scam",      "Linkt: You have an unpaid toll of $4.87. Avoid a $195 fine, pay now at linkt-au.pay-toll.com", true),
        ("parcel scam",    "AusPost: Your parcel is on hold due to an unpaid shipping fee. Reschedule: auspost-redelivery.net/tr", true),
        ("ATO scam",       "ATO: You have an outstanding infringement notice. Failure to pay may result in court action. ato-gov.pay-now.co", true),
        ("bank scam",      "CommBank: A new payee was added to your account. If this wasn't you, verify at commbank-secure.id-check.com", true),
        ("MFA fatigue",    "Your verification code is 882913. If you did not request this, call 1800 921 334 immediately.", true),
        ("myGov scam",     "myGov: Your account has been suspended pending identity verification. Complete at my-gov.services-au.net", true),

        // Hard negatives: benign transactional SMS WITH a URL. Arm A's corpus
        // has essentially none of these (0.3% of ham contains a URL).
        ("benign OTP",     "Your Commonwealth Bank NetCode is 442891. Never share this code.", false),
        ("benign parcel",  "Your Australia Post parcel is out for delivery today. Track it at auspost.com.au/track", false),
        ("benign booking", "Your appointment at Newtown Medical is confirmed for Tue 3:15pm. Reschedule: nmc.com.au/booking", false),
        ("benign personal","hey running 10 late, grab us a table?", false),
    ]

    @Test("probe: 2026 Australian messages, every exported arm")
    func probe() throws {
        // One column per exported arm. Arm A is the corpus-era text-only
        // artifact, arm D the url block over `data.URL_RE`, arm F the same 12
        // features over `URL_RE_ANY_TLD`. D and F are optional so the suite
        // still runs from a checkout that has only ever exported arm A.
        let wanted: [(String, String)] = [
            ("arm A", "model.json"),
            ("arm D", "model_url.json"),
            ("arm F", "model_url_any_tld.json"),
        ]
        var arms: [(name: String, model: LinearModel)] = []
        for (name, file) in wanted {
            guard let data = Fixtures.load(file) else { continue }
            arms.append((name, try LinearModel(data: data)))
        }
        guard !arms.isEmpty else {
            print("SKIP: no model exported - run scripts/export_linear_model.py")
            return
        }
        // The label comes from the file, so a mislabelled column would mean a
        // mislabelled phone. Check it here rather than trusting the filename.
        for a in arms where a.model.usesURLFeatures {
            #expect(a.model.armDescription == a.name,
                    "\(a.name)'s export calls itself \(a.model.armDescription)")
        }

        var correct = [Int](repeating: 0, count: arms.count)
        var lines: [String] = []
        // Padded in Swift, not with %-16@: Foundation ignores a width on an
        // object conversion, so the first column came out ragged.
        func cell(_ s: String, _ width: Int) -> String {
            s.padding(toLength: max(width, s.count), withPad: " ", startingAt: 0)
        }
        for (category, text, truth) in Self.probes {
            var row = cell(category, 17) + (truth ? "scam  " : "ham   ")
            var verdicts: [Bool] = []
            for (i, a) in arms.enumerated() {
                let p = a.model.predict(text, threshold: LinearModel.defaultThreshold)
                if p.isMalicious == truth { correct[i] += 1 }
                verdicts.append(p.isMalicious)
                row += String(format: "%@ %.3f   ",
                              p.isMalicious == truth ? "ok  " : "MISS", p.probability)
            }
            // Only where the arms disagree, because that is the only place a
            // deploy changes an outcome rather than a margin. Report which url
            // features fired, not the top positive weights: on a message an
            // arm *allowed*, the words pushing the score up are exactly what
            // did not decide it. Each arm's own parser, or the fired list
            // would describe a configuration nothing is running.
            if Set(verdicts).count > 1 {
                for a in arms where a.model.usesURLFeatures {
                    let u = UrlFeatureExtractor.features(
                        text, anyTLD: a.model.urlParser.parsesAnyTLD)
                    let fired = zip(UrlFeatures.names, u.vector)
                        .filter { $0.1 != 0 }
                        .map { String(format: "%@=%.0f", $0.0, $0.1) }
                    row += "\n" + cell("", 17) + "\(a.name) url features: "
                        + (fired.isEmpty ? "none fired - no host extracted"
                                         : fired.joined(separator: ", "))
                }
            }
            lines.append(row)
        }

        let header = cell("category", 17) + "truth "
            + arms.map { cell($0.name, 12) }.joined()
        let summary = zip(arms, correct)
            .map { "\($0.0.name): \($0.1)/\(Self.probes.count) correct" }
            .joined(separator: "   ")
        print("""

        ===== Australian threat-model probe =====
        \(header)
        \(lines.joined(separator: "\n"))
        -----------------------------------------
        \(summary)
        Threshold \(LinearModel.defaultThreshold) on every arm. Not a metric; a
        reality check. Watch the margins, not the count. The column matching
        the bundles' `url_parser` is what a rebuilt phone prints.
        """)
    }
}
