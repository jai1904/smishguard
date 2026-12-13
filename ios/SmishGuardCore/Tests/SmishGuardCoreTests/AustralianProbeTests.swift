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

    @Test("probe: 2026 Australian messages, both arms")
    func probe() throws {
        guard let armAData = Fixtures.load("model.json") else {
            print("SKIP: artifacts/model.json missing - run scripts/export_linear_model.py")
            return
        }
        let armA = try LinearModel(data: armAData)
        // Arm D is optional so the suite still runs from a clean checkout that
        // has only ever exported the text-only arm.
        let armD = try Fixtures.load("model_url.json").map { try LinearModel(data: $0) }

        var correctA = 0, correctD = 0
        var lines: [String] = []
        // Padded in Swift, not with %-16@: Foundation ignores a width on an
        // object conversion, so the first column came out ragged.
        func cell(_ s: String, _ width: Int) -> String {
            s.padding(toLength: max(width, s.count), withPad: " ", startingAt: 0)
        }
        for (category, text, truth) in Self.probes {
            let a = armA.predict(text, threshold: LinearModel.defaultThreshold)
            if a.isMalicious == truth { correctA += 1 }

            var dCell = "        -"
            var why = ""
            if let armD {
                let d = armD.predict(text, threshold: LinearModel.defaultThreshold,
                                     explain: true)
                if d.isMalicious == truth { correctD += 1 }
                dCell = String(format: "%@ %.3f", d.isMalicious == truth ? "ok  " : "MISS",
                               d.probability)
                // Only where the arms disagree, because that is the only place
                // the deploy changes an outcome rather than a margin. Report
                // which url features fired, not the top positive weights: on a
                // message arm D *allowed*, the words pushing the score up are
                // exactly what did not decide it.
                if d.isMalicious != a.isMalicious {
                    let u = UrlFeatureExtractor.features(text)
                    let fired = zip(UrlFeatures.names, u.vector)
                        .filter { $0.1 != 0 }
                        .map { String(format: "%@=%.0f", $0.0, $0.1) }
                    why = "\n" + cell("", 17) + "arm D url features: "
                        + (fired.isEmpty ? "none fired - no host extracted"
                                         : fired.joined(separator: ", "))
                }
            }
            lines.append(cell(category, 17)
                         + (truth ? "scam  " : "ham   ")
                         + String(format: "%@ %.3f    ", a.isMalicious == truth ? "ok  " : "MISS",
                                  a.probability)
                         + dCell + why)
        }

        let dSummary = armD == nil
            ? "arm D not exported"
            : "\(correctD)/\(Self.probes.count) correct"
        print("""

        ===== Australian threat-model probe =====
        category         truth arm A        arm D
        \(lines.joined(separator: "\n"))
        -----------------------------------------
        arm A (text only, 23,034 features): \(correctA)/\(Self.probes.count) correct
        arm D (+ url features, in the bundles): \(dSummary)
        Threshold \(LinearModel.defaultThreshold) on both. Not a metric; a reality
        check. Watch the margins, not the count. Arm D is what a phone rebuilt
        after 2026-12-13 prints; arm A is what one built before it prints.
        """)
    }
}
