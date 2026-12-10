import Testing
import Foundation
@testable import SmishGuardCore

/// Not a metric - a qualitative look at how a model trained on 2005-2012 UK
/// SMS spam behaves on the 2026 Australian threat model. Prints, never fails.
/// The corpus has no modern lures and no benign transactional SMS with URLs,
/// so this is where that gap becomes visible.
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

        // Hard negatives: benign transactional SMS WITH a URL. The corpus has
        // essentially none of these (0.3% of ham contains a URL).
        ("benign OTP",     "Your Commonwealth Bank NetCode is 442891. Never share this code.", false),
        ("benign parcel",  "Your Australia Post parcel is out for delivery today. Track it at auspost.com.au/track", false),
        ("benign booking", "Your appointment at Newtown Medical is confirmed for Tue 3:15pm. Reschedule: nmc.com.au/booking", false),
        ("benign personal","hey running 10 late, grab us a table?", false),
    ]

    @Test("probe: 2026 Australian messages")
    func probe() throws {
        guard let data = Fixtures.load("model.json") else {
            print("SKIP: artifacts/model.json missing - run scripts/export_linear_model.py")
            return
        }
        let model = try LinearModel(data: data)

        var correct = 0
        var lines: [String] = []
        lines.append(String(format: "%-16s %-7s %-7s %s", ("category" as NSString).utf8String!,
                            ("p(mal)" as NSString).utf8String!, ("verdict" as NSString).utf8String!,
                            ("" as NSString).utf8String!))
        for (category, text, truth) in Self.probes {
            let p = model.predict(text, threshold: LinearModel.defaultThreshold, explain: true)
            let ok = p.isMalicious == truth
            if ok { correct += 1 }
            let drivers = p.topContributions.prefix(3).map { $0.feature }.joined(separator: ", ")
            lines.append(String(format: "%@ %-16@ p=%.3f  %@  truth=%@   drivers: %@",
                                ok ? "OK  " : "MISS",
                                category as NSString, p.probability,
                                p.isMalicious ? "FLAG " : "allow",
                                truth ? "scam" : "ham ",
                                drivers as NSString))
        }
        print("""

        ===== Australian threat-model probe =====
        \(lines.dropFirst().joined(separator: "\n"))
        -----------------------------------------
        \(correct)/\(Self.probes.count) correct at the SHIPPED threshold \(LinearModel.defaultThreshold).\n        Not a metric; a reality check. Watch the margins, not the count.
        """)
    }
}
