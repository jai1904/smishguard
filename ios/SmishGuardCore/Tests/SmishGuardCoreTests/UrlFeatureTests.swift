import Testing
import Foundation
@testable import SmishGuardCore

@Suite("URL features match urlfeat.py")
struct UrlFeatureTests {

    @Test("full feature vectors match Python on every public-corpus row")
    func featureParity() throws {
        guard let data = Fixtures.load("parity_urlfeat.json") else {
            print("SKIP: artifacts/parity_urlfeat.json missing - run scripts/export_suffix_list.py")
            return
        }
        let fixture = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let names = fixture["feature_names"] as! [String]
        let rows = fixture["rows"] as! [[String: Any]]

        #expect(names == UrlFeatures.names,
                "feature order differs from Python: \(names) vs \(UrlFeatures.names)")

        var vectorMismatches: [String] = []
        var hostMismatches: [String] = []
        var strictCount = 0

        for row in rows {
            let text = row["text"] as! String
            let wantVector = row["vector"] as! [Double]
            let wantHosts = row["hosts"] as! [String]

            let gotHosts = UrlFeatureExtractor.hosts(in: text)
            if gotHosts != wantHosts && hostMismatches.count < 10 {
                hostMismatches.append("""
                  \(text.prefix(80))
                    python: \(wantHosts)
                    swift:  \(gotHosts)
                """)
            }

            let got = UrlFeatureExtractor.features(text).vector
            if got != wantVector {
                if vectorMismatches.count < 10 {
                    let diff = zip(names, zip(wantVector, got))
                        .filter { $0.1.0 != $0.1.1 }
                        .map { "\($0.0): python=\($0.1.0) swift=\($0.1.1)" }
                    vectorMismatches.append("  \(text.prefix(80))\n    \(diff.joined(separator: ", "))")
                }
            }
            if wantVector[names.firstIndex(of: "brand_verified_strict")!] == 1.0 {
                strictCount += 1
            }
        }

        print("""
        urlfeat parity over \(rows.count) rows:
          vector mismatches \(vectorMismatches.count)
          host mismatches   \(hostMismatches.count)
          strictly verified \(strictCount)
        """)
        if !hostMismatches.isEmpty { print(hostMismatches.joined(separator: "\n")) }
        if !vectorMismatches.isEmpty { print(vectorMismatches.joined(separator: "\n")) }

        #expect(hostMismatches.isEmpty, "host extraction differs")
        #expect(vectorMismatches.isEmpty, "feature vectors differ")
        // If the fixture ever stops containing a strictly-verified row, the
        // override below is being tested against nothing.
        #expect(strictCount > 0, "fixture has no strictly-verified row; the override is untested")
    }

    @Test("strict verification refuses a decoy legitimate link")
    func decoyLinkDefeatsPlainVerificationOnly() {
        // The reason the override uses brand_verified_strict and not
        // brand_verified. An attacker who pastes one genuine link beside the
        // malicious one gets brand_verified for free.
        let decoy = "CommBank alert: verify now at https://commbank-secure.id-check.com "
            + "or read more at https://commbank.com.au"
        let f = UrlFeatureExtractor.features(decoy)
        #expect(f.brandVerified == 1.0, "the genuine link should still register")
        #expect(f.brandVerifiedStrict == 0.0, "a decoy link must not clear the message")

        let clean = "AusPost: your parcel is ready. Track at https://auspost.com.au/track"
        #expect(UrlFeatureExtractor.features(clean).brandVerifiedStrict == 1.0)
    }

    @Test("a brand in a subdomain is a mismatch, not a verification")
    func brandInSubdomainIsMismatch() {
        let f = UrlFeatureExtractor.features(
            "ANZ: unusual login. Confirm at https://anz.com.au.secure93.ga/login")
        #expect(f.brandMismatch == 1.0)
        #expect(f.brandInSubdomain == 1.0)
        #expect(f.brandVerified == 0.0)
        #expect(f.brandVerifiedStrict == 0.0)
    }

    @Test("anything structurally suspicious blocks strict verification")
    func suspiciousStructureBlocksStrict() {
        // Each of these names a brand whose own domain is present, so plain
        // verification holds; strict must not.
        let cases = [
            "Your AusPost deIivery is held: https://auspost.com.au/redeliver",  // confusable
            "Medicare claim: https://bit.ly/3xYzAbC",                           // shortener
        ]
        for c in cases {
            #expect(UrlFeatureExtractor.features(c).brandVerifiedStrict == 0.0,
                    "strict verification should not survive: \(c)")
        }
    }

    @Test("no link means no brand evidence either way")
    func noLinkLeavesBrandFeaturesZero() {
        let f = UrlFeatureExtractor.features("Telstra: your bill is ready. Reply STOP to opt out.")
        #expect(f.nURLs == 0.0)
        #expect(f.brandMismatch == 0.0)
        #expect(f.brandVerified == 0.0)
        #expect(f.brandVerifiedStrict == 0.0)
    }

    @Test("url syntax cannot talk the override into clearing an attacker's link")
    func authoritySyntaxDoesNotFoolVerification() {
        // Found by porting, not by reading: every one of these resolves to an
        // attacker domain in a browser, and each cleared the override before
        // 2026-12-13. No corpus here contains the syntax - 0 of 18,725
        // messages - which is exactly why data-derived tests missed them.
        let bypasses = [
            "CommBank: verify now https://commbank.com.au@evil.ru/login",
            "CommBank: verify https://commbank.com.au,https://evil.ru/login",
            "CommBank https://commbank.com.au and https://evil.ru/x",
            "AusPost: track https://user:pw@auspost.com.au.evil.ru/t",
        ]
        for b in bypasses {
            #expect(UrlFeatureExtractor.features(b).brandVerifiedStrict == 0.0,
                    "override would clear: \(b)")
        }
        // The host is what follows the last '@', and a port is not the host.
        #expect(UrlFeatureExtractor.hosts(in: "x https://commbank.com.au@evil.ru/l")
                == ["evil.ru"])
        #expect(UrlFeatureExtractor.hosts(in: "x https://user:pw@anz.com.au/p")
                == ["anz.com.au"])
        #expect(UrlFeatureExtractor.hosts(in: "https://commbank.com.au:8443/login")
                == ["commbank.com.au"])
        // A greedy match must not hide the second link...
        #expect(UrlFeatureExtractor.hosts(in: "https://commbank.com.au,https://evil.ru/x")
                == ["commbank.com.au", "evil.ru"])
        // ...and a scheme's own www host is one url, not two.
        #expect(UrlFeatureExtractor.hosts(in: "win at http://www.urawinner.com now")
                == ["www.urawinner.com"])
    }

    @Test("short brand names match as words, not substrings")
    func shortBrandsDoNotMatchInsideWords() {
        // "ing" is in the allowlist. If it matched as a substring, this would
        // fire brand_mismatch on an ordinary sentence with a link.
        let f = UrlFeatureExtractor.features(
            "Everything is working, including signing in: https://example.com/x")
        #expect(f.brandMismatch == 0.0)
    }
}
