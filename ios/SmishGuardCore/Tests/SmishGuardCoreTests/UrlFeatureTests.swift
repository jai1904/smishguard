import Testing
import Foundation
@testable import SmishGuardCore

@Suite("URL features match urlfeat.py")
struct UrlFeatureTests {

    /// Arm F parity, over the same population as arm D's.
    ///
    /// The arm is not deployed, which is exactly why this exists: a
    /// divergence in the mode nobody runs stays invisible until the day it
    /// ships. Arm F's first Python version had three defects that its
    /// measurements did not catch, so the Swift side gets asserted before
    /// anyone decides to deploy it rather than after.
    @Test("arm F feature vectors match Python with anyTLD on")
    func featureParityAnyTLD() throws {
        guard let data = Fixtures.load("parity_urlfeat.json") else {
            print("SKIP: artifacts/parity_urlfeat.json missing - run scripts/export_suffix_list.py")
            return
        }
        let fixture = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let names = fixture["feature_names"] as! [String]
        let rows = fixture["rows"] as! [[String: Any]]
        guard rows.first?["hosts_any_tld"] != nil else {
            print("SKIP: fixture predates arm F - re-run scripts/export_suffix_list.py")
            return
        }

        var vectorMismatches: [String] = []
        var hostMismatches: [String] = []
        var widerThanArmD = 0
        var corrections = 0

        for row in rows {
            let text = row["text"] as! String
            let wantHosts = row["hosts_any_tld"] as! [String]
            let wantVector = row["vector_any_tld"] as! [Double]

            let gotHosts = UrlFeatureExtractor.hosts(in: text, anyTLD: true)
            if gotHosts != wantHosts && hostMismatches.count < 10 {
                hostMismatches.append("""
                  \(text.prefix(80))
                    python: \(wantHosts)
                    swift:  \(gotHosts)
                """)
            }

            let got = UrlFeatureExtractor.features(text, anyTLD: true).vector
            if got != wantVector && vectorMismatches.count < 10 {
                let diff = zip(names, zip(wantVector, got))
                    .filter { $0.1.0 != $0.1.1 }
                    .map { "\($0.0): python=\($0.1.0) swift=\($0.1.1)" }
                vectorMismatches.append("  \(text.prefix(80))\n    \(diff.joined(separator: ", "))")
            }

            // Arm F must never see FEWER urls than arm D. The stronger
            // claim - that every host arm D finds, arm F finds too - holds
            // over unattacked corpus text (0 failures in 18,725) but is false
            // in general, and the counterexamples are arm F being right:
            // `attacker.co/my.gov.au/verify` is read by arm D as host
            // `my.gov.au`, because `.co` is not in its TLD list but `.au` is,
            // so it matches the decoy INSIDE THE PATH. Arm F reads
            // `attacker.co`. See `armFCorrectsAPathDecoy`.
            let armD = UrlFeatureExtractor.hosts(in: text)
            #expect(gotHosts.count >= armD.count,
                    "arm F saw fewer urls than arm D: \(text.prefix(80))")
            if gotHosts.count > armD.count { widerThanArmD += 1 }
            if !Set(armD).isSubset(of: Set(gotHosts)) { corrections += 1 }
        }

        print("""
        arm F (anyTLD) parity over \(rows.count) rows:
          vector mismatches \(vectorMismatches.count)
          host mismatches   \(hostMismatches.count)
          rows where F sees more than D \(widerThanArmD)
          rows where F reads a different host than D \(corrections)
        """)
        if !hostMismatches.isEmpty { print(hostMismatches.joined(separator: "\n")) }
        if !vectorMismatches.isEmpty { print(vectorMismatches.joined(separator: "\n")) }

        #expect(hostMismatches.isEmpty, "arm F host extraction differs from Python")
        #expect(vectorMismatches.isEmpty, "arm F feature vectors differ from Python")
        #expect(widerThanArmD > 0, "arm F saw nothing arm D did not - fixture is not exercising it")
    }

    @Test("arm F keeps the shapes its first version broke")
    func armFRegressions() {
        // An IPv4 literal has no public suffix, so a suffix gate applied to
        // scheme hosts drops it: host_is_ip fitted on zeros, and a raw-IP
        // link blinding the arm entirely.
        let ip = "verify at http://203.0.113.5/login"
        #expect(UrlFeatureExtractor.hosts(in: ip, anyTLD: true) == ["203.0.113.5"])
        #expect(UrlFeatureExtractor.features(ip, anyTLD: true).hostIsIP == 1.0)

        // An email local part is a dotted token and the authority reads
        // through `@`, so the mail domain came back twice.
        for mail in ["mail john.smith@gmail.com", "write to a.b@foo.com"] {
            #expect(UrlFeatureExtractor.features(mail, anyTLD: true).nURLs == 1.0,
                    "email double-counted: \(mail)")
        }

        // schemeRE allows dots, so "below.https://host" read as a scheme.
        let runOn = "the link below.https://trust-w.ingress-x.ewp.live/center/a.html now"
        #expect(UrlFeatureExtractor.hosts(in: runOn, anyTLD: true)
                == ["trust-w.ingress-x.ewp.live"])

        // The userinfo bypass must stay closed in the wider pattern too.
        #expect(UrlFeatureExtractor.hosts(in: "x https://commbank.com.au@evil.ru/l",
                                          anyTLD: true) == ["evil.ru"])

        // What arm F is for, and what arm D cannot see.
        let lure = "ATO: pay now at ato-gov.pay-now.co"
        #expect(UrlFeatureExtractor.hosts(in: lure).isEmpty)
        #expect(UrlFeatureExtractor.hosts(in: lure, anyTLD: true) == ["ato-gov.pay-now.co"])

        // Dotted tokens that are not domains.
        for junk in ["unpaid toll of $4.87 due", "e.g. nothing here", "version 1.2.3"] {
            #expect(UrlFeatureExtractor.hosts(in: junk, anyTLD: true).isEmpty,
                    "parsed a non-domain: \(junk)")
        }
    }

    /// The `.co` swap does not merely blind arm D - it can turn its
    /// structural evidence benign.
    ///
    /// `data.URL_RE`'s bare branch stops at the first TLD it knows. In
    /// `attacker.co/my.gov.au/verify` it cannot match `.co`, so it matches
    /// `my.gov.au` instead - which is a path segment, not the authority - and
    /// arm D reports the government domain as the host. `brand_verified` and
    /// `brand_verified_strict` both fire, worth -0.61 and -0.82 in the
    /// deployed model, and under arm E the override would clear the message
    /// outright while the browser goes to the attacker's domain.
    ///
    /// Found by asserting a subset invariant over the parity fixture, whose
    /// adversarial rows apply the swap to every campaign. Prevalence of the
    /// flip in the non-Australian NC State corpus: **0 of 3,145 campaigns**,
    /// because it needs a brand's genuine domain sitting in the path. The
    /// rows that exposed it belong to the held-out Australian set, so they
    /// are not quoted here and nothing was measured on them - the strings
    /// below are synthetic, and arm F was chosen before any of this from
    /// training-split evidence only.
    @Test("arm F corrects a path decoy that arm D reads as the host")
    func armFCorrectsAPathDecoy() {
        for (text, decoy, real) in [
            ("myGov: action needed, open phish-example.co/my.gov.au/verify",
             "my.gov.au", "phish-example.co"),
            ("ATO notice: pay at not-the-ato.co/ato.gov.au/pay",
             "ato.gov.au", "not-the-ato.co"),
            ("AusPost: reschedule at parcel-decoy.co/auspost.com.au/track",
             "auspost.com.au", "parcel-decoy.co"),
        ] {
            #expect(UrlFeatureExtractor.hosts(in: text) == [decoy],
                    "arm D should still misread this: \(text)")
            #expect(UrlFeatureExtractor.hosts(in: text, anyTLD: true) == [real],
                    "arm F should read the authority: \(text)")

            let d = UrlFeatureExtractor.features(text)
            #expect(d.brandVerified == 1.0,
                    "arm D's decoy read is what makes this a bypass")
            #expect(d.brandVerifiedStrict == 1.0,
                    "arm D's decoy read is what makes this a bypass")

            let f = UrlFeatureExtractor.features(text, anyTLD: true)
            #expect(f.brandVerified == 0.0, "arm F must not clear this")
            #expect(f.brandVerifiedStrict == 0.0, "arm F must not clear this")
            #expect(f.brandMismatch == 1.0, "arm F should call it a mismatch")
        }
    }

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
            "ANZ: unusual login. Confirm at https://anz.com.au.verify42.ga/login")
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

    /// Measured 2026-12-13, kept as a test so it stays a known limitation
    /// rather than a surprise: 2.16% of the NC State smishing corpus (72 of
    /// 3,329) and 0.60% of the public corpus carry a registrable domain that
    /// the url block never sees, concentrated in exactly the TLDs abuse
    /// prefers - .io x15, .cc x7, .ly x5, .co x5, .ga x4, .gl x3.
    @Test("a scheme-less domain on an ambiguous TLD yields no url features")
    func bareDomainOnAnUnlistedTLDIsInvisible() {
        // `_BARE_TLDS` in data.py lists the TLDs safe to match without a
        // scheme. Two-letter TLDs that collide with ordinary words after a
        // missing space ("mail id.convey", "Si.como no") are excluded on
        // purpose, and urlfeat inherits that regex. The cost is that a lure
        // can opt out of all 12 features by dropping http:// and picking .co:
        // the same message scores 0.215 on .co and 0.997 on .com.
        let lure = "ATO: pay now at ato-gov.pay-now"
        #expect(UrlFeatureExtractor.hosts(in: lure + ".co").isEmpty)
        #expect(UrlFeatureExtractor.hosts(in: lure + ".com") == ["ato-gov.pay-now.com"])
        // A scheme makes the TLD irrelevant, which is why this is a gap in
        // the bare-domain branch and not in the host parser.
        #expect(UrlFeatureExtractor.hosts(in: "ATO: https://ato-gov.pay-now.co/p")
                == ["ato-gov.pay-now.co"])
        // Widening the list is not a local fix: data.URL_RE also decides
        // `has_url`, mask() and the dedup/campaign keys every report counts
        // with, so urlfeat would need its own regex and a full re-measure.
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
