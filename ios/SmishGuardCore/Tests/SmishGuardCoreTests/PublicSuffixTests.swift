import Testing
import Foundation
@testable import SmishGuardCore

@Suite("Public suffix extraction matches tldextract")
struct PublicSuffixTests {

    @Test("every host in the fixture splits identically to Python")
    func hostParity() throws {
        guard let data = Fixtures.load("parity_hosts.json") else {
            print("SKIP: artifacts/parity_hosts.json missing - run scripts/export_suffix_list.py")
            return
        }
        let fixture = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let cases = fixture["cases"] as! [[String: String]]

        var mismatches: [String] = []
        for c in cases {
            let host = c["host"]!
            let got = PublicSuffix.parse(host)
            // tldextract preserves the case it was given; urlfeat always
            // lowercases before calling it, so compare case-folded.
            let wantSub = c["subdomain"]!.lowercased()
            let wantDom = c["domain"]!.lowercased()
            let wantSuf = c["suffix"]!.lowercased()
            if got.subdomain != wantSub || got.domain != wantDom || got.suffix != wantSuf {
                mismatches.append("""
                  \(host)
                    python: sub=\(wantSub) dom=\(wantDom) suf=\(wantSuf)
                    swift:  sub=\(got.subdomain) dom=\(got.domain) suf=\(got.suffix)
                """)
            }
        }
        print("public suffix parity over \(cases.count) hosts: \(mismatches.count) mismatches")
        #expect(mismatches.isEmpty,
                "\(mismatches.count) hosts split differently:\n\(mismatches.joined(separator: "\n"))")
    }

    @Test("an unknown TLD yields no suffix, which host trimming depends on")
    func unknownTLDHasEmptySuffix() {
        // If this ever starts returning "invalidtld", the spec's implicit `*`
        // rule has crept in and urlfeat's trimming logic no longer has a way
        // to tell a host from a sentence that ran into one.
        #expect(PublicSuffix.parse("foo.invalidtld").suffix == "")
        #expect(PublicSuffix.parse("localhost").suffix == "")
        #expect(PublicSuffix.parse("localhost").domain == "localhost")
    }

    @Test("the private section is absent, so blogspot.com is not a suffix")
    func privateSectionExcluded() {
        let p = PublicSuffix.parse("foo.blogspot.com")
        #expect(p.suffix == "com")
        #expect(p.registeredDomain == "blogspot.com")
    }

    @Test("wildcard and exception rules behave as the list specifies")
    func wildcardsAndExceptions() {
        // *.ck consumes one label
        #expect(PublicSuffix.parse("a.b.c.ck").suffix == "c.ck")
        // !www.ck overrides it, leaving www as the domain
        let www = PublicSuffix.parse("www.ck")
        #expect(www.suffix == "ck")
        #expect(www.domain == "www")
        // a wildcard needs a label in front of its body to consume
        #expect(PublicSuffix.parse("ck").suffix == "")
        #expect(PublicSuffix.parse("nom.br").suffix == "br")
        #expect(PublicSuffix.parse("a.nom.br").suffix == "a.nom.br")
    }

    @Test("the brand-in-subdomain shape resolves to the attacker's domain")
    func brandInSubdomainResolvesToRegistrant() {
        // The whole point of carrying a suffix list onto the phone.
        #expect(PublicSuffix.parse("commbank-secure.id-check.com").registeredDomain
                == "id-check.com")
        #expect(PublicSuffix.parse("anz.com.au.verify42.ga").registeredDomain
                == "verify42.ga")
        #expect(PublicSuffix.parse("auspost.com.au").registeredDomain == "auspost.com.au")
        #expect(PublicSuffix.parse("service.nsw.gov.au").registeredDomain == "nsw.gov.au")
    }
}
