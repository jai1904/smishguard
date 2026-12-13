import Foundation

/// Structural URL features, computed on device with no network.
///
/// Swift port of `src/smishguard/urlfeat.py`. The text model cannot separate a
/// genuine courier notice from an impersonated one, because they share almost
/// every word; what differs is the link. These read the link's structure only,
/// so they work inside a Message Filter extension, which never calls out.
///
/// The centrepiece is `brandVerifiedStrict`, the one feature the override acts
/// on. Everything else is here because the Python feature vector has twelve
/// columns in a fixed order and a model trained on it needs all twelve in that
/// order.
public struct UrlFeatures: Equatable, Sendable {
    public var nURLs = 0.0
    public var hasShortener = 0.0
    public var maxSubdomainDepth = 0.0
    public var domainHasHyphen = 0.0
    public var domainHasDigit = 0.0
    public var hostIsIP = 0.0
    public var brandMismatch = 0.0
    public var brandVerified = 0.0
    public var brandInSubdomain = 0.0
    public var nonstandardTLD = 0.0
    public var confusableWord = 0.0
    public var brandVerifiedStrict = 0.0

    /// Column order of `urlfeat.FEATURES`. A model fitted in Python indexes
    /// these positionally, so the order is part of the format, not a detail.
    public static let names = [
        "n_urls", "has_shortener", "max_subdomain_depth", "domain_has_hyphen",
        "domain_has_digit", "host_is_ip", "brand_mismatch", "brand_verified",
        "brand_in_subdomain", "nonstandard_tld", "confusable_word",
        "brand_verified_strict",
    ]

    public var vector: [Double] {
        [nURLs, hasShortener, maxSubdomainDepth, domainHasHyphen,
         domainHasDigit, hostIsIP, brandMismatch, brandVerified,
         brandInSubdomain, nonstandardTLD, confusableWord, brandVerifiedStrict]
    }
}

public enum UrlFeatureExtractor {

    // MARK: - Patterns, mirroring data.py and urlfeat.py

    /// `data.URL_RE`. The bare-TLD branch deliberately omits ambiguous
    /// two-letter TLDs that collide with ordinary words after a missing space
    /// ("mail id.convey"), so this list is not "all TLDs" by accident.
    private static let bareTLDs =
        "com|net|org|info|biz|xyz|top|link|ru|cn|uk|au|edu|gov"

    private static let urlRE = try! NSRegularExpression(
        pattern: #"(?:https?://|www\.)[^\s<>"']+"#
            + #"|\b[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9-]+)*"#
            + #"\.(?:\#(bareTLDs))(?![a-z0-9-])(?:/[^\s<>"']*)?"#,
        options: [.caseInsensitive])

    /// `urlfeat.URL_RE_ANY_TLD`, used when `anyTLD: true` (arm F).
    ///
    /// The bare branch takes any dotted token and lets the public suffix list
    /// decide whether it is a registrable domain, instead of letting
    /// `bareTLDs` decide. That closes the bypass measured in
    /// `reports/adversarial.md` section 3d: a lure switched off all 12
    /// features by dropping `http://` and registering on `.co`, because
    /// `.co` is not in that list and an attacker reads the list too.
    ///
    /// `urlRE` above is untouched. It mirrors `data.URL_RE`, which decides
    /// `has_url`, `mask()` and the dedup and campaign keys every report
    /// counts with, and arm D - the deployed arm - is defined over it.
    private static let urlREAnyTLD = try! NSRegularExpression(
        pattern: #"(?:https?://|www\.)[^\s<>"']+"#
            + #"|\b[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9-]+)+"#
            + #"(?:/[^\s<>"']*)?"#,
        options: [.caseInsensitive])

    private static let schemeRE = try! NSRegularExpression(
        pattern: #"[a-z][a-z0-9+.-]*://"#, options: [.caseInsensitive])

    private static let hostCharsRE = try! NSRegularExpression(
        pattern: #"[A-Za-z0-9._-]+"#)

    /// A url beginning, for re-splitting a greedy match that swallowed a
    /// second url.
    private static let urlStartRE = try! NSRegularExpression(
        pattern: #"https?://|www\."#, options: [.caseInsensitive])

    /// A URL's authority, coarsely: host characters plus the `@` and `:` that
    /// userinfo and a port introduce. Read wide, resolve, then narrow back to
    /// host characters.
    private static let authorityCharsRE = try! NSRegularExpression(
        pattern: #"[A-Za-z0-9._\-@:]+"#)

    private static let ipv4RE = try! NSRegularExpression(
        pattern: #"^\d{1,3}(?:\.\d{1,3}){3}$"#)

    /// `urlfeat.CONFUSABLE`. Deliberately NOT case-insensitive: it looks for a
    /// capital I, capital O, or a digit standing inside an otherwise lowercase
    /// word - deIivery, appIepay, c0inbase. Lowercase `l` is excluded on
    /// purpose, being the legitimate letter; including it matches "balance".
    private static let confusableRE = try! NSRegularExpression(
        pattern: #"\b[a-z]{2,}[IO01][a-z]{2,}\b"#)

    /// Suffixes that do not count as unusual. Anything else sets
    /// `nonstandard_tld`.
    private static let standardSuffixes: Set<String> = [
        "com", "com.au", "org", "net", "gov.au", "edu.au", "org.au", "au",
    ]

    /// Brand names must match as WORDS. Substring matching looks harmless
    /// until the allowlist gains a short brand: "ing" then matches
    /// "including", "signing" and "Everything", firing brandMismatch on most
    /// English sentences. Built once; 66 small regexes.
    private nonisolated(unsafe) static var cachedBrandREs: [String: NSRegularExpression]?
    private static let brandLock = NSLock()

    private static var brandREs: [String: NSRegularExpression] {
        brandLock.lock()
        defer { brandLock.unlock() }
        if let c = cachedBrandREs { return c }
        var out: [String: NSRegularExpression] = [:]
        for brand in BrandData.brands.keys {
            let escaped = NSRegularExpression.escapedPattern(for: brand)
            out[brand] = try! NSRegularExpression(
                pattern: #"\b\#(escaped)\b"#, options: [.caseInsensitive])
        }
        cachedBrandREs = out
        return out
    }

    private static func matches(_ re: NSRegularExpression, _ s: String) -> Bool {
        re.firstMatch(in: s, range: NSRange(s.startIndex..., in: s)) != nil
    }

    // MARK: - Host extraction

    /// Drop trailing labels until the suffix list recognises one.
    ///
    /// Greedy host capture swallows the next word when a sentence runs
    /// straight on from a link ("auspost.com.au.Track your parcel"). Trimming
    /// from the right fixes that while leaving a genuinely deep host intact.
    /// This is why `PublicSuffix` must return an empty suffix for an unknown
    /// TLD rather than the spec's `*` fallback: with a fallback, every
    /// candidate looks valid and nothing ever gets trimmed.
    static func trimToValidSuffix(_ host: String) -> String {
        var parts = host.split(separator: ".", omittingEmptySubsequences: false)
            .map(String.init)
        while parts.count >= 2 {
            let candidate = parts.joined(separator: ".")
            if !PublicSuffix.parse(candidate).suffix.isEmpty { return candidate }
            parts.removeLast()
        }
        return host
    }

    /// Host actually contacted by the URL starting at `offset`, or nil.
    ///
    /// Reads from `text`, not from the span `urlRE` matched, because that span
    /// is too short for the case this module exists to catch: the bare-TLD
    /// branch stops at the first recognised TLD, so `anz.com.au.verify42.ga`
    /// matches only as `anz.com.au`, and the real registrant is `verify42.ga`.
    ///
    /// Userinfo is why this is not a plain host-character match. Host
    /// characters stop at `@`, so `https://commbank.com.au@evil.ru/login`
    /// reads as `commbank.com.au` - the credentials - while a browser
    /// contacts `evil.ru`. That cleared the override on an attacker's link.
    /// The authority is resolved the way a browser does: what follows the
    /// LAST `@`, then the port dropped.
    private static func host(in text: String, at offset: Int) -> String? {
        let ns = text as NSString
        guard offset < ns.length else { return nil }
        let tail = NSRange(location: offset, length: ns.length - offset)
        guard let am = authorityCharsRE.firstMatch(in: text, options: [.anchored], range: tail)
        else { return nil }
        var authority = ns.substring(with: am.range)
        if let at = authority.range(of: "@", options: .backwards) {
            authority = String(authority[at.upperBound...])
        }
        if let colon = authority.firstIndex(of: ":") {
            authority = String(authority[..<colon])
        }
        let ans = authority as NSString
        guard ans.length > 0,
              let hm = hostCharsRE.firstMatch(
                in: authority, options: [.anchored],
                range: NSRange(location: 0, length: ans.length))
        else { return nil }
        var h = ans.substring(with: hm.range).lowercased()
        while h.hasPrefix(".") { h.removeFirst() }
        while h.hasSuffix(".") { h.removeLast() }
        return trimToValidSuffix(h)
    }

    /// Hosts of every URL in `text`, lowercased and outer dots stripped.
    ///
    /// Each match is re-split at every url beginning inside it, because the
    /// scheme branch's `[^\s<>"']+` is greedy and swallows a following link:
    /// `a.com,https://b.net` arrives as one match and `b.net` would never be
    /// examined. A `www.` directly after `://` is the scheme's own host, not
    /// a second url - without that test, `http://www.x.com` is counted twice.
    public static func hosts(in text: String, anyTLD: Bool = false) -> [String] {
        let ns = text as NSString
        var out: [String] = []
        let pattern = anyTLD ? urlREAnyTLD : urlRE
        pattern.enumerateMatches(in: text, range: NSRange(location: 0, length: ns.length)) { m, _, _ in
            guard let m else { return }
            let span = ns.substring(with: m.range)
            let spanNS = span as NSString
            var starts: [Int] = []
            urlStartRE.enumerateMatches(
                in: span, range: NSRange(location: 0, length: spanNS.length)) { sm, _, _ in
                guard let sm else { return }
                let abs = m.range.location + sm.range.location
                let back = max(0, abs - 3)
                if abs >= 3, ns.substring(with: NSRange(location: back, length: 3)) == "://" {
                    return
                }
                starts.append(abs)
            }
            if !starts.contains(m.range.location) { starts.insert(m.range.location, at: 0) }
            for start in starts {
                let rest = NSRange(location: start, length: ns.length - start)
                // Only the WIDE pattern's bare branch needs policing. The
                // `https?://` and `www.` branches are identical in both
                // patterns, so anything reached through them must behave
                // exactly as arm D behaves.
                let bare = anyTLD && urlStartRE.firstMatch(
                    in: text, options: [.anchored], range: rest) == nil

                if bare {
                    // An email local part is a dotted token followed by `@`,
                    // and the authority is read through the `@`, so
                    // `john.smith@gmail.com` returned gmail.com here and
                    // again on the next match - `n_urls` 2 against arm D's 1.
                    if let me = pattern.firstMatch(
                        in: text, options: [.anchored], range: rest) {
                        let after = me.range.location + me.range.length
                        if after < ns.length,
                           ns.substring(with: NSRange(location: after, length: 1)) == "@" {
                            continue
                        }
                    }
                }

                var offset = start
                // A bare start has no scheme by construction - urlStartRE did
                // not match there. Consulting schemeRE anyway reads one in,
                // because its pattern allows dots in the scheme name: where a
                // sentence runs into a link, "below.https://host" parses as
                // scheme "below.https" and hands back the host, which the
                // next match then finds again.
                if !bare,
                   let sm = schemeRE.firstMatch(in: text, options: [.anchored], range: rest) {
                    offset += sm.range.length
                }
                guard let h = host(in: text, at: offset) else { continue }
                if bare, PublicSuffix.parse(h).suffix.isEmpty {
                    // The narrow pattern needed no validity test: its bare
                    // branch could only match a known TLD. The wide one
                    // matches `4.87` and `e.g` too, and trimToValidSuffix
                    // returns its input unchanged when nothing validates.
                    //
                    // Scheme and `www.` hosts are deliberately NOT gated. An
                    // IPv4 literal has no public suffix, so gating them
                    // dropped `http://203.0.113.5/login` entirely:
                    // `host_is_ip` fitted on nothing but zeros, and a raw-IP
                    // link blinded this arm completely - the same free bypass
                    // it exists to close, reintroduced by its own fix.
                    continue
                }
                out.append(h)
            }
        }
        return out
    }

    // MARK: - Features

    public static func features(_ text: String, anyTLD: Bool = false) -> UrlFeatures {
        var f = UrlFeatures()
        let hs = hosts(in: text, anyTLD: anyTLD)
        f.nURLs = Double(hs.count)
        f.confusableWord = matches(confusableRE, text) ? 1.0 : 0.0
        if hs.isEmpty {
            // No link: brand mismatch is not evidence either way, leave it 0.
            return f
        }

        var regdoms = Set<String>()
        var subs: [String] = []
        for h in hs {
            if matches(ipv4RE, h) {
                f.hostIsIP = 1.0
                continue
            }
            let p = PublicSuffix.parse(h)
            regdoms.insert(p.registeredDomain)
            subs.append(p.subdomain)
            let depth = p.subdomain.split(separator: ".", omittingEmptySubsequences: true).count
            f.maxSubdomainDepth = max(f.maxSubdomainDepth, Double(depth))
            if p.domain.contains("-") { f.domainHasHyphen = 1.0 }
            if p.domain.contains(where: \.isNumber) { f.domainHasDigit = 1.0 }
            if BrandData.shorteners.contains(p.registeredDomain) { f.hasShortener = 1.0 }
            if !p.suffix.isEmpty && !standardSuffixes.contains(p.suffix) {
                f.nonstandardTLD = 1.0
            }
        }

        // Subdomain labels, for spotting a brand used as a prefix someone else
        // owns. Python splits on [.\-_]; the character class is the same here.
        var subLabels = Set<String>()
        for sub in subs {
            for lab in sub.split(whereSeparator: { $0 == "." || $0 == "-" || $0 == "_" }) {
                if !lab.isEmpty { subLabels.insert(String(lab)) }
            }
        }

        let low = text.lowercased()
        var namedBrands: [String] = []
        for (brand, legit) in BrandData.brands {
            let token = brand.replacingOccurrences(of: " ", with: "")
            let inSubdomain = subLabels.contains(token)
                || (token.count >= 5 && subLabels.contains { $0.contains(token) })
            let named = matches(brandREs[brand]!, low) || inSubdomain
            if !named { continue }
            namedBrands.append(brand)
            if !regdoms.isDisjoint(with: legit) {
                // Brand named AND a domain actually registered to it. An
                // EXONERATING signal, and it needs its own feature: without
                // it, brandMismatch == 0 would mean both "verified brand" and
                // "no brand mentioned at all", so nothing could ever use it to
                // clear a legitimate message.
                f.brandVerified = 1.0
                continue
            }
            f.brandMismatch = 1.0
            if inSubdomain { f.brandInSubdomain = 1.0 }
        }

        // STRICT verification, for use as an override rather than a vote.
        //
        // `brandVerified` alone is not safe to act on: it fires when ANY url
        // in the message is registered to the named brand, so an attacker
        // neutralises it by pasting one genuine link beside the malicious one.
        // Strict verification additionally requires that EVERY url resolve to
        // a domain belonging to a brand the message names, or to a short
        // neutral list, and that nothing structurally suspicious appears
        // anywhere.
        var trusted = BrandData.neutralDomains
        for b in namedBrands { trusted.formUnion(BrandData.brands[b]!) }
        if !namedBrands.isEmpty && !regdoms.isEmpty && regdoms.isSubset(of: trusted)
            && f.brandMismatch == 0 && f.brandInSubdomain == 0
            && f.hasShortener == 0 && f.hostIsIP == 0 && f.confusableWord == 0 {
            f.brandVerifiedStrict = 1.0
        }
        return f
    }
}
