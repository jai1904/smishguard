import Foundation

/// Registered-domain extraction against the public suffix list, offline.
///
/// This exists to answer one question: given a host, which part of it did
/// somebody have to *register*? `commbank-secure.id-check.com` names a bank
/// in a subdomain anyone can create for free; the registered domain is
/// `id-check.com`. `auspost.com.au` is registered to the brand itself. The
/// whole brand-verification idea rests on telling those apart, and that needs
/// the suffix list, because no amount of counting dots distinguishes
/// `anz.com.au` from `anz.com.verify42.ga`.
///
/// Mirrors `tldextract` as `src/smishguard/urlfeat.py` configures it, which
/// matters in two places that are easy to get wrong:
///
///   - **No implicit `*` rule.** The public suffix list spec says an
///     unmatched host falls back to the rule `*`, which would make the last
///     label a suffix always. tldextract does not do that: it returns an
///     empty suffix. `urlfeat._trim_to_valid_suffix` relies on exactly that
///     to tell a real host from a sentence that ran into a link
///     (`auspost.com.au.Track`), so copying the spec here instead of copying
///     tldextract would break host extraction, not just this function.
///   - **ICANN rules only.** See `PublicSuffixData.swift`.
public enum PublicSuffix {

    public struct Parts: Equatable, Sendable {
        public let subdomain: String
        public let domain: String
        public let suffix: String

        /// `domain.suffix`, or just the domain when there is no suffix.
        /// This is the unit the brand table is keyed on.
        public var registeredDomain: String {
            suffix.isEmpty ? domain : "\(domain).\(suffix)"
        }
    }

    /// Rule tables, built once. `nonisolated(unsafe)` rather than a lazy
    /// global so the extension pays the parse cost on first call and not at
    /// load; it is written once inside `rules` and only read afterwards.
    private struct Tables {
        let exact: Set<String>
        let wildcard: Set<String>     // "*.ck" stored as "ck"
        let exception: Set<String>    // "!www.ck" stored as "www.ck"
    }

    private nonisolated(unsafe) static var cached: Tables?
    private static let lock = NSLock()

    private static var tables: Tables {
        lock.lock()
        defer { lock.unlock() }
        if let c = cached { return c }
        var exact = Set<String>()
        var wildcard = Set<String>()
        var exception = Set<String>()
        for line in PublicSuffixData.rules.split(separator: "\n", omittingEmptySubsequences: true) {
            let rule = String(line)
            if rule.hasPrefix("!") {
                exception.insert(String(rule.dropFirst()))
            } else if rule.hasPrefix("*.") {
                wildcard.insert(String(rule.dropFirst(2)))
            } else {
                exact.insert(rule)
            }
        }
        let t = Tables(exact: exact, wildcard: wildcard, exception: exception)
        cached = t
        return t
    }

    /// Number of labels forming the public suffix of `labels`, or nil for none.
    ///
    /// Walks from the longest candidate to the shortest so the first hit is
    /// the prevailing rule, which is what the list's "longest match wins"
    /// means. Exceptions are checked before wildcards at each length: an
    /// exception rule removes its own leftmost label, so `!www.ck` makes the
    /// suffix of `www.ck` just `ck` even though `*.ck` would have claimed
    /// both labels.
    private static func suffixLabelCount(_ labels: [String]) -> Int? {
        let t = tables
        guard !labels.isEmpty else { return nil }
        for start in 0..<labels.count {
            let candidate = labels[start...].joined(separator: ".")
            if t.exception.contains(candidate) {
                // Rule minus its leftmost label.
                return labels.count - start - 1
            }
            if t.exact.contains(candidate) {
                return labels.count - start
            }
            // A wildcard consumes exactly one label, so it only applies when
            // there is a label in front of the rule's body to consume.
            if start > 0 {
                let body = labels[start...].joined(separator: ".")
                if t.wildcard.contains(body) {
                    return labels.count - start + 1
                }
            }
        }
        return nil
    }

    /// Split `host` into subdomain, domain and public suffix.
    ///
    /// Case is folded and outer dots trimmed, matching `urlfeat.hosts`, which
    /// hands tldextract the result of its own `.lower().strip(".")`.
    ///
    /// Internal empty labels are KEPT, because tldextract keeps them:
    /// `dots..com` splits to `["dots", "", "com"]`, so the domain is the empty
    /// label and `dots` is the subdomain. Dropping them would read that host
    /// as `dots.com` and hand back a registered domain nobody registered,
    /// which on the override path means clearing a message on a domain that
    /// does not exist.
    public static func parse(_ host: String) -> Parts {
        var trimmed = Substring(host.lowercased())
        while trimmed.hasPrefix(".") { trimmed = trimmed.dropFirst() }
        while trimmed.hasSuffix(".") { trimmed = trimmed.dropLast() }
        let labels = trimmed
            .split(separator: ".", omittingEmptySubsequences: false)
            .map(String.init)
        guard !labels.isEmpty, !(labels.count == 1 && labels[0].isEmpty) else {
            return Parts(subdomain: "", domain: "", suffix: "")
        }

        guard let n = suffixLabelCount(labels), n > 0, n <= labels.count else {
            // Unknown TLD: no suffix, last label is the domain, rest subdomain.
            let domain = labels[labels.count - 1]
            let sub = labels.dropLast().joined(separator: ".")
            return Parts(subdomain: sub, domain: domain, suffix: "")
        }
        let suffix = labels.suffix(n).joined(separator: ".")
        let rest = labels.prefix(labels.count - n)
        guard let domain = rest.last else {
            // The host is nothing but a suffix, e.g. "com.au".
            return Parts(subdomain: "", domain: "", suffix: suffix)
        }
        let sub = rest.dropLast().joined(separator: ".")
        return Parts(subdomain: sub, domain: domain, suffix: suffix)
    }
}
