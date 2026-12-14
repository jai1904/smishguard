//
//  MemoryProbe.swift
//  SmishGuardCore
//
//  Reads this process's own memory accounting, so the Message Filter
//  extension can report the one number that would actually block a
//  transformer deployment: how much headroom it has.
//

import Foundation

#if canImport(Darwin)
import Darwin
#endif

#if os(iOS)
import os
#endif

/// A snapshot of what the kernel charges this process against its memory
/// limit.
///
/// The repo has asserted since the first commit that the extension runs with
/// "a tighter memory limit than the app" and has never measured either one.
/// This is the type that measures them. Both numbers come from the same
/// `task_info` call, so app and extension figures are directly comparable -
/// which matters, because the two processes' *footprints* are not: the app
/// carries SwiftUI and the extension does not.
public struct MemoryFootprint: Sendable, Equatable {

    /// Bytes charged against the limit right now. This is what jetsam counts.
    public let physFootprint: UInt64

    /// The high-water mark of `physFootprint` for this process. This is the
    /// number that gets a process killed, not the steady state: a 2.07 MB
    /// JSON parse can peak well above what it settles at, and the 7,315
    /// public-suffix rules and 66 brand regexes are built lazily on whichever
    /// call first parses a host. A steady-state reading taken after both
    /// would miss them; the peak does not.
    public let peak: Int64

    /// Bytes remaining before this process hits its limit, or `nil` when the
    /// kernel returned a `task_vm_info` older than REV4, which does not carry
    /// the field. `nil` and `0` mean very different things - "could not be
    /// read" against "at the limit" - so they are not collapsed. A short
    /// struct leaves the field zeroed, which would otherwise read as the
    /// latter.
    public let limitBytesRemaining: UInt64?

    /// `os_proc_available_memory()`, kept only as a cross-check on
    /// `limitBytesRemaining`; the two are documented to be the same quantity.
    /// Its header says it returns 0 "if the calling process is not an app, or
    /// the calling process exceeds its memory limit", so a zero here is a
    /// fact about the API's scope and not a bug. `nil` off iOS, where the
    /// symbol does not exist.
    public let availableMemory: UInt64?

    /// The process's memory limit, when it can be derived.
    ///
    /// This is the quantity the open question is about, and it is not
    /// directly readable: the kernel reports the footprint and the remainder,
    /// so the limit is their sum.
    ///
    /// `nil` when the remainder is zero, which is NOT the same as a limit
    /// equal to the current footprint. A zero is ambiguous between "no dirty
    /// memory limit applies to this process" - what macOS reports, verified
    /// by running this on the Mac, where it returns 0 against a 1.6 MB
    /// footprint - and "this process is exactly at its limit". The second
    /// case is unobservable in practice because such a process is about to be
    /// killed, so treating a zero as a real limit would only ever publish the
    /// first case as a fake number. It is reported as unknown instead.
    public var limit: UInt64? {
        guard let remaining = limitBytesRemaining, remaining > 0 else { return nil }
        return physFootprint &+ remaining
    }

    /// Headroom against the peak rather than the current footprint, because
    /// the peak is what the process would have been killed for.
    public var headroomFromPeak: Int64? {
        guard let limit else { return nil }
        return Int64(bitPattern: limit) - peak
    }

    public init(physFootprint: UInt64, peak: Int64,
                limitBytesRemaining: UInt64?, availableMemory: UInt64?) {
        self.physFootprint = physFootprint
        self.peak = peak
        self.limitBytesRemaining = limitBytesRemaining
        self.availableMemory = availableMemory
    }
}

extension MemoryFootprint {

    /// Read the current process's accounting, or `nil` if `task_info` fails.
    ///
    /// Returning `nil` rather than zeros is deliberate: a failed read and a
    /// process using no memory are not the same claim, and zeros would be
    /// logged as though they were measured.
    public static func current() -> MemoryFootprint? {
        #if canImport(Darwin)
        var info = task_vm_info_data_t()
        // TASK_VM_INFO_COUNT and the TASK_VM_INFO_REVn_COUNT macros are cast
        // expressions, which do not import into Swift, so the count is
        // computed from the struct instead.
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)

        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return nil }

        // `limit_bytes_remaining` arrived in REV4. An older kernel returns a
        // smaller count and leaves the field zeroed, which would read as "no
        // headroom left" rather than "not reported", so check the count
        // actually reaches the field before trusting it.
        var remaining: UInt64?
        if let offset = MemoryLayout<task_vm_info_data_t>
            .offset(of: \.limit_bytes_remaining) {
            let neededBytes = offset + MemoryLayout<UInt64>.size
            let returnedBytes = Int(count) * MemoryLayout<natural_t>.size
            if returnedBytes >= neededBytes {
                remaining = info.limit_bytes_remaining
            }
        }

        var available: UInt64?
        #if os(iOS)
        available = UInt64(os_proc_available_memory())
        #endif

        return MemoryFootprint(
            physFootprint: UInt64(info.phys_footprint),
            peak: info.ledger_phys_footprint_peak,
            limitBytesRemaining: remaining,
            availableMemory: available)
        #else
        return nil
        #endif
    }

    /// Bytes as whole MB, for logs and for a UI row. Deliberately coarse:
    /// quoting a footprint to the byte would imply a stability these numbers
    /// do not have, since any other thread can move them between the read and
    /// the print.
    public static func mb(_ bytes: UInt64) -> Double {
        Double(bytes) / (1024 * 1024)
    }

    public static func mb(_ bytes: Int64) -> Double {
        Double(bytes) / (1024 * 1024)
    }

    /// A one-line form for the unified log. Numbers only - no paths, no
    /// message text, nothing derived from a scored body.
    public var logLine: String {
        var s = String(format: "footprint=%.2fMB peak=%.2fMB",
                       Self.mb(physFootprint), Self.mb(peak))
        switch limitBytesRemaining {
        case .none:            s += " remaining=unreported"
        case .some(0):         s += " remaining=0(no-limit-or-at-limit)"
        case .some(let r):     s += String(format: " remaining=%.2fMB", Self.mb(r))
        }
        if let limit {
            s += String(format: " limit=%.2fMB", Self.mb(limit))
        } else {
            s += " limit=unknown"
        }
        if let availableMemory {
            s += String(format: " os_avail=%.2fMB", Self.mb(availableMemory))
        }
        return s
    }
}
