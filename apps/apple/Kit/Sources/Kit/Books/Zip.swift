import Compression
import Foundation
import zlib

/// Reads a ZIP file: stored and deflated entries, with their checksums.
nonisolated public struct ZipArchive {
    private struct Entry {
        var flags, method: Int
        var crc, packed, size, offset: Int
    }
    private struct Damaged: Error {}

    private let bytes: Data
    private var entries: [String: Entry] = [:]
    private var order: [String] = []

    /// Throws if it is not one.
    public init(_ file: URL) throws {
        bytes = try Data(contentsOf: file, options: .mappedIfSafe)
        // The end record is 22 bytes and a comment of at most 65 535.
        guard bytes.count >= 22 else { throw Damaged() }
        let last = bytes.count - 22
        var end: Int?
        for at in stride(from: last, through: max(0, last - 65_535), by: -1)
        where number(at, 4) == 0x0605_4b50 && at + 22 + (number(at + 20, 2) ?? 0) <= bytes.count {
            end = at
            break
        }
        guard let end, let count = number(end + 10, 2), let start = number(end + 16, 4) else { throw Damaged() }
        // All ones stands for ZIP64, which no book needs.
        guard count != 0xFFFF, start != 0xFFFF_FFFF else { throw Damaged() }
        var at = start
        for _ in 0..<count {
            guard number(at, 4) == 0x0201_4b50,
                  let flags = number(at + 8, 2), let method = number(at + 10, 2), let crc = number(at + 16, 4),
                  let packed = number(at + 20, 4), let size = number(at + 24, 4), let length = number(at + 28, 2),
                  let extra = number(at + 30, 2), let comment = number(at + 32, 2), let offset = number(at + 42, 4),
                  let raw = slice(at + 46, length),
                  packed != 0xFFFF_FFFF, size != 0xFFFF_FFFF, offset != 0xFFFF_FFFF
            else { throw Damaged() }
            let name = String(data: raw, encoding: .utf8) ?? String(data: raw, encoding: .isoLatin1) ?? ""
            if entries[name] == nil {
                entries[name] = Entry(flags: flags, method: method, crc: crc, packed: packed, size: size, offset: offset)
                order.append(name)
            }
            at += 46 + length + extra + comment
        }
    }

    public var names: [String] { order }

    /// Nil if it is not there, damaged, encrypted or larger than `limit` bytes.
    public func data(_ name: String, limit: Int = 50_000_000) -> Data? {
        guard let entry = entries[name], entry.flags & 1 == 0, entry.size <= limit,
              number(entry.offset, 4) == 0x0403_4b50,
              let length = number(entry.offset + 26, 2), let extra = number(entry.offset + 28, 2),
              let packed = slice(entry.offset + 30 + length + extra, entry.packed)
        else { return nil }
        let plain: Data
        switch entry.method {
        case 0: plain = Data(packed)
        case 8:
            guard let inflated = inflate(packed, entry.size) else { return nil }
            plain = inflated
        default: return nil
        }
        guard plain.count == entry.size else { return nil }
        let sum = plain.withUnsafeBytes { crc32(0, $0.bindMemory(to: Bytef.self).baseAddress, uInt($0.count)) }
        return sum == uLong(entry.crc) ? plain : nil
    }

    private func inflate(_ packed: Data, _ size: Int) -> Data? {
        // One byte more than expected shows an entry that holds more than it says.
        var plain = Data(count: size + 1)
        let written = plain.withUnsafeMutableBytes { target in
            packed.withUnsafeBytes { source in
                guard let to = target.bindMemory(to: UInt8.self).baseAddress,
                      let from = source.bindMemory(to: UInt8.self).baseAddress else { return 0 }
                return compression_decode_buffer(to, size + 1, from, source.count, nil, COMPRESSION_ZLIB)
            }
        }
        return written == size ? plain.prefix(size) : nil
    }

    private func slice(_ offset: Int, _ count: Int) -> Data? {
        guard offset >= 0, count >= 0, offset <= bytes.count - count else { return nil }
        return bytes[bytes.startIndex + offset..<bytes.startIndex + offset + count]
    }

    /// Little-endian, of `count` bytes.
    private func number(_ offset: Int, _ count: Int) -> Int? {
        slice(offset, count)?.reversed().reduce(0) { $0 << 8 | Int($1) }
    }
}
