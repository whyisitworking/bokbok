import Foundation

/// The sound of one text, in a file. For any thread. The file is gone when this is closed.
nonisolated public final class SoundStore: MadeSound, @unchecked Sendable {
    nonisolated private struct Entry {
        /// Where the parts are in the file, in bytes, and how many samples each has.
        var parts: [(offset: Int, count: Int)] = []
        var words: [Word] = []
        var isComplete = false
        var size: Int { parts.reduce(0) { $0 + $1.count } }
    }

    public let sentences: Int
    private let file: FileHandle
    /// Guards the index and the file.
    private let lock = NSLock()
    private var entries: [Int: Entry] = [:]
    /// In bytes.
    private var end = 0
    private var isClosed = false

    public init(_ file: URL, sentences: Int) throws {
        try Data().write(to: file)
        self.file = try FileHandle(forUpdating: file)
        self.sentences = sentences
        // Unlinked while open, so that nothing stays behind after a crash.
        unlink(file.path)
    }

    /// Ignores parts of a sentence that is complete. Throws the system's error if the device is full, and has then added nothing.
    public func add(_ part: Part) throws {
        try lock.withLock {
            var entry = entries[part.sentence] ?? Entry()
            if isClosed || entry.isComplete { return }
            // The index changes only after the whole write. arm64 is little-endian, as the file has to be.
            try part.samples.withUnsafeBytes { bytes in
                var done = 0
                while done < bytes.count {
                    let written = pwrite(file.fileDescriptor, bytes.baseAddress! + done, bytes.count - done, off_t(end + done))
                    if written < 0, errno == EINTR { continue }
                    guard written > 0 else { throw failure(written, else: .ENOSPC) }
                    done += written
                }
            }
            entry.parts.append((end, part.samples.count))
            entry.words += part.words
            entry.isComplete = part.isComplete
            entries[part.sentence] = entry
            end += part.samples.count * 2
        }
    }

    /// Forgets the sound of sentences that are not complete.
    public func dropIncomplete() {
        lock.withLock { entries = entries.filter { $0.value.isComplete } }
    }

    /// The first sentence from here on that is not complete. ``sentences`` if there is none.
    public func firstMissing(from sentence: Int) -> Int {
        lock.withLock { (min(sentence, sentences)..<sentences).first { entries[$0]?.isComplete != true } ?? sentences }
    }

    public func isComplete(_ sentence: Int) -> Bool { lock.withLock { entries[sentence]?.isComplete == true } }

    public func size(_ sentence: Int) -> Int { lock.withLock { entries[sentence]?.size ?? 0 } }

    public func read(_ sentence: Int, from: Int, count: Int) throws -> [Int16] {
        try lock.withLock {
            guard !isClosed, let entry = entries[sentence] else { return [] }
            let total = max(min(count, entry.size - from), 0)
            return try [Int16](unsafeUninitializedCapacity: total) { buffer, filled in
                let bytes = UnsafeMutableRawBufferPointer(buffer)
                var skip = from
                var done = 0
                for part in entry.parts {
                    var at = part.offset + min(skip, part.count) * 2
                    var left = min(max(part.count - skip, 0) * 2, bytes.count - done)
                    skip = max(skip - part.count, 0)
                    while left > 0 {
                        let got = pread(file.fileDescriptor, bytes.baseAddress! + done, left, off_t(at))
                        if got < 0, errno == EINTR { continue }
                        guard got > 0 else { throw failure(got, else: .EIO) }
                        (at, left, done) = (at + got, left - got, done + got)
                    }
                }
                filled = total
            }
        }
    }

    public func words(_ sentence: Int) -> [Word] { lock.withLock { entries[sentence]?.words ?? [] } }

    public func close() {
        lock.withLock {
            if isClosed { return }
            isClosed = true
            entries = [:]
            try? file.close()
        }
    }

    /// `errno` says why only if the call returned less than 0.
    private func failure(_ result: Int, else other: POSIXErrorCode) -> POSIXError {
        POSIXError(result < 0 ? POSIXErrorCode(rawValue: errno) ?? other : other)
    }
}
