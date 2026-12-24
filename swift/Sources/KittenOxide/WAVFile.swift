import Foundation

/// A WAV file that is being written: mono, 16 bits, with the same bytes as `audio::wav` in rust/src/audio.rs.
///
/// Until it replaces the target, it is in a temporary folder that the system chooses, on the same volume. In the folder
/// of the target, a sandboxed Mac app may only write the file that the user has chosen there.
///
/// One call at a time. At the end, `complete` and then `replaceTarget`, or `discard` at any time. All throw
/// ``KittenError/storage(_:)``.
final class WAVFile: @unchecked Sendable {
    /// The format counts bytes in 32 bits, and with them 36 of the header. Enough for 24 hours.
    static let mostBytes = Int(UInt32.max) - 36

    private let target: URL
    /// The temporary folder, with only this file in it.
    private let folder: URL
    private var partial: URL { Self.partial(in: folder) }
    private let mostBytes: Int
    /// Files can be slow, so they must not hold up Swift's shared threads.
    private let queue: DispatchQueue
    private let handle: FileHandle
    /// Of the samples. On the queue only.
    private var bytes = 0

    init(replacing target: URL, mostBytes: Int = mostBytes) async throws {
        let queue = DispatchQueue(label: "KittenOxide.save", qos: .userInitiated)
        (folder, handle) = try await Self.run(on: queue) {
            guard target.isFileURL else { throw KittenError.storage("\(target) is not a file URL") }
            // Otherwise only the end would tell, after all the computing.
            var info = stat()
            if stat(target.path, &info) == 0, info.st_mode & S_IFMT == S_IFDIR { throw POSIXError(.EISDIR) }
            if stat(target.deletingLastPathComponent().path, &info) != 0, [ENOENT, ENOTDIR].contains(errno) {
                throw POSIXError.last
            }
            let folder = try FileManager.default.url(
                for: .itemReplacementDirectory, in: .userDomainMask, appropriateFor: target, create: true)
            do {
                let descriptor = open(Self.partial(in: folder).path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0o666)
                guard descriptor >= 0 else { throw POSIXError.last }
                let handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
                try handle.write(contentsOf: Self.header(bytes: 0))
                return (folder, handle)
            } catch {
                try? FileManager.default.removeItem(at: folder)
                throw error
            }
        }
        (self.target, self.mostBytes, self.queue) = (target, mostBytes, queue)
    }

    func append(_ samples: [Float]) async throws {
        try await Self.run(on: queue) { [self] in
            let new = samples.count * MemoryLayout<Int16>.size
            guard new <= mostBytes - bytes else {
                throw KittenError.storage("The speech is too long for a WAV file, which holds 4 GB or 24 hours.")
            }
            try handle.write(contentsOf: samples.map { Self.pcm($0).littleEndian }.withUnsafeBytes { Data($0) })
            bytes += new
        }
    }

    /// Fills in the sizes, and writes everything to the disk.
    func complete() async throws {
        try await Self.run(on: queue) { [self] in
            try handle.seek(toOffset: 0)
            try handle.write(contentsOf: Self.header(bytes: UInt32(bytes)))
            try handle.synchronize()
            try handle.close()
        }
    }

    /// Puts the complete file in the place of the target, at once or not at all.
    func replaceTarget() async throws {
        try await Self.run(on: queue) { [self] in
            guard rename(partial.path, target.path) == 0 else { throw POSIXError.last }
            try? FileManager.default.removeItem(at: folder)
        }
    }

    func discard() async {
        try? await Self.run(on: queue) { [self] in
            try? handle.close()
            try? FileManager.default.removeItem(at: folder)
        }
    }

    private static func partial(in folder: URL) -> URL { folder.appendingPathComponent("speech.wav") }

    private static func run<T: Sendable>(
        on queue: DispatchQueue, _ work: @escaping @Sendable () throws -> T
    ) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            queue.async {
                continuation.resume(with: Result(catching: work).mapError {
                    $0 as? KittenError ?? .storage($0.localizedDescription)
                })
            }
        }
    }

    /// Rounds halves away from zero. What does not fit becomes the nearest number, and NaN becomes silence.
    private static func pcm(_ sample: Float) -> Int16 {
        let scaled = (sample * 32767).rounded()
        return scaled.isNaN ? 0 : Int16(min(max(scaled, -32768), 32767))
    }

    private static func header(bytes: UInt32) -> Data {
        let rate = UInt32(KittenTTS.sampleRate)
        var data = Data("RIFF".utf8)
        func add(_ number: some FixedWidthInteger) {
            withUnsafeBytes(of: number.littleEndian) { data.append(contentsOf: $0) }
        }
        add(36 + bytes)
        data += Data("WAVEfmt ".utf8)
        add(UInt32(16))
        add(UInt16(1)) // PCM
        add(UInt16(1)) // channels
        add(rate)
        add(rate * 2) // bytes per second
        add(UInt16(2)) // bytes per sample
        add(UInt16(16)) // bits per sample
        data += Data("data".utf8)
        add(bytes)
        return data
    }
}
