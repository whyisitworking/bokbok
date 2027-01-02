import AVFAudio
import Foundation

nonisolated public func audioWriter(_ file: URL, m4a: Bool) throws -> any AudioWriter {
    m4a ? try M4aWriter(file) : try WavWriter(file)
}

nonisolated private final class WavWriter: AudioWriter {
    private static let header = 44
    private let file: FileHandle
    private var bytes = 0

    init(_ url: URL) throws {
        try Data().write(to: url)
        file = try FileHandle(forWritingTo: url)
        try file.write(contentsOf: header())
    }

    func write(_ samples: [Int16]) throws {
        // The sizes in the header have 32 bits.
        guard bytes + samples.count * 2 <= Int(UInt32.max) - Self.header else { throw CocoaError(.fileWriteOutOfSpace) }
        // Apple's processors are little-endian, as the file is.
        try file.write(contentsOf: samples.withUnsafeBytes { Data($0) })
        bytes += samples.count * 2
    }

    func finish() throws {
        try file.seek(toOffset: 0)
        try file.write(contentsOf: header())
        try file.close()
    }

    private func header() -> Data {
        var data = Data(capacity: Self.header)
        func text(_ value: String) { data.append(contentsOf: value.utf8) }
        func number<T: FixedWidthInteger>(_ value: T) { withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) } }
        text("RIFF")
        number(UInt32(Self.header - 8 + bytes))
        text("WAVEfmt ")
        number(UInt32(16))
        number(UInt16(1))  // PCM
        number(UInt16(1))  // one channel
        number(UInt32(sampleRate))
        number(UInt32(sampleRate * 2))
        number(UInt16(2))
        number(UInt16(16))
        text("data")
        number(UInt32(bytes))
        return data
    }
}

/// AAC-LC. `AVAudioFile` writes the encoder's priming into the file, so nothing is lost or moved at either end.
nonisolated private final class M4aWriter: AudioWriter {
    private let url: URL
    private var file: AVAudioFile?
    private var samples = 0

    init(_ url: URL) throws {
        self.url = url
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: sampleRate, AVNumberOfChannelsKey: 1,
            // The most that the system's encoder takes for one channel at 24 kHz.
            AVEncoderBitRateKey: 64_000,
        ]
        file = try seeingFull(url) {
            try AVAudioFile(forWriting: url, settings: settings, commonFormat: .pcmFormatInt16, interleaved: true)
        }
    }

    func write(_ new: [Int16]) throws {
        guard let file, !new.isEmpty else { return }
        guard let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(new.count)),
            let channel = buffer.int16ChannelData?[0]
        else { throw CocoaError(.fileWriteUnknown) }
        new.withUnsafeBufferPointer { channel.update(from: $0.baseAddress!, count: $0.count) }
        buffer.frameLength = AVAudioFrameCount(new.count)
        try seeingFull(url) { try file.write(from: buffer) }
        samples += new.count
    }

    func finish() throws {
        // Closing completes the file, and does not say if it could not. So it is read again.
        file = nil
        try seeingFull(url) {
            guard try AVAudioFile(forReading: url).length >= samples else { throw CocoaError(.fileWriteUnknown) }
        }
    }
}

/// The audio system hides that the device is full, so the free space tells.
nonisolated private func seeingFull<T>(_ file: URL, _ work: () throws -> T) throws -> T {
    do {
        return try work()
    } catch {
        let volume = try? FileManager.default.attributesOfFileSystem(forPath: file.deletingLastPathComponent().path)
        if let free = volume?[.systemFreeSize] as? Int, free < 5_000_000 { throw CocoaError(.fileWriteOutOfSpace) }
        throw error
    }
}
