import Foundation
import Testing
@testable import KittenOxide

extension AllTests { @Suite struct SaveTests {
    let folder = Folder()
    var target: URL { folder.url.appendingPathComponent("speech.wav") }

    // MARK: The file

    /// Computed by hand, from what `audio::wav` in rust/src/audio.rs does.
    @Test func sameBytesAsRust() async throws {
        try makeFolder()
        let file = try await WAVFile(replacing: target)
        // In two parts, and 1.5 steps are rounded away from zero.
        try await file.append([0, 1, -1, 2, -2, 0.5])
        try await file.append([1.5 / 32767, -1.5 / 32767, .nan, .infinity, -.infinity])
        let temporary = try #require(temporaryFile())
        try await file.complete()
        #expect(folder.names("") == [])
        try await file.replaceTarget()
        #expect(try Data(contentsOf: target) == header(dataSize: 22) + Data([
            0x00, 0x00, 0xFF, 0x7F, 0x01, 0x80, 0xFF, 0x7F, 0x00, 0x80, 0x00, 0x40,
            0x02, 0x00, 0xFE, 0xFF, 0x00, 0x00, 0xFF, 0x7F, 0x00, 0x80,
        ]))
        #expect(folder.names("") == ["speech.wav"])
        expectGone(temporary)
    }

    @Test func tooLongForTheFormat() async throws {
        #expect(WAVFile.mostBytes == 4_294_967_259)
        try makeFolder()
        let file = try await WAVFile(replacing: target, mostBytes: 5)
        try await file.append([0, 0])
        await expectStorageError("4 GB") { try await file.append([0]) }
        let temporary = try #require(temporaryFile())
        await file.discard()
        #expect(folder.names("") == [])
        expectGone(temporary)
    }

    // MARK: Saving

    @Test func savesWhatStreamGives() async throws {
        try folder.write(Data("old".utf8), "speech.wav")
        let text = String(repeating: "One more sentence about the kitten and the moon. ", count: 20)
        let pieces = try speakWithTheCApi(text)
        try #require(pieces.count >= 2)
        let result = try await KittenTTS(pico()).save(text, to: target)
        let samples = pieces.joined().flatMap { sample in
            withUnsafeBytes(of: Int16((sample * 32767).rounded()).littleEndian, Array.init)
        }
        #expect(try Data(contentsOf: target) == header(dataSize: UInt32(samples.count)) + Data(samples))
        #expect(folder.names("") == ["speech.wav"])
        #expect(result.audio == .samples(samples.count / 2))
        #expect(result.firstAudio > .zero && result.computing > .zero)
    }

    @Test func voiceAndSpeed() async throws {
        try makeFolder()
        let tts = try await KittenTTS(pico())
        let slow = try await tts.save("Hello there.", to: target, voice: "OTIS", speed: 0.7)
        let fast = try await tts.save("Hello there.", to: target, voice: "otis", speed: 2)
        #expect(slow.audio > fast.audio)
        #expect(try Data(contentsOf: target).count == 44 + 2 * Int((fast.audio / .samples(1)).rounded()))
    }

    @Test func nothingToSay() async throws {
        try makeFolder()
        let result = try await KittenTTS(pico()).save("", to: target)
        #expect(try Data(contentsOf: target) == header(dataSize: 0))
        #expect(result == SpeechResult(audio: .zero, computing: .zero, firstAudio: .zero))
    }

    // MARK: Endings

    enum End: CaseIterable, Sendable { case stop, cancel, close, newSpeech }

    /// The first piece is in the temporary file by then, and the second is being computed.
    @Test(arguments: End.allCases) func leavesTheOldFileAlone(_ end: End) async throws {
        try folder.write(Data("old".utf8), "speech.wav")
        let tts = try await openSlow()
        let saving = Task { [target] in try await tts.save(slowText, to: target) }
        try await wait { try temporaryFile().map { try Data(contentsOf: $0).count > 44 } ?? false }
        let temporary = try #require(temporaryFile())
        try await Task.sleep(for: .milliseconds(20))
        #expect(folder.names("") == ["speech.wav"])
        #expect(folder.size("speech.wav") == 3)

        let start = ContinuousClock.now
        var next: Task<Void, any Error>?
        switch end {
        case .stop: tts.stop()
        case .cancel: saving.cancel()
        case .close: tts.close()
        case .newSpeech: next = Task { for try await _ in tts.stream("Hello there.") {} }
        }
        switch end {
        case .stop, .cancel: await #expect(throws: CancellationError.self) { try await saving.value }
        case .close: await #expect(throws: KittenError.closed) { try await saving.value }
        case .newSpeech: await #expect(throws: KittenError.replaced) { try await saving.value }
        }
        #expect(ContinuousClock.now - start < atOnce)
        #expect(folder.names("") == ["speech.wav"])
        expectGone(temporary)
        #expect(try Data(contentsOf: target) == Data("old".utf8))
        try await next?.value
    }

    /// The engine has given everything by then, but the file is not complete.
    @Test(arguments: End.allCases) func endsAfterTheLastPiece(_ end: End) async throws {
        let tts = try await KittenTTS(pico())
        let request = try await tts.engine.begin(text: "Hello there.", voice: nil, speed: 1)
        while try await tts.engine.next(request) != nil {}
        switch end {
        case .stop:
            tts.stop()
            #expect(throws: CancellationError.self) { try tts.engine.complete(request) }
        case .cancel:
            let task = Task {
                while !Task.isCancelled { await Task.yield() }
                try tts.engine.complete(request)
            }
            task.cancel()
            await #expect(throws: CancellationError.self) { try await task.value }
        case .close:
            tts.close()
            #expect(throws: KittenError.closed) { try tts.engine.complete(request) }
        case .newSpeech:
            _ = try await tts.engine.begin(text: "Hello there.", voice: nil, speed: 1)
            #expect(throws: KittenError.replaced) { try tts.engine.complete(request) }
        }
    }

    @Test func replacesTheCurrentSpeech() async throws {
        try makeFolder()
        let tts = try await KittenTTS(pico())
        var stream = tts.stream(slowText).makeAsyncIterator()
        #expect(try await stream.next() != nil)
        try await tts.save("Hello there.", to: target)
        await #expect(throws: KittenError.replaced) { try await stream.next() }
    }

    // MARK: Errors

    @Test func badInputDoesNotEndTheCurrentSpeech() async throws {
        try makeFolder()
        let tts = try await KittenTTS(pico())
        var stream = tts.stream(slowText).makeAsyncIterator()
        #expect(try await stream.next() != nil)
        await #expect(throws: KittenError.unknownVoice("nobody")) {
            try await tts.save("Hello there.", to: target, voice: "nobody")
        }
        await #expect(throws: KittenError.speedOutOfRange(5)) {
            try await tts.save("Hello there.", to: target, speed: 5)
        }
        #expect(folder.names("") == [])
        #expect(try await stream.next() != nil)
    }

    @Test func fileErrors() async throws {
        try folder.write(Data(), "folder/file")
        let tts = try await KittenTTS(pico())
        for name in ["missing/speech.wav", "folder", "folder/file/speech.wav"] {
            await expectStorageError { try await tts.save("Hi.", to: folder.url.appendingPathComponent(name)) }
        }
        let web = try #require(URL(string: "https://example.com\(target.path)"))
        await expectStorageError("not a file URL") { try await tts.save("Hi.", to: web) }
        #expect(folder.names("") == ["folder"])
        #expect(folder.names("folder") == ["file"])
        // Before anything is computed.
        await expectStorageError {
            try await WAVFile(replacing: folder.url.appendingPathComponent("missing/speech.wav"))
        }

        let path = folder.url.appendingPathComponent("folder").path
        try #require(chmod(path, 0o500) == 0)
        defer { chmod(path, 0o700) }
        await expectStorageError {
            try await tts.save("Hi.", to: folder.url.appendingPathComponent("folder/speech.wav"))
        }
        #expect(temporaryFile() == nil)
        // The engine is free again.
        try await tts.save("Hi.", to: target)
    }

    @Test func storageErrorsFitSavingAndDeleting() {
        #expect(KittenError.storage("The disk is full.").localizedDescription
            == "A file could not be written or deleted: The disk is full.")
    }

    // MARK: Helpers

    /// The temporary file that this process has open. The system does not let anyone list the folder that it is in.
    private func temporaryFile() -> URL? {
        (0..<1024).lazy.compactMap { (descriptor: Int32) -> URL? in
            var path = [UInt8](repeating: 0, count: Int(MAXPATHLEN))
            guard fcntl(descriptor, F_GETPATH, &path) == 0 else { return nil }
            let url = URL(fileURLWithPath: String(decoding: path.prefix { $0 != 0 }, as: UTF8.self))
            return url.lastPathComponent == "speech.wav" ? url : nil
        }.first
    }

    /// Neither the file nor its folder.
    private func expectGone(_ file: URL) {
        #expect(!FileManager.default.fileExists(atPath: file.deletingLastPathComponent().path))
    }

    private func makeFolder() throws {
        try FileManager.default.createDirectory(at: folder.url, withIntermediateDirectories: true)
    }

    private func expectStorageError(_ part: String = "", _ work: () async throws -> Any) async {
        await #expect {
            _ = try await work()
        } throws: { error in
            guard case .storage(let message)? = error as? KittenError else { return false }
            return !message.isEmpty && (part.isEmpty || message.contains(part))
        }
    }

    private func header(dataSize: UInt32) -> Data {
        func bytes(_ number: UInt32) -> [UInt8] { withUnsafeBytes(of: number.littleEndian, Array.init) }
        return Data("RIFF".utf8) + bytes(36 + dataSize) + Data("WAVEfmt ".utf8) + Data([
            16, 0, 0, 0, // the size of what follows
            1, 0, 1, 0, // PCM, one channel
            0xC0, 0x5D, 0, 0, 0x80, 0xBB, 0, 0, // 24,000 samples and 48,000 bytes per second
            2, 0, 16, 0, // 2 bytes and 16 bits per sample
        ]) + Data("data".utf8) + bytes(dataSize)
    }
} }
