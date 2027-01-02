import Bokbok
import Foundation

public final class LibraryEngines: Engines {
    /// The folder with Pico's files, in tests. Nil: they are in the app.
    private let pico: URL?
    private var open: LibraryEngine?
    /// The end of the latest call: each waits for the one before, so that two never open two engines.
    private var last: Task<Void, Never>?

    public convenience init() { self.init(pico: nil) }
    init(pico: URL?) { self.pico = pico }
    /// Whether this device can run Chatterbox.
    nonisolated public static var hasChatterbox: Bool { ChatterboxTTS.isSupported }

    public func engine(for voice: Voice, options: EngineOptions) async throws -> any SpeechEngine {
        try await inTurn { () -> Result<LibraryEngine, any Error> in
            do { return .success(try await self.opened(voice, options)) } catch { return .failure(fault(error)) }
        }.get()
    }

    public func close() async { await inTurn { self.shut() } }

    public func forget(_ voice: Voice) async {
        await inTurn {
            await self.open?.remove(voice)
            // The library names these files after the sound of a voice, not after its name. It is only a cache.
            try? FileManager.default.removeItem(at: preparedVoices())
        }
    }

    private func inTurn<T: Sendable>(_ work: @escaping () async -> T) async -> T {
        let before = last
        let task = Task {
            await before?.value
            return await work()
        }
        last = Task { _ = await task.value }
        return await task.value
    }

    private func shut() {
        open?.close()
        open = nil
    }

    private func opened(_ voice: Voice, _ options: EngineOptions) async throws -> LibraryEngine {
        var key = Key(model: voice.model)
        if voice.model.engine == .chatterbox {
            // An own voice is truest to the person with the slowest method.
            key.method = voice.isOwn ? .original : options.method
            key.watermark = options.watermark
        }
        if open?.key != key {
            shut()
            open = LibraryEngine(key, try await make(key))
        }
        let engine = open!
        if voice.isOwn { try await engine.add(voice) }
        return engine
    }

    /// Without the network: only what is on the device already.
    private func make(_ key: Key) async throws -> TTS {
        let model: BokbokModel
        switch key.model {
        case .chatterbox, .turbo:
            let model = key.model == .turbo ? ChatterboxModel.turbo : .nano
            guard ChatterboxTTS.isSupported else { throw EngineFault.unsupported }
            guard model.isDownloaded() else { throw EngineFault.missing }
            let method: ChatterboxMethod = switch key.method! {
            case .fast: .fast
            case .balanced: .balanced
            case .original: .original
            }
            #if os(macOS)
            let threads = 4
            #else
            let threads = 2
            #endif
            return .chatterbox(try await ChatterboxTTS(
                try await model.download(), method: method, watermark: key.watermark, threads: threads,
                managesAudioSession: false))
        case .pico: model = .pico
        case .nano: model = .nano
        case .mini: model = .mini
        case .kokoro: model = .kokoro
        }
        let files: BokbokModelFiles
        if model == .pico {
            files = try pico.map { BokbokModelFiles(url: $0.appending(path: "pico")) } ?? model.bundled()
        } else {
            guard model.isDownloaded() else { throw EngineFault.missing }
            files = try await model.download()
        }
        return .bokbok(try await BokbokTTS(files, threads: 2, managesAudioSession: false))
    }
}

/// What an engine is opened with. Another one needs another engine.
private struct Key: Equatable {
    var model: Model
    var method: Method?
    var watermark = false
}

private enum TTS {
    case bokbok(BokbokTTS)
    case chatterbox(ChatterboxTTS)
}

private final class LibraryEngine: SpeechEngine {
    let key: Key
    private let tts: TTS
    /// The own voices that this engine has been given. The library forgets them when it is closed.
    private var added: Set<String> = []
    /// Counts what ends a text. The library begins one only with its first piece, so an old one could end a newer one.
    private(set) var newest = 0

    init(_ key: Key, _ tts: TTS) { (self.key, self.tts) = (key, tts) }

    func speak(_ text: String, voice: Voice, speed: Double) -> any PieceSource {
        newest += 1
        let stream = switch tts {
        case .bokbok(let tts): tts.stream(text, voice: voice.name, speed: Float(speed))
        case .chatterbox(let tts): tts.stream(text, voice: voice.name)
        }
        return Source(stream, text, self)
    }

    func add(_ voice: Voice) async throws {
        guard case .chatterbox(let tts) = tts, !added.contains(voice.name) else { return }
        let file = URL.applicationSupportDirectory.appending(path: "Bokbok/voices").appending(path: voice.file!)
        guard FileManager.default.fileExists(atPath: file.path) else { throw EngineFault.missing }
        try await tts.addVoice(file)
        added.insert(voice.name)
    }

    func remove(_ voice: Voice) async {
        guard case .chatterbox(let tts) = tts, added.remove(voice.name) != nil else { return }
        // Before the library, which would let a text with this voice look finished.
        newest += 1
        try? await tts.removeVoice(voice.name)
    }

    func close() {
        newest += 1
        switch tts {
        case .bokbok(let tts): tts.close()
        case .chatterbox(let tts): tts.close()
        }
    }
}

private final class Source: PieceSource {
    private var pieces: SpeechStream.AsyncIterator
    private let text: String
    private let engine: LibraryEngine
    private let number: Int
    /// Where the latest word began, as the library counts and in UTF-16. The next is counted from there.
    private var place: (index: String.Index, offset: Int)

    init(_ stream: SpeechStream, _ text: String, _ engine: LibraryEngine) {
        pieces = stream.makeAsyncIterator()
        (self.text, self.engine, number) = (text, engine, engine.newest)
        place = (text.startIndex, 0)
    }

    func next() async throws -> Piece? {
        if number != engine.newest { throw EngineFault.replaced }
        let piece: SpeechPiece?
        do {
            // Safe, as it is asked for one piece at a time; the library does not say that it may be sent.
            nonisolated(unsafe) var pieces = pieces
            piece = try await pieces.next()
            self.pieces = pieces
        } catch {
            throw fault(error)
        }
        if number != engine.newest { throw EngineFault.replaced }
        return piece.map { Piece($0.samples, $0.words.map(word)) }
    }

    private func word(_ spoken: SpokenWord) -> Word {
        let units = text.utf16
        place.offset += units.distance(from: place.index, to: spoken.source.lowerBound)
        place.index = spoken.source.lowerBound
        let length = units.distance(from: spoken.source.lowerBound, to: spoken.source.upperBound)
        return Word(place.offset..<place.offset + length, sample(spoken.start), sample(spoken.end))
    }

    private func sample(_ time: Duration) -> Int {
        let (seconds, attoseconds) = time.components
        return Int(((Double(seconds) + Double(attoseconds) * 1e-18) * Double(sampleRate)).rounded())
    }
}

private nonisolated func fault(_ error: any Error) -> any Error {
    if error is CancellationError || error is EngineFault { return error }
    guard let error = error as? BokbokError else { return EngineFault.other }
    switch error {
    case .modelMissing: return EngineFault.missing
    case .modelDamaged: return EngineFault.damaged
    case .replaced, .closed: return EngineFault.replaced
    case .unknownVoice, .speedOutOfRange, .interrupted, .audioOutput, .download, .storage, .recording, .engine,
         .acceleratorFailed:
        return EngineFault.other
    @unknown default: return EngineFault.other
    }
}

/// Where the library keeps what it computes of voices: as its `ChatterboxNative.preparedVoices`.
private nonisolated func preparedVoices() -> URL {
    var folder = URL.applicationSupportDirectory
    #if os(macOS)
    folder.append(path: Bundle.main.bundleIdentifier ?? ProcessInfo.processInfo.processName)
    #endif
    return folder.appending(path: "bokbok-chatterbox-voices")
}
