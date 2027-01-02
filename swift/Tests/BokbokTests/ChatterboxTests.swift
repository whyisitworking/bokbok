import CryptoKit
import Foundation
import Testing
@testable import Bokbok

/// The recordings are speech of the model's own voice, never of a person.
extension AllTests { @Suite struct ChatterboxTests {
    let folder = Folder()
    private var prepared: URL { folder.url.appendingPathComponent("prepared") }

    // MARK: Speaking

    @Test(.needsChatterbox) func speaksWithWords() async throws {
        let output = FakeOutput()
        let tts = try await open { output }
        #expect(tts.voices == ChatterboxModel.nano.voices.map(\.name))
        let (text, log) = ("🙂 It cost $5, and the cafe\u{301} was full.", WordLog())
        let result = try await tts.speak(text, onWord: log.add)
        #expect(result.audio > .seconds(1) && result.audio == .samples(output.samples))
        #expect(result.computing > .zero && result.firstAudio > .zero)
        let read = log.all.map { String(text[$0.source]) }
        #expect(read.joined(separator: " ").hasSuffix("It cost $5, and the cafe\u{301} was full."), "\(read)")
        #expect(log.all.allSatisfy { $0.start <= $0.end && $0.end <= result.audio })
        #expect(tts.state == .idle)

        // What was computed of the voice is there for the next time, and goes into no backup.
        let kept = folder.names("prepared")
        #expect(kept.count == 1 && kept[0].hasSuffix(".prefix"))
        #expect(try prepared.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup == true)
        try folder.write(Data(count: 1), "prepared/494047232-1/1.prefix") // as version 0.2.0
        _ = try await open()
        #expect(folder.names("prepared") == kept)
    }

    @Test(.needsChatterbox) func theSeedAndTheSamplingMatter() async throws {
        let tts = try await open()
        let usual = try await samples(tts.stream(sentence))
        #expect(usual.contains { abs($0) > 0.05 })
        #expect(try await samples(tts.stream(sentence, seed: 1)) != usual)
        #expect(try await samples(tts.stream(sentence, sampling: ChatterboxSampling(temperature: 0.3))) != usual)
        // Neither is kept for the next text.
        #expect(try await samples(tts.stream(sentence)) == usual)
        let same = ChatterboxSampling(temperature: 0.8, topP: 0.95, topK: 1000, repetitionPenalty: 1.2)
        #expect(try await samples(tts.stream(sentence, voice: "ORIGINAL", sampling: same, seed: 0)) == usual)
        let file = folder.url.appendingPathComponent("speech.wav")
        #expect(try await tts.save(sentence, to: file).audio == .samples(usual.count))
    }

    @Test(.needsChatterbox) func wrongSettingsAreRefused() async throws {
        let tts = try await open()
        for wrong in [
            ChatterboxSampling(temperature: 0), ChatterboxSampling(temperature: .nan), ChatterboxSampling(topP: 0),
            ChatterboxSampling(topP: 1.1), ChatterboxSampling(topK: 0), ChatterboxSampling(topK: -1),
            ChatterboxSampling(repetitionPenalty: 0),
        ] {
            await expectEngineError { try await tts.speak(sentence, sampling: wrong) }
        }
        await #expect(throws: BokbokError.unknownVoice("nobody")) { try await tts.speak(sentence, voice: "nobody") }
        #expect(try await !samples(tts.stream(sentence)).isEmpty)
        tts.close()
        await #expect(throws: BokbokError.closed) { try await tts.speak(sentence) }
        await #expect(throws: BokbokError.closed) { try await tts.removeVoice("me") }
    }

    // MARK: The GPU

    @Test(.needsChatterbox, .enabled(if: hasGPU)) func theGPUSpeaks() async throws {
        let onCPU = try await samples(open().stream(sentence))
        let tts = try await open(accelerator: .gpu)
        #expect(tts.accelerator == .gpu && tts.acceleratorProblem == nil)
        let onGPU = try await samples(tts.stream(sentence))
        #expect(tts.accelerator == .gpu && tts.acceleratorProblem == nil)
        try #require(onGPU.count == onCPU.count && !onGPU.isEmpty)
        #expect(onGPU != onCPU, "one can tell who spoke")
        // Not sample by sample, as the phases may differ: the loudness of every 20 ms.
        func levels(_ samples: [Float]) -> [Double] {
            stride(from: 0, to: samples.count - 480, by: 480).map { start in
                10 * log10(samples[start..<start + 480].reduce(1e-6) { $0 + Double($1 * $1) } / 480)
            }
        }
        let differences = zip(levels(onCPU), levels(onGPU)).map { abs($0 - $1) }
        #expect(differences.reduce(0, +) / Double(differences.count) < 0.5)
    }

    @Test(.needsChatterbox, .enabled(if: !hasGPU)) func withoutAGPUItSaysWhy() async throws {
        await #expect(throws: BokbokError.self) { _ = try await open(accelerator: .gpu) }
        let tts = try await open(accelerator: .gpu, cpuFallback: true)
        #expect(tts.accelerator == .cpu && tts.acceleratorProblem?.isEmpty == false)
        try await tts.use(.cpu)
        #expect(tts.acceleratorProblem == nil)
    }

    /// With an added voice: the change must not go back to the first.
    @Test(.needsChatterbox, .enabled(if: hasGPU)) func changesInTheMiddleOfAText() async throws {
        let file = folder.url.appendingPathComponent("me.cbv")
        try await makeVoice(try await recording.value, name: "Me", to: file)
        let text = twoPieces + " " + twoPieces
        let tts = try await open()
        try await tts.addVoice(file)
        let lengths = try await pieces(tts.stream(text, voice: "me")).map(\.count)
        try #require(lengths.count >= 3)
        var (found, stream) = ([Int](), tts.stream(text, voice: "me").makeAsyncIterator())
        while let piece = try await stream.next() {
            found.append(piece.samples.count)
            if found.count == 1 {
                try await tts.use(.gpu)
                #expect(tts.accelerator == .gpu)
            } else if found.count == 2 {
                #expect(tts.accelerator == .gpu)
                try await tts.use(.cpu)
                #expect(tts.accelerator == .cpu)
            }
        }
        #expect(found == lengths)
        #expect(tts.accelerator == .cpu && tts.acceleratorProblem == nil)
    }

    // MARK: Voices

    @Test(.needsChatterbox) func clonesAVoice() async throws {
        let file = folder.url.appendingPathComponent("me.cbv")
        try await makeVoice(try await recording.value, name: "Me", to: file)
        #expect(folder.names("") == ["me.cbv"])

        let tts = try await open()
        // Other speech goes on.
        var other = tts.stream(twoPieces).makeAsyncIterator()
        #expect(try await other.next() != nil)
        try await tts.addVoice(file)
        #expect(tts.voices == ["original", "Me"])
        #expect(try await other.next() != nil)

        let own = try await samples(tts.stream(sentence, voice: "me"))
        #expect(own.contains { abs($0) > 0.05 })
        #expect(try await samples(tts.stream(sentence)) != own)

        // Replaced while it speaks: that ends as by `stop`.
        var replaced = tts.stream(twoPieces, voice: "me").makeAsyncIterator()
        #expect(try await replaced.next() != nil)
        try await tts.addVoice(file)
        #expect(try await replaced.next() == nil)
        #expect(tts.voices == ["original", "Me"])
        #expect(try await samples(tts.stream(sentence, voice: "me")) == own)

        // Removed while it is saved: no half file.
        let speech = folder.url.appendingPathComponent("speech.wav")
        let saving = Task { try await tts.save(twoPieces, to: speech, voice: "me") }
        try await wait { tts.engine.isComputing }
        try await tts.removeVoice("ME")
        await #expect(throws: CancellationError.self) { try await saving.value }
        #expect(folder.names("") == ["me.cbv", "prepared"])
        #expect(tts.voices == ["original"])
        // Only what was computed of the model's own voice is left.
        #expect(folder.names("prepared").count == 1)
        await #expect(throws: BokbokError.unknownVoice("me")) { try await tts.speak(sentence, voice: "me") }
        await #expect(throws: BokbokError.unknownVoice("me")) { try await tts.removeVoice("me") }
        await expectEngineError { try await tts.removeVoice("original") }
        #expect(try await !samples(tts.stream(sentence)).isEmpty)
    }

    @Test(.needsChatterbox) func voicesThatCannotBeAdded() async throws {
        let tts = try await open()
        let missing = folder.url.appendingPathComponent("me.cbv")
        await #expect(throws: BokbokError.engine("me.cbv: No such file or directory (os error 2)")) {
            try await tts.addVoice(missing)
        }
        // Not as damage of the model, which an app would delete then.
        try folder.write(Data(count: 1000), "me.cbv")
        await expectEngineError { try await tts.addVoice(missing) }
        // The model's own.
        await expectEngineError { try await tts.addVoice(models().appendingPathComponent("chatterbox_nano.cbv")) }
        await expectEngineError { try await tts.addVoice(URL(string: "https://example.com/me.cbv")!) }
        #expect(tts.voices == ["original"])
    }

    @Test(.needsChatterbox) func recordingsOfNoUse() async throws {
        let whole = try await recording.value
        let file = folder.url.appendingPathComponent("voices/me.cbv")
        try folder.write(Data("old".utf8), "voices/me.cbv")
        for bad in [Array(whole.prefix(3 * 24_000)), [], [Float](repeating: 0, count: 6 * 24_000)] {
            await expect({ if case .recording = $0 { true } else { false } }) {
                try await makeVoice(bad, name: "me", to: file)
            }
        }
        await expect({ if case .recording = $0 { true } else { false } }) {
            try await cloning.makeVoice(samples: whole, sampleRate: 0, name: "me", to: file)
        }
        await expectEngineError { try await makeVoice(whole, name: "", to: file) }
        #expect(folder.names("voices") == ["me.cbv"] && folder.size("voices/me.cbv") == 3)

        let nowhere = folder.url.appendingPathComponent("none/me.cbv")
        await #expect(throws: BokbokError.storage("me.cbv: No such file or directory (os error 2)")) {
            try await makeVoice(whole, name: "me", to: nowhere)
        }
    }

    // MARK: Files

    @Test func noModelFile() async throws {
        let nowhere = ChatterboxModelFiles(url: folder.url.appendingPathComponent("chatterbox_nano"))
        await #expect(throws: BokbokError.modelMissing(file: "chatterbox_nano.ktw")) {
            try await ChatterboxTTS(nowhere)
        }
        try folder.write(Data(count: 1), "chatterbox_nano.ktw")
        await #expect(throws: BokbokError.modelMissing(file: "chatterbox_nano.cbv")) {
            try await ChatterboxTTS(nowhere)
        }
        let none = ChatterboxCloningFiles(url: folder.url.appendingPathComponent("clone.ktw"))
        await #expect(throws: BokbokError.modelMissing(file: "clone.ktw")) {
            try await none.makeVoice(samples: [0], sampleRate: 24_000, name: "me", to: folder.url)
        }
        try folder.write(Data(count: 100), "clone.ktw")
        await #expect(throws: BokbokError.modelDamaged("clone.ktw: not a KTW1 file")) {
            try await none.makeVoice(samples: [0], sampleRate: 24_000, name: "me", to: folder.url)
        }
    }

    /// Whoever has these files can speak with the voices.
    @Test func deletedPreparedVoicesStayOutOfBackups() throws {
        let root = folder.url.appendingPathComponent("prepared", isDirectory: true)
        try deletePrepared(in: root) // nothing there yet
        try makePrepared(root)
        try folder.write(Data(count: 10), "prepared/1.prefix")
        try folder.write(Data(count: 10), "prepared/494047232-1/1.prefix") // as version 0.2.0
        try makePrepared(root)
        #expect(folder.names("prepared") == ["1.prefix"])
        try deletePrepared(in: root)
        #expect(folder.names("prepared").isEmpty)
        let values = try URL(fileURLWithPath: root.path).resourceValues(forKeys: [.isExcludedFromBackupKey])
        #expect(values.isExcludedFromBackup == true)
    }

    /// The library ignores the case of A to Z only.
    @Test func namesThatDifferInAnAccentedCapital() throws {
        let voices = ["original", "Élise", "élise"]
        #expect(try checkedPlainVoice("élise", among: voices) == "élise")
        #expect(try checkedPlainVoice("ÉLISE", among: voices) == "Élise")
        #expect(try checkedPlainVoice("ORIGINAL", among: voices) == "original")
        #expect(isSameVoice("Me", "mE") && !isSameVoice("Élise", "élise"))
    }

    /// Each has a folder of its own, since a store deletes what it does not know.
    @Test func whereDownloadsAre() async throws {
        #expect(ChatterboxModel.nano.downloadSize == 494_212_672)
        #expect(ChatterboxModel.turbo.downloadSize / 1_000_000 == 768)
        #expect(ChatterboxCloning.downloadSize == 268_290_816)
        let places = [
            ModelStore.standard.root, ChatterboxModel.nano.store.root, ChatterboxModel.turbo.store.root,
            ChatterboxCloning.store.root, ChatterboxNative.preparedVoices,
        ]
        #expect(Set(places.map(\.lastPathComponent)).count == places.count)
        #expect(Set(places.map { $0.deletingLastPathComponent() }).count == 1)

        let fake = Fake("chatterbox_nano_clone.ktw", 1000)
        let store = DownloadStore<ChatterboxModel, ChatterboxCloningFiles>(
            root: folder.url, revision: "r1", files: [.nano: [fake.file]]
        ) { folder, _ in
            ChatterboxCloningFiles(url: folder.appendingPathComponent(fake.name))
        }
        let server = try await TestServer { .file(fake.data, for: $0) }
        let files = try await store.download(.nano, from: server.url)
        #expect(try Data(contentsOf: files.url) == fake.data)
        try await store.deleteDownload(.nano)
        #expect(!store.isDownloaded(.nano))
    }

    /// With the folder, revision, names and sizes of version 0.2.0. Turbo has a folder and a revision of its own.
    @Test func nanoAndTurboDoNotDisturbEachOther() async throws {
        let nano = ChatterboxModel.nano.makeStore(in: folder.url)
        let turbo = ChatterboxModel.turbo.makeStore(in: folder.url)
        func put(_ path: String, _ files: [(String, Int64)]) throws {
            let inner = folder.url.appendingPathComponent(path, isDirectory: true)
            try FileManager.default.createDirectory(at: inner, withIntermediateDirectories: true)
            for (name, size) in files {
                let url = inner.appendingPathComponent(name)
                #expect(FileManager.default.createFile(atPath: url.path, contents: nil))
                let file = try FileHandle(forWritingTo: url)
                try file.truncate(atOffset: UInt64(size))
                try file.close()
            }
        }
        let turboFolder = "bokbok-chatterbox-turbo/\(ReleasedTurboFiles.revision)"
        let turboFiles = ReleasedTurboFiles.files[.turbo]!.map { ($0.name, $0.size) }
        try put(
            "bokbok-chatterbox/edd0471bbb6f4c502b8f03ea60d6f427ff82d2ba",
            [("chatterbox_nano.ktw", 494_047_232), ("chatterbox_nano.cbv", 165_440)])
        #expect(nano.isDownloaded(.nano))
        #expect(!turbo.isDownloaded(.turbo))
        try put(turboFolder, turboFiles)
        #expect(turbo.isDownloaded(.turbo))
        try await turbo.deleteDownload(.turbo)
        #expect(nano.isDownloaded(.nano))
        try put(turboFolder, turboFiles)
        try await nano.deleteDownload(.nano)
        #expect(!nano.isDownloaded(.nano))
        #expect(turbo.isDownloaded(.turbo))
    }

    /// The files that the other tests use are those of the release.
    @Test(.needsChatterbox) func releasedFiles() throws {
        for file in ReleasedChatterboxFiles.files[.nano]! + ReleasedCloningFiles.files {
            let data = try Data(contentsOf: models().appendingPathComponent(file.name), options: .alwaysMapped)
            #expect(Int64(data.count) == file.size)
            #expect(SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() == file.sha256)
        }
    }

    // MARK: Helpers

    private func open(
        accelerator: Accelerator = .cpu, cpuFallback: Bool = false,
        makeOutput: @escaping @Sendable () -> any AudioOutput = { FakeOutput() }
    ) async throws -> ChatterboxTTS {
        try await ChatterboxTTS(
            nano, accelerator: accelerator, cpuFallback: cpuFallback, prepared: prepared, makeOutput: makeOutput)
    }

    private func makeVoice(_ samples: [Float], name: String, to url: URL) async throws {
        try FileManager.default.createDirectory(at: folder.url, withIntermediateDirectories: true)
        try await cloning.makeVoice(samples: samples, sampleRate: BokbokTTS.sampleRate, name: name, to: url)
    }

    private func expectEngineError(_ body: () async throws -> Void) async {
        await expect({ if case .engine = $0 { true } else { false } }, body)
    }

    private func expect(_ isRight: (BokbokError) -> Bool, _ body: () async throws -> Void) async {
        do {
            try await body()
            Issue.record("no error")
        } catch let error as BokbokError {
            #expect(isRight(error), "\(error)")
        } catch {
            Issue.record(error)
        }
    }
} }

private let nano = ChatterboxModelFiles(url: models().appendingPathComponent("chatterbox_nano"))
private let cloning = ChatterboxCloningFiles(url: models().appendingPathComponent("chatterbox_nano_clone.ktw"))

private let twoPieces = "The rain had stopped by noon. Nobody in the village had expected that, least of all the old "
    + "fisherman. He put down his cup, looked at the sky for a long time, and smiled. Then he went to get his boat. It "
    + "took him an hour to reach the harbour, and by then half of the village was already there, waiting for him."

/// About 10 seconds of the model's own voice.
private let recording = Task {
    let folder = Folder()
    let tts = try await ChatterboxTTS(nano, prepared: folder.url) { FakeOutput() }
    return try await samples(tts.stream(
        "The rain had stopped by noon. Nobody in the village had expected that, least of all the old fisherman. He put "
            + "down his cup, looked at the sky for a long time, and smiled."))
}

private func samples(_ stream: SpeechStream) async throws -> [Float] {
    var samples: [Float] = []
    for try await piece in stream { samples += piece.samples }
    return samples
}

private extension Trait where Self == ConditionTrait {
    /// `scripts/fetch-models.sh` downloads these files only when they are named.
    static var needsChatterbox: Self {
        .enabled(if: [nano.url.appendingPathExtension("ktw"), cloning.url].allSatisfy {
            FileManager.default.fileExists(atPath: $0.path)
        }, "It needs the files of Chatterbox Nano.")
    }
}
