import AVFAudio
import Foundation
import Testing
@testable import Kit

struct CaptionsTests {
    /// A tenth of a second per character, half a second of silence after each sentence.
    private final class Sound: MadeSound {
        let text: String
        let list: [Range<Int>]
        init(_ sentences: [String]) {
            text = sentences.joined()
            var at = 0
            list = sentences.map { sentence in
                defer { at += sentence.length }
                return at..<at + sentence.length
            }
        }
        var sentences: Int { list.count }
        func size(_ sentence: Int) -> Int { list[sentence].count * 2400 + 12_000 }
        func read(_ sentence: Int, from: Int, count: Int) throws -> [Int16] { [] }
        func words(_ sentence: Int) -> [Word] {
            fakeWords(text.part(list[sentence])).map {
                Word($0.moved(by: list[sentence].lowerBound), $0.lowerBound * 2400, $0.upperBound * 2400)
            }
        }
    }
    private func make(_ sentences: String...) -> String { captions(sentences.joined(), Sound(sentences)) }

    @Test func `times go on from sentence to sentence`() {
        #expect(make("Hello there. ", "It is me too.")
            == "1\n00:00:00,000 --> 00:00:01,200\nHello there.\n\n2\n00:00:01,800 --> 00:00:03,100\nIt is me too.\n")
    }
    @Test func `at most two lines of 42`() {
        let blocks = make("Today we are fixing a bike that has not moved in ten years, and then we will see whether the wheels still turn at all.")
            .components(separatedBy: "\n\n").map { $0.trimmingCharacters(in: .newlines).components(separatedBy: "\n").dropFirst(2) }
        #expect(blocks.allSatisfy { $0.count <= 2 })
        #expect(blocks.joined().allSatisfy { $0.count <= 42 })
        #expect(blocks.joined().first { $0.contains("years") }?.hasSuffix("ten years,") == true)  // breaks after the comma
    }
    @Test func `shows what was written, once`() {
        let sound = FakeSound(sentences: 1, samples: 48_000, words: [[
            Word(0..<2, 0, 4000), Word(3..<7, 4000, 9000), Word(8..<11, 9000, 20_000), Word(8..<11, 20_000, 40_000),
        ]])
        #expect(captions("It cost $5.", sound).contains("\nIt cost $5.\n"))
    }
    @Test func `nothing spoken, no captions`() { #expect(captions("", Sound([])) == "") }
}

struct FileNamesTests {
    @Test func `names that every phone and computer takes`() {
        #expect(cleanFileName("AC/DC - live") == "AC DC - live")
        #expect(cleanFileName(" Welcome 🙂 back... ") == "Welcome 🙂 back")
        #expect(cleanFileName(" /// ") == "Bokbok")
        #expect(cleanFileName(String(repeating: "a", count: 300)).count == 80)
        #expect(cleanFileName("What?\nNow") == "What Now")
    }
    @Test func `suggests the first words`() {
        #expect(suggestedName("Welcome back to the channel. Today we are fixing a bike.") == "Welcome back to the channel")
        #expect(suggestedName("And then we went on and on and on until the night came") == "And then we went on and on and on until")
        #expect(suggestedName("") == "")
    }
}

nonisolated private final class CountingWriter: AudioWriter {
    let file: URL
    let error: (any Error)?
    var samples = 0
    init(_ file: URL, _ error: (any Error)?) { (self.file, self.error) = (file, error) }
    func write(_ samples: [Int16]) throws {
        if let error { throw error }
        self.samples += samples.count
    }
    func finish() throws { try Data("\(samples)".utf8).write(to: file) }
}

struct SaverTests {
    private let folder = temporaryFolder()
    private let player = FakePlayer()
    private func saver(_ error: (any Error & Sendable)? = nil) -> Saver {
        player.made = FakeSound(sentences: 2, samples: 30_000, words: [[Word(0..<2, 0, 9000)]])
        return Saver(player: player) { file, _ in CountingWriter(file, error) }
    }
    /// The saver works off the main actor, so this waits for real.
    private func end(_ saver: Saver) async throws -> SaveState {
        for _ in 0..<500 {
            if case .making = saver.state.value { try await Task.sleep(for: .milliseconds(10)) } else { break }
        }
        return saver.state.value
    }
    private var files: [String] { (try? FileManager.default.contentsOfDirectory(atPath: folder.path).sorted()) ?? [] }

    @Test func `audio and captions appear together, with one name`() async throws {
        let saver = saver()
        try Data().write(to: folder.appending(path: "My clip.srt"))  // taken
        saver.start(SaveRequest(name: "My/clip", m4a: false, captions: true), text: "Hi there", to: FolderPlace(folder))
        guard case .done(let saved, false, let seconds) = try await end(saver) else { Issue.record("\(saver.state.value)"); return }
        #expect(saved.name == "My clip (1)" && seconds == 2.5)
        #expect(files == ["My clip (1).srt", "My clip (1).wav", "My clip.srt"])
        #expect(try String(contentsOf: saved.audio, encoding: .utf8) == "60000")
        #expect(try String(contentsOf: saved.captions!, encoding: .utf8).contains("Hi"))
        #expect(player.calls.last == "unlock")
    }
    @Test func `a full device leaves nothing behind`() async throws {
        let saver = saver(CocoaError(.fileWriteOutOfSpace))
        saver.start(SaveRequest(name: "Clip", m4a: false, captions: true), text: "Hi there", to: FolderPlace(folder))
        #expect(try await end(saver) == .full(made: 1, total: 2))
        #expect(files.isEmpty && player.calls.last == "unlock")
    }
    @Test func `cancelling leaves nothing behind`() async throws {
        let saver = saver()
        player.makeFault = CancellationError()
        saver.start(SaveRequest(name: "Clip", m4a: false, captions: false), text: "Hi there", to: FolderPlace(folder))
        #expect(try await end(saver) == .none)
        #expect(files.isEmpty && player.calls.last == "unlock")
    }
    @Test func `a chosen file is replaced, with its captions`() throws {
        let audio = temporaryFolder().appending(path: "a.wav"), srt = temporaryFolder().appending(path: "a.srt")
        try Data("new".utf8).write(to: audio)
        try Data("new".utf8).write(to: srt)
        let chosen = folder.appending(path: "Talk.wav")
        try Data("old".utf8).write(to: chosen)
        let saved = try ChosenPlace(chosen).take("Talk", audio: audio, captions: srt)
        #expect(saved.audio == chosen && saved.name == "Talk")
        #expect(files == ["Talk.srt", "Talk.wav"])
        #expect(try String(contentsOf: chosen, encoding: .utf8) == "new")
    }
}

struct AudioFileTests {
    /// Three seconds of silence with a click at the very start, at two seconds and at the very end.
    @Test(arguments: [true, false]) func `no sound is lost at either end`(m4a: Bool) throws {
        let file = temporaryFolder().appending(path: m4a ? "x.m4a" : "x.wav")
        var samples = [Int16](repeating: 0, count: 72_000)
        for start in [0, 48_000, 71_760] { for i in start..<start + 240 { samples[i] = i % 8 < 4 ? 20_000 : -20_000 } }
        let writer = try audioWriter(file, m4a: m4a)
        for start in stride(from: 0, to: samples.count, by: 7_000) { try writer.write(Array(samples[start..<min(start + 7_000, 72_000)])) }
        try writer.finish()

        let back = try AVAudioFile(forReading: file)
        #expect(back.processingFormat.sampleRate == 24_000 && back.processingFormat.channelCount == 1)
        let buffer = AVAudioPCMBuffer(pcmFormat: back.processingFormat, frameCapacity: AVAudioFrameCount(back.length))!
        try back.read(into: buffer)
        let heard = UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength))
        func loud(_ range: Range<Int>) -> Float { heard[range.clamped(to: 0..<heard.count)].map(abs).max() ?? 0 }
        #expect(abs(heard.count - 72_000) < (m4a ? 2_400 : 1))
        #expect(loud(0..<240) > 0.3)
        #expect(loud(48_000..<48_240) > 0.3)
        #expect(loud(71_760..<72_000) > 0.3)
        #expect(loud(2_400..<45_600) < 0.05 && loud(50_400..<69_600) < 0.05)
    }
}
