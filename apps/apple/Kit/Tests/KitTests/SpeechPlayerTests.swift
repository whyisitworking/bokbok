import Foundation
import Testing
@testable import Kit

private let eleanor = Voice(.pico, "eleanor", "Eleanor")
private func sentences(_ count: Int) -> String { (1...count).map { "Sentence number \($0)." }.joined(separator: " ") }

private final class Setup {
    let text: String
    let timing = FakeTiming()
    let engines: FakeEngines
    let output: FakeOutput
    let rights = FakeRights()
    let player: StoredSpeechPlayer

    init(_ text: String) {
        self.text = text
        engines = FakeEngines(text, timing)
        output = FakeOutput(timing)
        player = StoredSpeechPlayer(engines: engines, output: output, rights: rights, timing: timing, folder: temporaryFolder())
        player.open(text, voice: .standard, speed: 1, sentence: 0)
    }
    var state: PlayerState { player.state.value }
    func start(_ sentence: Int) -> Int { player.sentences.value[sentence].lowerBound }
    func play(_ seconds: Double) async {
        player.play()
        await timing.pass(seconds)
    }
    /// The place in the text that is heard now.
    var place: Int { output.heard == 0 ? 0 : Int(output.written[..<output.heard].last { $0 != 0 } ?? 0) }
}

/// The fake engines, speaking 18 characters a second, which is a fifth faster than the guess.
private final class Faster: Engines {
    private let fake: FakeEngines
    init(_ fake: FakeEngines) { self.fake = fake }
    func engine(for voice: Voice, options: EngineOptions) async throws -> any SpeechEngine {
        Engine(try await fake.engine(for: voice, options: options))
    }
    func close() async {}
    func forget(_ voice: Voice) async {}

    private final class Engine: SpeechEngine {
        let engine: any SpeechEngine
        init(_ engine: any SpeechEngine) { self.engine = engine }
        func speak(_ text: String, voice: Voice, speed: Double) -> any PieceSource {
            Source(engine.speak(text, voice: voice, speed: speed))
        }
    }

    private final class Source: PieceSource {
        let source: any PieceSource
        init(_ source: any PieceSource) { self.source = source }
        func next() async throws -> Piece? {
            guard let piece = try await source.next() else { return nil }
            let long = 24_000 / 18
            let samples = stride(from: 0, to: piece.samples.count, by: 240).flatMap { Array(repeating: piece.samples[$0], count: long) }
            return Piece(samples, piece.words.map { Word($0.source, $0.start / 240 * long, $0.end / 240 * long) })
        }
    }
}

struct SpeechPlayerTests {
    @Test func `plays everything once, in order, and says how fast it was`() async {
        let s = Setup("One two. Three. Four five six.")
        #expect(s.state.phase == .ready)
        await s.play(2)
        #expect(s.state.phase == .finished)
        let units = Array(s.text.utf16)
        #expect(s.output.places == units.indices.filter { $0 > 0 && units[$0] != 32 })
        #expect(abs(s.state.madeIn!.speech - 0.3) < 0.005)
        #expect(s.state.fraction == 1)
        #expect(s.state.spokenUntil == s.text.length)
        #expect(!s.rights.isHeld)
        await s.play(0.05)
        #expect(s.state.phase.isRunning && s.state.sentence == 0)  // again from the beginning
    }
    @Test func `a jump into a part that is not made starts there, with the right words`() async {
        let s = Setup(sentences(1000))
        s.engines.secondsPerPiece = 0.05
        await s.play(0.3)
        s.player.jump(to: 700)
        #expect(s.state.sentence == 700)
        await s.timing.pass(0.3)
        #expect(s.output.firstPlace == s.start(700))
        #expect(s.engines.requests.last!.text.hasPrefix("Sentence number 701."))
        let word = s.state.word!
        #expect(word.lowerBound <= s.place && s.place - word.upperBound <= 5, "\(s.place) \(word)")
    }
    @Test func `going back is instant`() async {
        let s = Setup(sentences(100))
        await s.play(3)
        let requests = s.engines.requests.count
        s.player.jump(to: 0)
        await s.timing.pass(0.05)
        #expect(s.output.firstPlace <= 1)
        #expect(s.engines.requests.count == requests)
        #expect(s.state.phase == .playing)
    }
    @Test func `ten seconds are ten seconds where the sound is there`() async {
        let s = Setup(sentences(300))
        await s.play(15)
        let before = s.state.played
        s.player.jump(by: -10)
        await s.timing.pass(0.04)
        #expect(abs(before - s.state.played - 10) < 0.2)
    }
    @Test func `a jump on the bar lands where it was let go`() async {
        let s = Setup(sentences(300))
        await s.play(15)
        s.player.jump(toFraction: 0.5)
        await s.timing.pass(0.1)
        #expect(abs(s.state.fraction - 0.5) < 0.02)
        #expect(s.state.phase == .playing)
    }
    @Test func `a new voice goes on from the start of the sentence`() async {
        let s = Setup(sentences(300))
        await s.play(1)
        let sentence = s.state.sentence
        s.player.set(voice: eleanor)
        await s.timing.pass(0.1)
        #expect(s.engines.requests.last!.voice == eleanor)
        #expect(s.output.firstPlace == s.start(sentence))
        #expect(s.state.phase.isRunning)
        s.player.set(speed: 1.5)
        await s.timing.pass(0.1)
        #expect(s.engines.requests.last!.speed == 1.5)
    }
    @Test func `a new voice after the end starts from the beginning`() async {
        let s = Setup(sentences(3))
        await s.play(5)
        s.player.set(voice: eleanor)
        await s.timing.pass(0.05)
        await s.play(0.1)
        #expect(s.state.sentence == 0 && s.output.firstPlace <= 1)
    }
    @Test func `forward in an unfinished last sentence does not start it again`() async {
        let s = Setup("This sentence about version 1.5 is the only one.")
        s.engines.secondsPerPiece = 2  // the engine of the test cuts at the point of 1.5
        await s.play(2.2)
        s.player.jump(by: 10)
        await s.timing.pass(2)
        #expect(s.output.firstPlace > 28)
    }
    @Test func `makes only a little more than is needed`() async {
        let s = Setup(sentences(2000))
        await s.play(2)
        #expect((100...300).contains(s.engines.pieces), "\(s.engines.pieces)")  // 45 seconds are about 210 of them
        s.player.pause(nil)
        await s.timing.pass(60)
        #expect(s.engines.pieces <= 300)
        #expect(s.engines.requests.count == 1)
    }
    @Test func `many quick taps end at the last place`() async {
        let s = Setup(sentences(1000))
        s.engines.secondsPerPiece = 0.05
        await s.play(0.5)
        let before = s.output.places.last!
        for _ in 0..<8 {
            s.player.jump(by: 10)
            await s.timing.pass(0.02)
        }
        await s.timing.pass(0.4)
        #expect(s.state.phase == .playing)
        #expect(s.output.places == s.output.places.sorted())
        #expect(s.output.places[0] > before + 100)
    }
    @Test func `a transcript without punctuation can be jumped in`() async {
        let s = Setup(String(repeating: "and then we went on ", count: 300))
        await s.play(0.2)
        s.player.jump(to: 5)
        await s.timing.pass(0.1)
        #expect(abs(s.output.firstPlace - s.start(5)) <= 1)
    }
    @Test func `a text with nothing to say does not hang`() async {
        let s = Setup("*** 🙂.")
        await s.play(0.5)
        #expect(s.state.phase == .ready)
        #expect(!s.rights.isHeld)
    }
    @Test func `a call pauses, and only the person goes on`() async {
        let s = Setup(sentences(100))
        await s.play(1)
        s.rights.lose(.otherSound)
        #expect(s.state.phase == .paused && s.state.cause == .otherSound)
        let heard = s.output.heard, flushes = s.output.flushes
        await s.timing.pass(10)
        #expect(s.output.heard == heard)
        s.rights.isGranted = false
        await s.play(0.05)
        #expect(s.state.phase == .paused && s.state.cause == .otherSound)
        s.rights.isGranted = true
        await s.play(0.05)
        #expect(s.state.phase == .playing && s.state.cause == nil)
        #expect(s.output.flushes == flushes)  // nothing was skipped or repeated
    }
    @Test func `no sound from the system is told`() async {
        let s = Setup(sentences(10))
        s.output.fails = true
        await s.play(0.1)
        #expect(s.state.phase == .paused && s.state.cause == .failed)
        #expect(!s.rights.isHeld)
    }
    @Test func `says that it is getting ready`() async {
        let s = Setup(sentences(3))
        s.engines.secondsPerPiece = 2
        await s.play(0.1)
        #expect(s.state.phase == .gettingReady)
        await s.timing.pass(2.05)
        #expect(s.state.phase == .playing)
        await s.timing.pass(1)
        #expect(s.state.phase == .gettingReady)  // the second one is not there yet
    }
    @Test func `the bar never runs backwards`() async {
        let s = Setup(sentences(200))
        s.engines.secondsPerPiece = 0.02
        s.engines.sentencesPerPiece = 3
        var seen: [Double] = []
        s.player.state.watch { seen.append($0.fraction) }
        await s.play(60)
        #expect(seen == seen.sorted())
        #expect(seen.last == 1)
    }
    @Test func `saving makes what is missing and locks the player`() async throws {
        let s = Setup(sentences(150))
        await s.play(0.2)
        s.player.jump(to: 100)
        await s.timing.pass(0.1)
        var told: [Double] = []
        let task = Task { try await s.player.makeAll { made, _ in told.append(made) } }
        await s.timing.pass(2)
        let sound = try await task.value
        let sizes = (0..<sound.sentences).map(sound.size)
        #expect(sizes.allSatisfy { $0 > 0 })
        #expect(abs(sizes.reduce(0, +) - s.text.length * 240) < 1000)
        #expect(told == told.sorted() && !told.isEmpty)
        #expect(s.state.isLocked)
        s.player.play()
        s.player.jump(to: 3)
        await s.timing.pass(0.05)
        #expect(!s.state.phase.isRunning && s.state.sentence == 100)
        s.player.unlock()
        await s.play(0.05)
        #expect(s.state.phase == .playing)
    }
    @Test func `saving that is cancelled can be unlocked and played`() async {
        let s = Setup(sentences(150))
        s.engines.secondsPerPiece = 0.5
        let task = Task { try await s.player.makeAll { _, _ in } }
        await s.timing.pass(2)
        task.cancel()
        await s.timing.pass(1)
        await #expect(throws: CancellationError.self) { try await task.value }
        s.player.unlock()
        await s.play(1)
        #expect(s.state.phase == .playing)
    }
    @Test func `a damaged model is reported and the player stops`() async {
        let s = Setup("Hello there.")
        var faults: [EngineFault] = []
        s.player.onFault = { faults.append($0) }
        s.engines.fault = .damaged
        await s.play(0.1)
        #expect(faults == [.damaged])
        #expect(!s.state.phase.isRunning)
        s.engines.fault = .other
        await s.play(0.1)
        #expect(s.state.cause == .failed)
    }
    @Test func `the sound fades out, then pauses at full volume`() async {
        let s = Setup(sentences(200))
        await s.play(1)
        s.player.fadeOut()
        await s.timing.pass(2.5)
        #expect(abs(s.output.volume - 0.5) < 0.1)
        await s.timing.pass(3)
        #expect(s.state.phase == .paused && s.output.volume == 1)
    }
    @Test func `keeps the right to make sound for the next chapter`() async {
        let s = Setup(sentences(10))  // about 1.9 seconds
        await s.play(2.2)
        #expect(s.state.phase == .finished && s.rights.isHeld)
        s.player.open(s.text, voice: .standard, speed: 1, sentence: 0)
        #expect(s.rights.isHeld)
        await s.play(1.2)
        #expect(s.state.phase == .playing && s.rights.isHeld)
        await s.timing.pass(1)
        #expect(s.state.phase == .finished && s.rights.isHeld)
        await s.timing.pass(1)
        #expect(!s.rights.isHeld)
    }
    @Test func `the clock runs on in a long chapter, also after a change of voice`() async {
        let text = sentences(400), timing = FakeTiming()
        let player = StoredSpeechPlayer(
            engines: Faster(FakeEngines(text, timing)), output: FakeOutput(timing), rights: FakeRights(), timing: timing,
            folder: temporaryFolder())
        func grows() async -> Double {
            let before = player.state.value.played
            await timing.pass(20)
            return player.state.value.played - before
        }
        player.open(text, voice: .standard, speed: 1, sentence: 200)
        player.play()
        await timing.pass(0.1)
        let first = await grows()
        #expect(abs(first - 20) < 0.5)
        let fraction = player.state.value.fraction
        player.set(voice: eleanor)
        await timing.pass(0.1)
        #expect(abs(player.state.value.fraction - fraction) < 0.05)
        let second = await grows()
        #expect(abs(second - 20) < 0.5)
    }
    @Test func `another text forgets the one before`() async {
        let s = Setup(sentences(50))
        await s.play(1)
        s.player.open("", voice: .standard, speed: 1, sentence: 0)
        #expect(s.state.phase == .empty)
        #expect(!s.rights.isHeld)
        await s.play(0.1)
        #expect(s.state.phase == .empty)
    }
}
