import AVFoundation
import Foundation
import os
import Testing
@testable import Bokbok

extension AllTests { @Suite struct SpeakTests {
    /// At least 4 pieces.
    let text = String(repeating: "One more sentence about the kitten and the moon. ", count: 40)
    let sentence = "Hello there, this is the kitten."

    // MARK: With a fake output

    @Test func returnsAfterTheLastSample() async throws {
        let fakes = Fakes { FakeOutput(holdsFinish: true) }
        let tts = try await fakes.open()
        let returned = Flag()
        let speech = Task {
            defer { returned.set() }
            return try await tts.speak(sentence)
        }
        let output = try await fakes.first()
        try await output.until { $0.finishing }
        try await Task.sleep(for: .milliseconds(100))
        #expect(!returned.isSet)
        output.releaseAll()
        let result = try await speech.value
        #expect(output.samples > BokbokTTS.sampleRate / 2)
        #expect(result.audio == .seconds(Double(output.samples) / 24_000))
        #expect(result.computing > .zero)
        #expect(result.firstAudio >= result.computing)
    }

    @Test func staysTwoPiecesAhead() async throws {
        let fakes = Fakes { FakeOutput(consumes: false) }
        let tts = try await fakes.open()
        let speech = Task { try await tts.speak(text) }
        let output = try await fakes.first()
        try await output.until { $0.pieces == 2 }
        // Every piece goes to the output as soon as it has been computed.
        try await Task.sleep(for: .seconds(1))
        #expect(output.pieces <= 3)
        tts.stop()
        let result = try await speech.value
        #expect(result.audio == .seconds(Double(output.samples) / 24_000))
    }

    /// While a piece is computed, while the output is full, and while the end is heard.
    @Test(arguments: Moment.allCases) func stopReturnsNormally(_ moment: Moment) async throws {
        let (tts, output, speech) = try await speaking(at: moment)
        let start = ContinuousClock.now
        tts.stop()
        #expect(output.stopped)
        _ = try await speech.value
        #expect(ContinuousClock.now - start < atOnce)
        #expect(try await tts.speak("").audio == .zero)
    }

    @Test func stopBeforeTheFirstPiece() async throws {
        let fakes = Fakes { FakeOutput() }
        let tts = try await openSlow { fakes.next() }
        // Its first piece takes about 3 s.
        let speech = Task { try await tts.speak(text) }
        try await Task.sleep(for: .milliseconds(30))
        tts.stop()
        #expect(try await speech.value == SpeechResult(audio: .zero, computing: .zero, firstAudio: .zero))
        #expect(!fakes.all.contains { $0.started })
    }

    @Test(arguments: Moment.allCases) func cancelThrowsCancellation(_ moment: Moment) async throws {
        let (_, output, speech) = try await speaking(at: moment)
        let start = ContinuousClock.now
        speech.cancel()
        #expect(output.stopped)
        await #expect(throws: CancellationError.self) { try await speech.value }
        #expect(ContinuousClock.now - start < atOnce)
    }

    @Test(arguments: Moment.allCases) func interruptionThrowsInterrupted(_ moment: Moment) async throws {
        let (tts, output, speech) = try await speaking(at: moment)
        let start = ContinuousClock.now
        output.interrupt()
        #expect(output.stopped)
        await #expect(throws: BokbokError.interrupted) { try await speech.value }
        #expect(ContinuousClock.now - start < atOnce)
        // Late news from an old output does not touch a new speech.
        let next = Task { try await tts.speak(sentence) }
        _ = try await output.fakes!.second()
        output.interrupt()
        #expect(try await next.value.audio > .zero)
    }

    @Test(arguments: Moment.allCases) func closeThrowsClosed(_ moment: Moment) async throws {
        let (tts, output, speech) = try await speaking(at: moment)
        let start = ContinuousClock.now
        tts.close()
        #expect(output.stopped)
        await #expect(throws: BokbokError.closed) { try await speech.value }
        #expect(ContinuousClock.now - start < atOnce)
        await #expect(throws: BokbokError.closed) { try await tts.speak(sentence) }
    }

    @Test(arguments: Moment.allCases) func newSpeakReplacesTheOld(_ moment: Moment) async throws {
        let (tts, output, speech) = try await speaking(at: moment, next: FakeOutput(holdsFinish: true))
        let start = ContinuousClock.now
        let second = Task { try await tts.speak(sentence) }
        await #expect(throws: BokbokError.replaced) { try await speech.value }
        #expect(ContinuousClock.now - start < atOnce)
        #expect(output.stopped)

        // The old one is over, and all that it says from now on is ignored.
        let newer = try await output.fakes!.second()
        output.interrupt()
        speech.cancel()
        try await newer.until { $0.finishing }
        try await Task.sleep(for: .milliseconds(50))
        #expect(!newer.stopped)
        newer.releaseAll()
        #expect(try await second.value.audio == .seconds(Double(newer.samples) / 24_000))
    }

    @Test func newStreamReplacesSpeak() async throws {
        let (tts, output, speech) = try await speaking(at: .finishing)
        for try await _ in tts.stream(sentence) { #expect(output.stopped) }
        await #expect(throws: BokbokError.replaced) { try await speech.value }
    }

    @Test func badInputDoesNotEndTheCurrentSpeech() async throws {
        let (tts, output, speech) = try await speaking(at: .finishing)
        await #expect(throws: BokbokError.unknownVoice("nobody")) { try await tts.speak(sentence, voice: "nobody") }
        for mix in ["nobody:1+nobody:1", "nobody+nobody"] {
            await #expect(throws: BokbokError.unknownVoice("nobody")) { try await tts.speak(sentence, voice: mix) }
        }
        await #expect(throws: BokbokError.speedOutOfRange(5)) { try await tts.speak(sentence, speed: 5) }
        #expect(!output.stopped)
        output.releaseAll()
        _ = try await speech.value
    }

    @Test func nothingToSay() async throws {
        let fakes = Fakes { FakeOutput() }
        let tts = try await fakes.open()
        #expect(try await tts.speak("") == SpeechResult(audio: .zero, computing: .zero, firstAudio: .zero))
        #expect(!fakes.all.contains { $0.started })
        for text in [" \n", "...", "🙂"] { try await tts.speak(text) }
    }

    @Test func startFailure() async throws {
        let fakes = Fakes { FakeOutput(startError: CocoaError(.featureUnsupported)) }
        let tts = try await fakes.open()
        await #expect {
            try await tts.speak(sentence)
        } throws: { error in
            guard case .audioOutput? = error as? BokbokError else { return false }
            return true
        }
        #expect(try await fakes.first().stopped)
    }

    @Test func stopEndsAStream() async throws {
        let tts = try await openSlow()
        // While it computes.
        let (started, signal) = AsyncStream.makeStream(of: Void.self)
        let reading = Task { for try await _ in tts.stream(slowText) { signal.yield() } }
        for await _ in started { break }
        try await Task.sleep(for: .milliseconds(20))
        let start = ContinuousClock.now
        tts.stop()
        try await reading.value
        #expect(ContinuousClock.now - start < atOnce)

        // Between two pieces, also if there is a newer speech by the time it asks.
        var stream = tts.stream(text).makeAsyncIterator()
        #expect(try await stream.next() != nil)
        tts.stop()
        for try await _ in tts.stream(sentence) {}
        #expect(try await stream.next() == nil)
    }

    @Test func leavesNothingBehind() async throws {
        weak var output: FakeOutput?
        weak var engine: Engine?
        do {
            let fakes = Fakes { FakeOutput() }
            let tts = try await fakes.open()
            try await tts.speak(sentence)
            output = try await fakes.first()
            engine = tts.engine
        }
        // The last reference may go with a block of the engine's queue.
        try await Task.sleep(for: .milliseconds(100))
        #expect(output == nil)
        #expect(engine == nil)
    }

    // MARK: Words, with a fake output

    /// All is computed at once, but the output's clock decides.
    @Test func wordsFollowTheClockOfTheOutput() async throws {
        let expected = try await words(of: sentence)
        try #require(expected.count == 6)
        let (output, log, speech) = try await speakingWords()
        try await output.until { $0.finishing }
        try await Task.sleep(for: .milliseconds(150))
        #expect(log.all.isEmpty, "nothing has been heard")
        for (index, word) in expected.enumerated() {
            let start = Int((word.start / .samples(1)).rounded())
            // Its first sample is about to be heard.
            output.clock = start
            try await Task.sleep(for: .milliseconds(100))
            #expect(log.all == Array(expected.prefix(index)))
            output.clock = start + 240
            try await wait { log.all.count > index }
        }
        #expect(log.all == expected)
        output.releaseAll()
        _ = try await speech.value
        #expect(log.all == expected)
    }

    /// The end of the sound comes before the look at the clock that would have found the last words.
    @Test func lastWordsComeBeforeSpeakReturns() async throws {
        let expected = try await words(of: sentence)
        let (output, log, speech) = try await speakingWords()
        try await output.until { $0.finishing }
        output.releaseAll()
        _ = try await speech.value
        #expect(log.all == expected)
        try await Task.sleep(for: .milliseconds(100))
        #expect(log.all.count == expected.count)
    }

    /// After a change of the output, the last fifth of a second is played again.
    @Test func everyWordOnceAlthoughTheClockGoesBack() async throws {
        let expected = try await words(of: sentence)
        let (output, log, speech) = try await speakingWords()
        output.clock = 24_000
        let heard = expected.filter { $0.start < .seconds(1) }.count
        try await wait { log.all.count == heard }
        output.clock = 0
        try await Task.sleep(for: .milliseconds(100))
        output.clock = nil
        try await Task.sleep(for: .milliseconds(100))
        #expect(log.all.count == heard)
        output.clock = .max
        output.releaseAll()
        _ = try await speech.value
        #expect(log.all == expected)
    }

    @Test func wordsGoOnAcrossPieces() async throws {
        let fakes = Fakes { FakeOutput() }
        let tts = try await fakes.open()
        let log = WordLog()
        let result = try await tts.speak(text, onWord: log.add)
        #expect(result.audio > .seconds(60))
        let heard: [Substring] = log.all.map { text[$0.source] }
        #expect(heard == text.split(separator: " "))
    }

    enum End: CaseIterable, Sendable { case stop, cancel, interrupt, close, newSpeak, newStream }

    /// While a word is waited for, with more of them heard at the same moment.
    @Test(arguments: End.allCases) func noWordsAfterTheEnd(_ end: End) async throws {
        let (output, log, speech) = try await speakingWords()
        let tts = try #require(output.fakes?.tts)
        output.clock = 24_000
        try await output.until { $0.finishing }
        try await wait { log.all.count >= 2 }
        try await Task.sleep(for: .milliseconds(50))
        let count = log.all.count
        let start = ContinuousClock.now
        let next = perform(end, on: tts, speech, output)
        try await output.until { $0.stopped }
        output.clock = .max
        let result = await speech.result
        #expect(ContinuousClock.now - start < atOnce)
        switch (end, result) {
        case (.stop, .success), (.cancel, .failure(is CancellationError)),
            (.interrupt, .failure(BokbokError.interrupted)), (.close, .failure(BokbokError.closed)),
            (.newSpeak, .failure(BokbokError.replaced)),
            (.newStream, .failure(BokbokError.replaced)): break
        default: Issue.record("\(end): \(result)")
        }
        try await Task.sleep(for: .milliseconds(100))
        #expect(log.all.count == count)
        try await next?.value
        #expect(log.all.count == count)
    }

    /// From within the call for a word, which must not lock itself out.
    @Test func stopFromWithinAWord() async throws {
        let (made, log) = (Fakes { FakeOutput() }, WordLog())
        let tts = try await made.open()
        try await tts.speak(sentence) { word in
            log.add(word)
            if log.all.count == 2 { tts.stop() }
        }
        #expect(log.all.count == 2)
    }

    /// `heard` can take long, while the output starts its engine or gives the audio session back.
    @Test(arguments: End.allCases) func endsAtOnceAlthoughTheClockIsSlow(_ end: End) async throws {
        let (output, log, speech) = try await speakingWords(slowClock: .always)
        let tts = try #require(output.fakes?.tts)
        try await output.until { $0.looks > 0 && $0.finishing }
        let start = ContinuousClock.now
        let next = perform(end, on: tts, speech, output)
        _ = await speech.result
        #expect(ContinuousClock.now - start < atOnce)
        #expect(log.all.isEmpty)
        try await next?.value
    }

    /// Nothing is asked of an output that has been stopped. Often enough to catch it, since `speak` may be faster.
    @Test func stopFromWithinAWordAlthoughTheClockIsSlow() async throws {
        let fakes = Fakes { FakeOutput(holdsFinish: true, slowClock: .onceStopped) }
        let tts = try await fakes.open()
        for _ in 0..<20 {
            let log = WordLog()
            try await tts.speak(sentence) { word in
                log.add(word)
                tts.stop()
            }
            #expect(log.all.count == 1)
            #expect(ContinuousClock.now - log.times[0] < atOnce)
        }
    }

    /// The clock runs, and is 10 ms before the first word when somebody looks at it for the first time. A busy Mac can
    /// be late by itself, so the best of a few tries counts. Waiting for a fixed 34 ms would always be 24 ms late.
    @Test func aNearWordIsNotLate() async throws {
        let first = try #require(try await words(of: sentence).first)
        var best = Duration.seconds(1)
        for _ in 0..<10 where best > .milliseconds(15) {
            // Once it has finished, every word counts as heard, and nobody looks at the clock.
            let output = FakeOutput(holdsFinish: true, runsFrom: Int((first.start / .samples(1)).rounded()) - 240)
            let (tts, log) = (try await BokbokTTS(pico()) { output }, WordLog())
            let speech = Task { try await tts.speak(sentence, onWord: log.add) }
            try await wait { !log.all.isEmpty }
            let late = log.times[0] - (try #require(output.ranSince)) - .milliseconds(10)
            #expect(late > .zero)
            best = min(best, late)
            speech.cancel()
            _ = await speech.result
        }
        #expect(best < .milliseconds(15))
    }

    /// The pieces go on to the output while the app is still busy with the first word.
    @Test func aSlowAppDoesNotHoldUpTheSound() async throws {
        let (fakes, log, gate) = (Fakes { FakeOutput() }, WordLog(), DispatchSemaphore(value: 0))
        let tts = try await fakes.open()
        let speech = Task {
            try await tts.speak(text) { word in
                log.add(word)
                if log.all.count == 1 { gate.wait() }
            }
        }
        let output = try await fakes.first()
        try await output.until { $0.finishing }
        #expect(log.all.count == 1)
        gate.signal()
        _ = try await speech.value
        #expect(log.all.count == 360)
    }

    @Test func looksAtTheClockNoMoreThanNeeded() async throws {
        // Not at all if nobody asks for words.
        let fakes = Fakes { FakeOutput(holdsFinish: true) }
        let tts = try await fakes.open()
        let quiet = Task { try await tts.speak(sentence) }
        try await fakes.first().until { $0.finishing }
        try await Task.sleep(for: .milliseconds(200))
        #expect(try await fakes.first().looks == 0)
        tts.stop()
        _ = try await quiet.value

        // No more than about 30 times a second if the clock stands still, before a word or altogether.
        for clock in [nil, 0] {
            let (output, _, speech) = try await speakingWords()
            output.clock = clock
            try await output.until { $0.finishing }
            let (before, start) = (output.looks, ContinuousClock.now)
            try await Task.sleep(for: .seconds(1))
            let most = Int((ContinuousClock.now - start) / .milliseconds(34)) + 3
            #expect((1...most).contains(output.looks - before))
            speech.cancel()
            _ = await speech.result
            // And not once there are no more.
            let after = output.looks
            try await Task.sleep(for: .milliseconds(100))
            #expect(output.looks == after)
        }
    }

    // MARK: With the real one, almost silent

    /// Each word comes when its place in the sound is heard: a second after the first sound if it is at 1 s.
    @Test(.needsSound) func wordsWithTheRealPlayer() async throws {
        let player = quietPlayer()
        let tts = try await BokbokTTS(pico()) { player }
        let (start, log) = (ContinuousClock.now, WordLog())
        let result = try await tts.speak(sentence, onWord: log.add)
        #expect(log.all == (try await words(of: sentence)))
        for (word, time) in zip(log.all, log.times) {
            let late = time - start - result.firstAudio - word.start
            // The device has some of the sound before it can be heard.
            #expect(late > .milliseconds(-5) && late < .milliseconds(500), "\(word.text): \(late)")
        }
    }

    /// The sound stops for half a second, and goes on a little before where it was.
    @Test(.needsSound) func wordsAfterTheOutputChanges() async throws {
        let player = quietPlayer()
        let tts = try await BokbokTTS(pico()) { player }
        let (start, log) = (ContinuousClock.now, WordLog())
        let speech = Task { try await tts.speak(sentence, onWord: log.add) }
        try await Task.sleep(for: .seconds(1))
        let engine = try #require(player.audioEngine)
        engine.stop()
        let count = log.all.count
        try await Task.sleep(for: .milliseconds(500))
        #expect(log.all.count == count)
        NotificationCenter.default.post(name: .AVAudioEngineConfigurationChange, object: engine)
        let result = try await speech.value
        #expect(log.all == (try await words(of: sentence)))
        for (word, time) in zip(log.all, log.times).dropFirst(count) {
            #expect(time - start - result.firstAudio - word.start > .milliseconds(150), "\(word.text)")
        }
    }

    @Test(.needsSound) func realPlayer() async throws {
        let player = quietPlayer()
        let tts = try await BokbokTTS(pico()) { player }
        let start = ContinuousClock.now
        let speech = Task {
            let result = try await tts.speak(sentence)
            return (result, ContinuousClock.now - start)
        }
        try await Task.sleep(for: .seconds(1))
        let engine = try #require(player.audioEngine)
        let (result, took) = try await speech.value
        // The app may use the audio session from here on, so it must have been released. That comes after the engine.
        #expect(!engine.isRunning)
        #expect(result.audio > .seconds(1))
        #expect(took >= result.audio)
        #expect(took < result.audio + result.firstAudio + .seconds(2))
    }

    @Test(.needsSound) func outputChanges() async throws {
        let player = quietPlayer()
        let tts = try await BokbokTTS(pico()) { player }
        let start = ContinuousClock.now
        let speech = Task { try await tts.speak(sentence) }
        try await Task.sleep(for: .seconds(1))
        NotificationCenter.default.post(name: .AVAudioEngineConfigurationChange, object: player.audioEngine)
        try await expectWholeSpeech(speech, since: start)
    }

    /// As in a real change: the engine has stopped, and has dropped all that it was given.
    @Test(.needsSound) func outputChangesAndStops() async throws {
        let player = quietPlayer()
        let tts = try await BokbokTTS(pico()) { player }
        let start = ContinuousClock.now
        let speech = Task { try await tts.speak(sentence) }
        try await Task.sleep(for: .seconds(1))
        let engine = try #require(player.audioEngine)
        engine.stop()
        NotificationCenter.default.post(name: .AVAudioEngineConfigurationChange, object: engine)
        let result = try await speech.value
        let took = ContinuousClock.now - start
        // Without going on from where it was, it would return early.
        #expect(took >= result.audio)
        #expect(took < result.audio + result.firstAudio + .seconds(3))
    }

    /// As after the system suspended the app: the sound has stopped, and nobody said so.
    @Test(.needsSound) func soundStopsWithoutNotice() async throws {
        let player = quietPlayer()
        let tts = try await BokbokTTS(pico()) { player }
        let speech = Task { try await tts.speak(sentence) }
        try await Task.sleep(for: .seconds(1))
        let start = ContinuousClock.now
        try #require(player.audioEngine).stop()
        await #expect(throws: BokbokError.interrupted) { try await speech.value }
        #expect(ContinuousClock.now - start < .seconds(10))
    }

    @Test(.needsSound) func realPlayerStops() async throws {
        let player = quietPlayer()
        let tts = try await BokbokTTS(pico()) { player }
        let speech = Task { try await tts.speak(text) }
        try await Task.sleep(for: .seconds(1))
        let engine = try #require(player.audioEngine)
        let start = ContinuousClock.now
        tts.stop()
        #expect(try await speech.value.audio > .seconds(10))
        while engine.isRunning, ContinuousClock.now - start < .seconds(5) { try await Task.sleep(for: .milliseconds(2)) }
        #expect(ContinuousClock.now - start < .seconds(2))
        #expect(player.audioEngine == nil)
    }

    /// While the player's queue is busy, as it is when it starts the engine again.
    @Test(.needsSound, arguments: End.allCases.filter { $0 != .interrupt })
    func endsAtOnceAlthoughThePlayerIsBusy(_ end: End) async throws {
        let (first, made) = (quietPlayer(), Flag())
        let (tts, log) = (try await BokbokTTS(pico()) { made.set() ? first : quietPlayer() }, WordLog())
        let speech = Task { try await tts.speak(sentence, onWord: log.add) }
        try await wait { !log.all.isEmpty }
        first.queue.async { Thread.sleep(forTimeInterval: 2.5) }
        // By then it has asked for the clock.
        try await Task.sleep(for: .milliseconds(400))
        let (start, count) = (ContinuousClock.now, log.all.count)
        let next = perform(end, on: tts, speech, nil)
        _ = await speech.result
        #expect(ContinuousClock.now - start < atOnce)
        #expect(log.all.count == count)
        next?.cancel()
        _ = await next?.result
    }

    // MARK: The real one alone, with silent pieces

    @Test(.needsSound) func stopReleasesWhoeverAsksForTheClock() async throws {
        let playing = try Playing()
        await playing.enqueue(1)
        playing.player.queue.async { Thread.sleep(forTimeInterval: 2) }
        let asking = Task { await playing.player.heard() }
        try await Task.sleep(for: .milliseconds(50))
        let start = ContinuousClock.now
        playing.player.stop()
        #expect(await asking.value == nil)
        #expect(await playing.player.heard() == nil)
        #expect(ContinuousClock.now - start < atOnce)
    }

    /// The first sample of each piece is a click. A tap tells when the device gets it, and the player when it is
    /// heard. The pieces come at the start, right after another, after a gap, and after a change of the output.
    @Test(.needsSound) func theClockIsThatOfTheSound() async throws {
        let playing = try Playing()
        let clicks = playing.clicks()
        let second = 24_000
        var reached: [Int: Double] = [:]
        var looks: [(heard: Int, time: Double)] = []
        func look() async -> (heard: Int, time: Double)? {
            let asked = AVAudioTime.seconds(forHostTime: mach_absolute_time())
            let heard = await playing.player.heard() ?? -1
            let now = AVAudioTime.seconds(forHostTime: mach_absolute_time())
            // On a busy Mac, the answer can be old when it gets here.
            return now - asked > 0.002 ? nil : (heard, now)
        }
        func follow(to samples: Int) async throws {
            try await wait {
                guard let (heard, now) = await look() else { return false }
                if heard > 0 { looks.append((heard, now)) }
                // Not when it is there exactly, which it also is while it waits for the piece.
                for piece in [0, second / 2, second, second * 3 / 2] where heard > piece && reached[piece] == nil {
                    // This look may be a little late too, which is not the clock's fault. A jump would be.
                    reached[piece] = heard - piece < 2400 ? now - Double(heard - piece) / Double(second) : now
                }
                return heard >= samples
            }
        }
        #expect(await playing.player.heard() == nil)
        await playing.enqueue(0.5, click: true)
        await playing.enqueue(0.5, click: true)
        try await follow(to: second - 2400)
        // It moves evenly. The times above would not show short steps.
        let steps = looks.indices.compactMap { first in
            looks[first...].first { $0.time > looks[first].time + 0.02 }.map { next in
                Double(next.heard - looks[first].heard) / Double(second) - (next.time - looks[first].time)
            }
        }
        #expect(!steps.isEmpty && steps.allSatisfy { abs($0) < 0.01 }, "\(steps)")
        try await Task.sleep(for: .milliseconds(333))
        #expect(await playing.player.heard() == second)
        await playing.enqueue(0.5, click: true)
        // Well before its end, and so far that the click is not played again.
        try await follow(to: second * 11 / 8)
        playing.engine.stop()
        #expect(await playing.player.heard() == nil)
        playing.notifyOfChange()
        await playing.enqueue(0.5, click: true)
        try await follow(to: second * 2 - 2400)

        let times = clicks.all
        try #require(times.count == 4)
        for (piece, click) in zip(reached.keys.sorted(), times) {
            let late = reached[piece]! - click
            #expect(late > -0.012 && late < 0.03, "\(piece): \(late)")
        }
    }

    @Test(.needsSound) func playsPiecesInARow() async throws {
        let playing = try Playing()
        var returned: [Duration] = []
        for _ in 0..<5 {
            await playing.enqueue(0.4)
            returned.append(playing.time)
        }
        await playing.player.finish()
        // The third has to wait until the first has been heard.
        for (time, expected) in zip(returned + [playing.time], [0, 0, 0.4, 0.8, 1.2, 2]) {
            #expect(time >= .seconds(expected))
            #expect(time < .seconds(expected + 1.5))
        }
        #expect(!playing.interrupted.isSet)
    }

    @Test(.needsSound) func goesOnWithThePiecesAfterAChange() async throws {
        let playing = try Playing()
        let change = Task {
            try await playing.sleep(until: 0.6)
            playing.engine.stop()
            playing.notifyOfChange()
        }
        for _ in 0..<5 { await playing.enqueue(0.4) }
        await playing.player.finish()
        try await change.value
        #expect(playing.time >= .seconds(2))
        #expect(playing.time < .seconds(5))
        #expect(!playing.interrupted.isSet)
    }

    /// What has gone to the device but not to the ear yet is played again: 2.6 s in, only 1.6 s have been heard.
    @Test(.needsSound) func goesOnFromWhatWasHeardWithASlowDevice() async throws {
        let playing = try Playing(extraLatency: 1)
        let began = playing.time
        await playing.enqueue(3)
        try await playing.sleep(until: 2.6)
        try await expectToGoOn(playing, in: .seconds(3), since: began)
    }

    /// The first piece has been heard 1 s after the node is done with it, when the second one has long begun.
    @Test(.needsSound) func goesOnInTheSecondPieceWithASlowDevice() async throws {
        let playing = try Playing(extraLatency: 1)
        let began = playing.time
        await playing.enqueue(1)
        await playing.enqueue(2)
        try await playing.sleep(until: 3.6)
        try await expectToGoOn(playing, in: .seconds(2), since: began + .seconds(1))
    }

    /// The node has nothing to play for 0.7 s, so the second piece begins that much after the end of the first.
    @Test(.needsSound) func goesOnAfterAGapWithASlowDevice() async throws {
        let playing = try Playing(extraLatency: 1)
        await playing.enqueue(0.5)
        try await playing.sleep(until: 1.2)
        let began = playing.time
        await playing.enqueue(2)
        try await playing.sleep(until: 3.7)
        try await expectToGoOn(playing, in: .seconds(2), since: began)
    }

    /// Stops the engine in the last piece, which began at `began`, on a device with a latency of 1 s. Nothing that has
    /// not been heard may be lost, and little more than the 0.2 s that the player goes back may come twice. The limit is
    /// wide, for a busy Mac. At least 1.5 s have been heard, so it still shows when the whole piece comes again.
    private func expectToGoOn(_ playing: Playing, in piece: Duration, since began: Duration) async throws {
        let stopped = playing.time
        playing.engine.stop()
        playing.notifyOfChange()
        await playing.player.finish()
        // The end is heard 1 s after the node is done, too.
        let left = piece - (stopped - began - .seconds(1)) + .seconds(1)
        #expect(!playing.interrupted.isSet)
        #expect(playing.time - stopped > left)
        #expect(playing.time - stopped < left + .seconds(0.2 + 1))
    }

    /// The system can stop the engine at any moment, also between a look at `isRunning` and `play`, which would end the
    /// app. On systems before 27 this shows only that the player looks.
    @Test(.needsSound) func playingWithoutARunningEngine() throws {
        let (engine, node) = (AVAudioEngine(), AVAudioPlayerNode())
        engine.attach(node)
        engine.connect(node, to: engine.mainMixerNode, format: nil)
        engine.mainMixerNode.outputVolume = 0
        #expect(!Player.play(node, on: engine))
        try engine.start()
        #expect(Player.play(node, on: engine))
        engine.stop()
        #expect(!Player.play(node, on: engine))
    }

    /// The regular check, after 2 to 2.2 s, finds an engine that has stopped, and the notice comes only then.
    @Test(.needsSound) func checkComesBeforeTheNoticeOfAChange() async throws {
        let playing = try Playing()
        for _ in 0..<2 { await playing.enqueue(1.5) }
        try await playing.sleep(until: 1.7)
        playing.engine.stop()
        try await playing.sleep(until: 2.3)
        playing.notifyOfChange()
        await playing.player.finish()
        #expect(!playing.interrupted.isSet)
        #expect(playing.time >= .seconds(3))
    }

    /// On a busy phone, the news that a piece was heard may come late, and that of the next one on time.
    @Test(.needsSound) func lateNewsDoesNotEndTheSpeech() async throws {
        let playing = try Playing()
        await playing.enqueue(0.3)
        playing.delayNews(by: 0.5)
        for seconds in [0.2, 0.5, 1.5] { await playing.enqueue(seconds) }
        await playing.player.finish()
        #expect(!playing.interrupted.isSet)
        #expect(playing.time >= .seconds(2.5))
    }

    /// As after a suspension: the engine has dropped the last piece, and says so when it could have been heard.
    @Test(.needsSound) func lateNewsOfADroppedPiece() async throws {
        let playing = try Playing()
        await playing.enqueue(0.2)
        playing.delayNews(by: 1)
        await playing.enqueue(0.6)
        try await playing.sleep(until: 0.5)
        playing.engine.stop()
        await playing.player.finish()
        #expect(playing.interrupted.isSet)
    }

    #if os(iOS)
    @Test(.needsSound) func systemInterruptions() async throws {
        let headphonesGone = AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue
        let began = AVAudioSession.InterruptionType.began.rawValue
        for (name, info) in [
            (AVAudioSession.interruptionNotification, [AVAudioSessionInterruptionTypeKey: began]),
            (AVAudioSession.routeChangeNotification, [AVAudioSessionRouteChangeReasonKey: headphonesGone]),
            (AVAudioSession.mediaServicesWereResetNotification, [:]),
        ] {
            let tts = try await BokbokTTS(pico()) { quietPlayer() }
            let speech = Task { try await tts.speak(sentence) }
            try await Task.sleep(for: .milliseconds(700))
            NotificationCenter.default.post(name: name, object: nil, userInfo: info)
            await #expect(throws: BokbokError.interrupted) { try await speech.value }
        }
    }

    @Test(.needsSound, arguments: [true, false]) func audioSession(isManaged: Bool) async throws {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.ambient, mode: .default, options: .mixWithOthers)
        let tts = try await BokbokTTS(pico()) { Player(managesAudioSession: isManaged, volume: 0.001) }
        let speech = Task { try await tts.speak(sentence) }
        try await Task.sleep(for: .seconds(1))
        for _ in ["during", "after"] {
            #expect(session.category == (isManaged ? .playback : .ambient))
            #expect(session.mode == (isManaged ? .spokenAudio : .default))
            #expect(session.categoryOptions.contains(.duckOthers) == isManaged)
            _ = try await speech.value
        }
    }
    #endif

    // MARK: Helpers

    enum Moment: CaseIterable, Sendable { case computing, full, finishing }

    /// A speech that has reached a moment. `next` is the output of the one after it.
    private func speaking(
        at moment: Moment, next: FakeOutput = FakeOutput()
    ) async throws -> (BokbokTTS, FakeOutput, Task<SpeechResult, any Error>) {
        let output = FakeOutput(consumes: moment != .full, holdsFinish: true)
        let made = Flag()
        let fakes = Fakes { made.set() ? output : next }
        output.fakes = fakes
        let tts = moment == .computing ? try await openSlow { fakes.next() } : try await fakes.open()
        let text = moment == .finishing ? sentence : moment == .computing ? slowText : text
        let speech = Task { try await tts.speak(text) }
        try await output.until {
            switch moment {
            case .computing: $0.pieces == 1
            case .full: $0.pieces == 2
            case .finishing: $0.finishing
            }
        }
        if moment == .computing { try await Task.sleep(for: .milliseconds(20)) }
        return (tts, output, speech)
    }

    /// A speech of `sentence` whose output has all of it, and has not begun to play.
    private func speakingWords(
        slowClock: FakeOutput.SlowClock = .never
    ) async throws -> (FakeOutput, WordLog, Task<SpeechResult, any Error>) {
        let first = FakeOutput(holdsFinish: true, slowClock: slowClock)
        first.clock = 0
        let made = Flag()
        let fakes = Fakes { made.set() ? first : FakeOutput() }
        first.fakes = fakes
        let (tts, log) = (try await fakes.open(), WordLog())
        fakes.tts = tts
        let speech = Task {
            defer { _ = fakes }
            return try await tts.speak(sentence, onWord: log.add)
        }
        return (try await fakes.first(), log, speech)
    }

    /// Returns the speech that takes over, if one does.
    private func perform(
        _ end: End, on tts: BokbokTTS, _ speech: Task<SpeechResult, any Error>, _ output: FakeOutput?
    ) -> Task<Void, any Error>? {
        switch end {
        case .stop: tts.stop()
        case .cancel: speech.cancel()
        case .interrupt: output?.interrupt()
        case .close: tts.close()
        case .newSpeak: return Task { _ = try await tts.speak(sentence) }
        case .newStream: return Task { for try await _ in tts.stream(sentence) {} }
        }
        return nil
    }

    /// From an engine of its own.
    private func words(of text: String) async throws -> [SpokenWord] {
        var words: [SpokenWord] = []
        for try await piece in try await BokbokTTS(pico()).stream(text) { words += piece.words }
        return words
    }

    private func quietPlayer() -> Player { Player(managesAudioSession: true, volume: 0.001) }

    /// It goes on to its end, or has been interrupted, in the time that it needs and 3 s.
    private func expectWholeSpeech(
        _ speech: Task<SpeechResult, any Error>, since start: ContinuousClock.Instant
    ) async throws {
        do {
            let result = try await speech.value
            let took = ContinuousClock.now - start
            #expect(took >= result.audio)
            #expect(took < result.audio + result.firstAudio + .seconds(3))
        } catch BokbokError.interrupted {
            #expect(ContinuousClock.now - start < .seconds(6))
        }
    }
} }

/// A real player that has started, without a speech.
final class Playing: @unchecked Sendable {
    let player: Player
    /// Another one after a pause.
    var engine: AVAudioEngine { player.audioEngine! }
    let interrupted = Flag()
    let start: ContinuousClock.Instant

    init(extraLatency: Double = 0) throws {
        // Almost silent, because of the clicks.
        player = Player(managesAudioSession: true, volume: 0.001, extraLatency: extraLatency)
        let (player, interrupted) = (player, interrupted)
        try player.start { _ in
            interrupted.set()
            player.stop()
        }
        start = .now
    }

    deinit { player.stop() }

    var time: Duration { ContinuousClock.now - start }

    func enqueue(_ seconds: Double, click: Bool = false) async {
        var samples = [Float](repeating: 0, count: Int(seconds * 24_000))
        if click { samples[0] = 1 }
        await player.enqueue(samples)
    }

    /// The times at which the clicks from now on reach the ear, in seconds of the host's clock.
    func clicks() -> Clicks {
        let node = node
        let clicks = Clicks()
        let latency = node.outputPresentationLatency
        node.installTap(onBus: 0, bufferSize: 1024, format: nil) { @Sendable buffer, time in
            let samples = UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength))
            let start = AVAudioTime.seconds(forHostTime: time.hostTime) + latency
            for (index, sample) in samples.enumerated() where sample > 0.5 {
                clicks.add(start + Double(index) / 24_000)
            }
        }
        return clicks
    }

    private var node: AVAudioPlayerNode {
        engine.attachedNodes.compactMap { $0 as? AVAudioPlayerNode }.first!
    }

    func sleep(until seconds: Double) async throws {
        try await Task.sleep(until: start + .seconds(seconds))
    }

    func notifyOfChange() {
        NotificationCenter.default.post(name: .AVAudioEngineConfigurationChange, object: engine)
    }

    /// Holds up the thread on which the node reports, once all that is scheduled now has been heard.
    func delayNews(by seconds: Double) {
        _ = player.audioEngine // waits for the player's queue, so that this comes after the pieces before it
        let node = node
        let buffer = AVAudioPCMBuffer(pcmFormat: node.outputFormat(forBus: 0), frameCapacity: 240)!
        buffer.frameLength = 240
        node.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { _ in
            Thread.sleep(forTimeInterval: seconds)
        }
    }
}

final class Clicks: Sendable {
    private let times = OSAllocatedUnfairLock(initialState: [Double]())
    var all: [Double] { times.withLock { $0 } }
    func add(_ time: Double) { times.withLock { $0.append(time) } }
}

/// The words that an app has been told, and when.
final class WordLog: Sendable {
    private let state = OSAllocatedUnfairLock(initialState: [(word: SpokenWord, time: ContinuousClock.Instant)]())
    var all: [SpokenWord] { state.withLock { $0.map(\.word) } }
    var times: [ContinuousClock.Instant] { state.withLock { $0.map(\.time) } }
    @Sendable func add(_ word: SpokenWord) { state.withLock { $0.append((word, .now)) } }
}

final class Flag: Sendable {
    private let value = OSAllocatedUnfairLock(initialState: false)
    var isSet: Bool { value.withLock { $0 } }
    /// Returns whether this was the first time.
    @discardableResult func set() -> Bool {
        value.withLock { value in
            defer { value = true }
            return !value
        }
    }
}

/// The outputs that an engine has made, one per speech.
final class Fakes: Sendable {
    private let made = OSAllocatedUnfairLock(initialState: [FakeOutput]())
    private let make: @Sendable () -> FakeOutput
    private let engine = OSAllocatedUnfairLock<BokbokTTS?>(initialState: nil)
    /// If the test has put it here.
    var tts: BokbokTTS? {
        get { engine.withLock { $0 } }
        set { engine.withLock { $0 = newValue } }
    }

    init(_ make: @escaping @Sendable () -> FakeOutput) { self.make = make }

    var all: [FakeOutput] { made.withLock { $0 } }

    func open() async throws -> BokbokTTS {
        try await BokbokTTS(pico()) { [self] in next() }
    }

    func next() -> FakeOutput {
        let output = make()
        made.withLock { $0.append(output) }
        return output
    }

    func first() async throws -> FakeOutput { try await number(0) }
    func second() async throws -> FakeOutput { try await number(1) }

    private func number(_ index: Int) async throws -> FakeOutput {
        try await wait { all.count > index }
        return all[index]
    }
}

extension Trait where Self == ConditionTrait {
    /// For tests with the real player. A machine without any sound output, as in a data centre, sets `BB_NO_SOUND=1`.
    static var needsSound: Self {
        .disabled(if: ProcessInfo.processInfo.environment["BB_NO_SOUND"] == "1", "It needs a sound output.")
    }
}

struct WaitedTooLong: Error {}

/// Waits for a condition, but not forever.
func wait(
    isolation: isolated (any Actor)? = #isolation, until condition: () async throws -> Bool
) async throws {
    let deadline = ContinuousClock.now + .seconds(30)
    while try await !condition() {
        if ContinuousClock.now > deadline { throw WaitedTooLong() }
        try await Task.sleep(for: .milliseconds(1))
    }
}

/// Plays everything at once, or keeps it.
final class FakeOutput: AudioOutput, @unchecked Sendable {
    struct State {
        var started = false
        var stopped = false
        var paused = false
        var pauses = 0
        var finishing = false
        var pieces = 0
        var samples = 0
        var onInterruption: (@Sendable (String?) -> Void)?
        var waiting: [CheckedContinuation<Void, Never>] = []
        /// Instead of what it has got.
        var clock: Int??
        var looks = 0
        /// Since the first look, if the clock runs.
        var ranSince: ContinuousClock.Instant?
        var waitingForClock: CheckedContinuation<Int?, Never>?
    }

    private let state = OSAllocatedUnfairLock(initialState: State())
    private let consumes: Bool
    private let holdsFinish: Bool
    private let startError: (any Error)?
    /// When it takes 2 s to tell the time, unless it is stopped meanwhile.
    enum SlowClock { case never, always, onceStopped }
    private let slowClock: SlowClock
    private let runsFrom: Int?
    /// Whether the system allows it to go on, and how long that takes.
    private let resuming = OSAllocatedUnfairLock(initialState: (allowed: true, delay: 0.0))
    var allowsResume: Bool {
        get { resuming.withLock { $0.allowed } }
        set { resuming.withLock { $0.allowed = newValue } }
    }
    var resumeDelay: Double {
        get { resuming.withLock { $0.delay } }
        set { resuming.withLock { $0.delay = newValue } }
    }
    private let queue = DispatchQueue(label: "FakeOutput")
    weak var fakes: Fakes?

    init(
        consumes: Bool = true, holdsFinish: Bool = false, startError: (any Error)? = nil,
        slowClock: SlowClock = .never, runsFrom: Int? = nil
    ) {
        self.slowClock = slowClock
        self.runsFrom = runsFrom
        self.consumes = consumes
        self.holdsFinish = holdsFinish
        self.startError = startError
    }

    var started: Bool { state.withLock { $0.started } }
    var stopped: Bool { state.withLock { $0.stopped } }
    var paused: Bool { state.withLock { $0.paused } }
    var pauses: Int { state.withLock { $0.pauses } }
    var pieces: Int { state.withLock { $0.pieces } }
    var samples: Int { state.withLock { $0.samples } }
    /// How often somebody has asked for its clock.
    var looks: Int { state.withLock { $0.looks } }
    /// What it says that has been heard.
    var clock: Int? {
        get { state.withLock { $0.clock ?? $0.samples } }
        set { state.withLock { $0.clock = .some(newValue) } }
    }

    var ranSince: ContinuousClock.Instant? { state.withLock { $0.ranSince } }

    func heard() async -> Int? {
        if slowClock == .always || slowClock == .onceStopped && stopped { return await heardLate() }
        return state.withLock { state in
            state.looks += 1
            if state.paused { return nil }
            if let runsFrom {
                let since = state.ranSince ?? .now
                state.ranSince = since
                return runsFrom + Int((ContinuousClock.now - since) / .samples(1))
            }
            return state.clock ?? state.samples
        }
    }

    private func heardLate() async -> Int? {
        await withCheckedContinuation { continuation in
            state.withLock { state in
                state.looks += 1
                state.waitingForClock = continuation
            }
            DispatchQueue.global().asyncAfter(deadline: .now() + 2) { [state] in
                let (waiting, clock) = state.withLock { ($0.waitingForClock.take(), $0.clock ?? $0.samples) }
                waiting?.resume(returning: clock)
            }
        }
    }

    func start(onInterruption: @escaping @Sendable (String?) -> Void) throws {
        if let startError { throw startError }
        state.withLock {
            precondition(!$0.started)
            $0.started = true
            $0.onInterruption = onInterruption
        }
    }

    func enqueue(_ samples: [Float]) async {
        await hold { state in
            state.pieces += 1
            state.samples += samples.count
            return !self.consumes && state.pieces >= 2
        }
    }

    func finish() async {
        await hold { state in
            state.finishing = true
            return self.holdsFinish || state.paused
        }
    }

    func pause() {
        queue.async { [state] in state.withLock { ($0.paused, $0.pauses) = (true, $0.pauses + 1) } }
    }

    func resume(_ done: @escaping @Sendable (Bool) -> Void) {
        queue.async { [self] in
            Thread.sleep(forTimeInterval: resumeDelay)
            let succeeds = allowsResume
            let goesOn = state.withLock { state in
                if succeeds { state.paused = false }
                return !state.stopped && succeeds
            }
            done(goesOn)
            if goesOn, !holdsFinish, consumes { releaseAll() }
        }
    }

    func stop() {
        let waiting = state.withLock { state in
            state.stopped = true
            return state.waitingForClock.take()
        }
        waiting?.resume(returning: nil)
        releaseAll()
    }

    /// With `failure`, it cannot be repaired.
    func interrupt(failure: String? = nil) { state.withLock { $0.onInterruption }?(failure) }

    func releaseAll() {
        let waiting = state.withLock { state in
            defer { state.waiting = [] }
            return state.waiting
        }
        waiting.forEach { $0.resume() }
    }

    func until(_ condition: @Sendable (State) -> Bool) async throws {
        try await wait { state.withLock { condition($0) } }
    }

    private func hold(_ needed: @Sendable (inout State) -> Bool) async {
        await withCheckedContinuation { continuation in
            let waits = state.withLock { state in
                guard needed(&state), !state.stopped else { return false }
                state.waiting.append(continuation)
                return true
            }
            if !waits { continuation.resume() }
        }
    }
}
