import AVFoundation
import Foundation
import os
import Testing
@testable import KittenOxide

extension AllTests { @Suite struct PauseTests {
    /// At least 4 pieces.
    let text = String(repeating: "One more sentence about the kitten and the moon. ", count: 40)
    let sentence = "Hello there, this is the kitten."

    // MARK: With a fake output

    @Test func onlySpeakCanBePaused() async throws {
        let tts = try await KittenTTS(pico())
        #expect(tts.state == .idle)
        var stream = tts.stream(text).makeAsyncIterator()
        #expect(try await stream.next() != nil)
        tts.pause()
        #expect(tts.state == .idle)
        #expect(await !tts.resume())
        #expect(try await stream.next() != nil)

        let folder = Folder()
        try folder.write(Data(), "speech.wav")
        let saving = Task { try await tts.save(text, to: folder.url.appendingPathComponent("speech.wav")) }
        try await Task.sleep(for: .milliseconds(20))
        tts.pause()
        #expect(tts.state == .idle)
        #expect(try await saving.value.audio > .seconds(60))
    }

    @Test func speakWaitsDuringAPause() async throws {
        let (tts, output, speech) = try await speaking(holdsFinish: false, slowly: true)
        let returned = Flag()
        let waiting = Task {
            defer { returned.set() }
            return try await speech.value
        }
        #expect(tts.state == .speaking)
        tts.pause()
        #expect(tts.state == .paused)
        try await wait { output.paused }
        tts.pause()
        #expect(tts.state == .paused)
        try await output.until { $0.finishing }
        try await Task.sleep(for: .milliseconds(200))
        #expect(!returned.isSet && !output.stopped)
        #expect(await tts.resume())
        #expect(try await waiting.value.audio > .zero)
        #expect(tts.state == .idle)
        // Nothing is left to be paused.
        tts.pause()
        #expect(tts.state == .idle)
        #expect(await !tts.resume())
    }

    /// The first piece takes about 3 s.
    @Test func pauseBeforeTheFirstSound() async throws {
        let fakes = Fakes { FakeOutput() }
        let tts = try await openSlow { fakes.next() }
        let speech = Task { try await tts.speak(slowText) }
        try await wait { tts.state == .speaking }
        tts.pause()
        let output = try await fakes.first()
        try await wait { output.paused }
        #expect(!output.started)
        try await output.until { $0.finishing }
        #expect(output.paused && tts.state == .paused)
        #expect(await tts.resume())
        #expect(try await speech.value.audio == .samples(output.samples))
    }

    /// The end of a text that is not worth a sound, and errors before the first one.
    @Test func idleAfterSpeechesThatDoNotBegin() async throws {
        let fakes = Fakes { FakeOutput(startError: CocoaError(.featureUnsupported)) }
        for interruptions in [InterruptionBehavior.stop, .pause] {
            let tts = try await KittenTTS(pico(), interruptions: interruptions) { fakes.next() }
            try await tts.speak("")
            #expect(tts.state == .idle)
            _ = try? await tts.speak(sentence, voice: "nobody")
            #expect(tts.state == .idle)
            // A failure at the start is an error with either option.
            await #expect {
                try await tts.speak(sentence)
            } throws: { error in
                guard case .audioOutput? = error as? KittenError else { return false }
                return true
            }
            #expect(tts.state == .idle)
        }
    }

    @Test func badInputDoesNotEndThePause() async throws {
        let (tts, output, speech) = try await speaking()
        tts.pause()
        await #expect(throws: KittenError.unknownVoice("nobody")) { try await tts.speak(sentence, voice: "nobody") }
        #expect(tts.state == .paused && !output.stopped)
        tts.stop()
        _ = try await speech.value
    }

    @Test func theSystemMayRefuseToResume() async throws {
        let (tts, output, speech) = try await speaking()
        tts.pause()
        output.allowsResume = false
        for _ in 0..<2 {
            #expect(await !tts.resume())
            #expect(tts.state == .paused)
        }
        output.allowsResume = true
        #expect(await tts.resume())
        #expect(tts.state == .speaking)
        output.releaseAll()
        _ = try await speech.value
    }

    /// During a call, while the model still computes. With the default option too.
    @Test(arguments: [InterruptionBehavior.stop, .pause])
    func theSystemMayRefuseBeforeTheFirstSound(_ interruptions: InterruptionBehavior) async throws {
        let session = FakeSession()
        session.refuses = true
        let player = Player(managesAudioSession: true, session: session.session)
        let tts = try await openSlow(interruptions: interruptions) { player }
        let speech = Task { try await tts.speak(slowText) }
        try await wait { tts.state == .speaking }
        tts.pause()
        #expect(await !tts.resume())
        #expect(tts.state == .paused)
        // It has the session at once, and gives it back with the next pause.
        session.refuses = false
        #expect(await tts.resume())
        #expect(tts.state == .speaking && session.users == 1)
        tts.pause()
        try await wait { session.users == 0 }
        #expect(await tts.resume())
        #expect(session.users == 1)
        #expect(player.audioEngine == nil, "the first piece came too early for this test")
        switch interruptions {
        case .stop: tts.stop()
        default: speech.cancel()
        }
        _ = await speech.result
        try await wait { session.users == 0 }
    }

    /// A session can be had later, so with `.pause` that is no error.
    @Test func theSystemMayRefuseTheStart() async throws {
        for interruptions in [InterruptionBehavior.stop, .pause] {
            let session = FakeSession()
            session.refuses = true
            let tts = try await KittenTTS(pico(), interruptions: interruptions) {
                Player(managesAudioSession: true, session: session.session)
            }
            let speech = Task { try await tts.speak(sentence) }
            if interruptions == .stop {
                await #expect(throws: KittenError.audioOutput("refused")) { try await speech.value }
            } else {
                try await wait { tts.state == .paused }
                #expect(await !tts.resume())
                #expect(tts.state == .paused)
                tts.stop()
                _ = try await speech.value
            }
            #expect(session.users == 0)
        }
    }

    /// During a call, the session may be had, or be the app's own, and only the engine is refused.
    @Test(arguments: [true, false]) func theSystemMayRefuseTheEngine(_ managed: Bool) async throws {
        let (session, starts) = (FakeSession(), FakeStarts())
        starts.error = FakeStarts.insufficientPriority
        let tts = try await KittenTTS(pico(), interruptions: .pause) {
            Player(managesAudioSession: managed, session: session.session, startEngine: starts.start)
        }
        let speech = Task { try await tts.speak(sentence) }
        try await wait { tts.state == .paused }
        for _ in 0..<3 {
            #expect(await !tts.resume())
            #expect(tts.state == .paused && session.users == 0)
        }
        // Any other failure is one.
        starts.error = CocoaError(.featureUnsupported)
        #expect(await !tts.resume())
        await #expect {
            try await speech.value
        } throws: { error in
            guard case .audioOutput? = error as? KittenError else { return false }
            return true
        }
        #expect(tts.state == .idle && session.users == 0)
    }

    /// Such as an output that cannot be started again.
    @Test(arguments: [InterruptionBehavior.stop, .pause])
    func failureThatResumeCannotRepair(_ interruptions: InterruptionBehavior) async throws {
        let (tts, output, speech) = try await speaking(interruptions: interruptions)
        tts.pause()
        output.interrupt(failure: "broken")
        await #expect(throws: KittenError.audioOutput("broken")) { try await speech.value }
        #expect(await !tts.resume())
        #expect(tts.state == .idle && output.stopped)
    }

    @Test func wordsWaitDuringAPause() async throws {
        var expected: [SpokenWord] = []
        for try await piece in try await KittenTTS(pico()).stream(sentence) { expected += piece.words }
        let (output, log) = (FakeOutput(holdsFinish: true), WordLog())
        output.clock = 0
        let tts = try await KittenTTS(pico()) { output }
        let speech = Task { try await tts.speak(sentence, onWord: log.add) }
        try await output.until { $0.finishing }
        output.clock = Int(expected[2].start / .samples(1)) + 240
        try await wait { log.all.count == 3 }

        tts.pause()
        output.clock = .max // what comes from an output that has not noticed the pause yet
        try await Task.sleep(for: .milliseconds(100))
        let looks = output.looks
        try await Task.sleep(for: .milliseconds(500))
        #expect(log.all.count == 3)
        #expect(output.looks == looks, "it asks for the clock although nothing moves")

        // A fifth of a second earlier.
        output.clock = Int(expected[2].start / .samples(1)) - 4560
        #expect(await tts.resume())
        try await Task.sleep(for: .milliseconds(100))
        #expect(log.all.count == 3)
        output.clock = .max
        try await wait { log.all.count == expected.count }
        output.releaseAll()
        _ = try await speech.value
        #expect(log.all == expected)
    }

    enum End: CaseIterable, Sendable { case stop, cancel, close, newSpeak, newStream }

    @Test(arguments: End.allCases) func endsWhilePaused(_ end: End) async throws {
        let next = FakeOutput(holdsFinish: true)
        let (tts, output, speech) = try await speaking(next: next)
        tts.pause()
        let start = ContinuousClock.now
        var newer: Task<Void, any Error>?
        switch end {
        case .stop: tts.stop()
        case .cancel: speech.cancel()
        case .close: tts.close()
        case .newSpeak: newer = Task { _ = try await tts.speak(sentence) }
        case .newStream: newer = Task { for try await _ in tts.stream(sentence) {} }
        }
        let result = await speech.result
        #expect(ContinuousClock.now - start < atOnce)
        #expect(output.stopped)
        switch (end, result) {
        case (.stop, .success), (.cancel, .failure(is CancellationError)), (.close, .failure(KittenError.closed)),
            (.newSpeak, .failure(KittenError.replaced)), (.newStream, .failure(KittenError.replaced)): break
        default: Issue.record("\(end): \(result)")
        }
        // The new one is not paused, and the pause does not touch it.
        #expect(tts.state == (end == .newSpeak ? .speaking : .idle))
        if end == .newSpeak {
            try await next.until { $0.finishing }
            #expect(!next.paused)
            next.releaseAll()
        }
        try await newer?.value
        #expect(tts.state == .idle)
    }

    @Test func interruptionPauses() async throws {
        let (tts, output, speech) = try await speaking(interruptions: .pause)
        output.interrupt()
        #expect(tts.state == .paused)
        try await wait { output.paused }
        // While it is paused already.
        output.interrupt()
        #expect(tts.state == .paused && !output.stopped)
        #expect(await tts.resume())
        output.releaseAll()
        #expect(try await speech.value.audio == .samples(output.samples))
        // Late news from an old output does not touch a new speech.
        let next = Task { try await tts.speak(sentence) }
        let newer = try await output.fakes!.second()
        try await newer.until { $0.started }
        output.interrupt()
        #expect(!newer.paused)
        _ = try await next.value
    }

    @Test func interruptionEndsAPausedSpeechWithStop() async throws {
        let (tts, output, speech) = try await speaking()
        tts.pause()
        output.interrupt() // on its way when the pause came
        await #expect(throws: KittenError.interrupted) { try await speech.value }
        #expect(tts.state == .idle)
    }

    /// The pause comes while the output is starting again, and has to win.
    @Test func pauseWhileItResumes() async throws {
        let (tts, output, speech) = try await speaking()
        tts.pause()
        output.resumeDelay = 0.2
        async let resumed = tts.resume()
        try await Task.sleep(for: .milliseconds(50))
        tts.pause()
        #expect(await !resumed)
        try await wait { output.pauses == 2 }
        #expect(output.paused && tts.state == .paused)
        // Two at once are one.
        async let first = tts.resume()
        async let second = tts.resume()
        let both = await [first, second]
        #expect(both == [true, true])
        #expect(tts.state == .speaking && !output.paused)
        // And a stop wins too.
        tts.pause()
        async let late = tts.resume()
        try await Task.sleep(for: .milliseconds(50))
        tts.stop()
        #expect(await !late)
        #expect(tts.state == .idle)
        _ = try await speech.value
    }

    @Test func thePauseDoesNotCount() async throws {
        let (tts, output, speech) = try await speaking()
        let start = ContinuousClock.now
        tts.pause()
        try await Task.sleep(for: .seconds(1))
        #expect(await tts.resume())
        output.releaseAll()
        let result = try await speech.value
        #expect(ContinuousClock.now - start > .seconds(1))
        #expect(result.audio == .samples(output.samples))
        #expect(result.computing < .seconds(1) && result.firstAudio < .seconds(1))
    }

    // MARK: States

    @Test func statesComeInOrder() async throws {
        let (tts, output, speech) = try await speaking()
        let seen = OSAllocatedUnfairLock(initialState: [SpeechState]())
        let watching = Task {
            for await state in tts.states { seen.withLock { $0.append(state) } }
        }
        func see(_ count: Int) async throws { try await wait { seen.withLock { $0.count } == count } }
        try await see(1)
        tts.pause()
        try await see(2)
        #expect(await tts.resume())
        try await see(3)
        output.releaseAll()
        _ = try await speech.value
        try await see(4)
        tts.close()
        await watching.value // which ends
        #expect(seen.withLock { $0 } == [.speaking, .paused, .speaking, .idle])
        var closed = tts.states.makeAsyncIterator()
        #expect(await closed.next() == .idle)
        #expect(await closed.next() == nil)
    }

    @Test func statesEndWithTheEngine() async throws {
        var tts: KittenTTS? = try await KittenTTS(pico())
        let states = try #require(tts?.states)
        tts = nil
        for await _ in states {}
    }

    // MARK: Races

    /// Whatever comes in whatever order: every call returns, and `speak` ends.
    @Test func randomSequences() async throws {
        let fakes = Fakes { FakeOutput(holdsFinish: Bool.random()) }
        let tts = try await KittenTTS(pico(), interruptions: .pause) { fakes.next() }
        try await expectNoHang(tts, rounds: 300, pause: 0...3) { fakes.all.last?.interrupt() }
    }

    // MARK: With the real one, almost silent

    @Test(.needsSound) func randomSequencesWithTheRealPlayer() async throws {
        let players = OSAllocatedUnfairLock(initialState: [Player]())
        let tts = try await KittenTTS(pico(), interruptions: .pause) {
            let player = Player(managesAudioSession: true, volume: 0.001)
            players.withLock { $0.append(player) }
            return player
        }
        try await expectNoHang(tts, rounds: 100, pause: 0...60) {
            let engine = players.withLock { $0.last }?.audioEngine
            engine?.stop()
            NotificationCenter.default.post(name: .AVAudioEngineConfigurationChange, object: engine)
        }
        // Everything has been given back.
        for player in players.withLock({ $0 }) { try await wait { player.audioEngine == nil } }
    }

    /// Longer than any of the player's checks. The words show that nothing is lost, and that each comes once.
    @Test(.needsSound) func pausesAndGoesOn() async throws {
        let player = Player(managesAudioSession: true, volume: 0.001)
        let (tts, log) = (try await KittenTTS(pico()) { player }, WordLog())
        let speech = Task { try await tts.speak(sentence, onWord: log.add) }
        try await wait { log.all.count == 2 }
        tts.pause()
        let count = log.all.count
        // No engine, so there is nothing that a check could find to be still, and no audio session is held.
        try await wait { player.audioEngine == nil }
        try await Task.sleep(for: .seconds(5))
        #expect(log.all.count == count && tts.state == .paused)
        #expect(await tts.resume())
        #expect(player.audioEngine?.isRunning == true)
        _ = try await speech.value
        var expected: [SpokenWord] = []
        for try await piece in try await KittenTTS(pico()).stream(sentence) { expected += piece.words }
        #expect(log.all == expected)
    }

    /// What is heard after the pause is at most a fifth of a second before what was heard last. The slow device has
    /// 0.5 s on their way to the ear, which are gone.
    @Test(.needsSound, arguments: [0, 0.5]) func goesOnWhereItStopped(_ latency: Double) async throws {
        let playing = try Playing(extraLatency: latency)
        let filling = Task { for _ in 0..<4 { await playing.enqueue(1) } }
        for second in [0.6, 1.4, 1.5] {
            try await wait { await playing.player.heard() ?? 0 > Int(second * 24_000) }
            let before = try #require(await playing.player.heard())
            playing.player.pause()
            #expect(await playing.player.heard() == nil)
            try await Task.sleep(for: .milliseconds(300))
            #expect(await resume(playing.player))
            // Its clock begins before the first new sound is heard, with what is on the way.
            let heard = OSAllocatedUnfairLock<Int?>(initialState: nil)
            try await wait {
                let place = await playing.player.heard()
                heard.withLock { $0 = place }
                return place != nil
            }
            let back = before - (try #require(heard.withLock { $0 })) - Int(latency * 24_000)
            #expect(back < 4800 && back > -2400, "\(second) s: \(back) samples")
        }
        #expect(!playing.interrupted.isSet)
        playing.player.stop()
        await filling.value
    }

    /// Nobody gets anywhere by pausing again at once, but nothing is heard over and over either.
    @Test(.needsSound) func pausesInARowDoNotGoBack() async throws {
        let playing = try Playing()
        await playing.enqueue(3)
        try await playing.sleep(until: 1)
        for _ in 0..<10 {
            playing.player.pause()
            #expect(await resume(playing.player))
        }
        let start = ContinuousClock.now
        await playing.player.finish()
        #expect(ContinuousClock.now - start > .seconds(1.5))
        #expect(ContinuousClock.now - start < .seconds(3))
        #expect(!playing.interrupted.isSet)
    }

    @Test(.needsSound) func pauseBeforeTheRealPlayerStarts() async throws {
        let player = Player(managesAudioSession: true, volume: 0.001)
        player.pause()
        try player.start { _ in Issue.record("interrupted") }
        #expect(player.audioEngine == nil)
        await player.enqueue([Float](repeating: 0, count: 12_000))
        let finished = Flag()
        let finishing = Task {
            await player.finish()
            finished.set()
        }
        try await Task.sleep(for: .seconds(1))
        #expect(!finished.isSet)
        #expect(player.audioEngine == nil)
        let start = ContinuousClock.now
        #expect(await resume(player))
        await finishing.value
        #expect(ContinuousClock.now - start > .milliseconds(500))
    }

    /// All has been heard, and the next piece is still being computed.
    @Test(.needsSound) func pauseBetweenPieces() async throws {
        let playing = try Playing()
        await playing.enqueue(0.3)
        try await playing.sleep(until: 1)
        playing.player.pause()
        let (player, finished) = (playing.player, Flag())
        let finishing = Task {
            await player.enqueue([Float](repeating: 0, count: 12_000))
            await player.finish()
            finished.set()
        }
        try await Task.sleep(for: .seconds(1))
        #expect(!finished.isSet)
        #expect(await resume(player))
        await finishing.value
        #expect(!playing.interrupted.isSet)
    }

    /// The old engine is gone by then, and the new one takes the output that there is.
    @Test(.needsSound) func outputChangesDuringAPause() async throws {
        let playing = try Playing()
        await playing.enqueue(1.5)
        try await playing.sleep(until: 0.5)
        let old = playing.engine
        // Also if it stops just before the pause, and the news come after it.
        old.stop()
        playing.player.pause()
        NotificationCenter.default.post(name: .AVAudioEngineConfigurationChange, object: old)
        #expect(playing.player.audioEngine == nil)
        #expect(await resume(playing.player))
        NotificationCenter.default.post(name: .AVAudioEngineConfigurationChange, object: old)
        let start = ContinuousClock.now
        await playing.player.finish()
        #expect(ContinuousClock.now - start > .milliseconds(900))
        #expect(ContinuousClock.now - start < .milliseconds(2300))
        #expect(!playing.interrupted.isSet)
    }

    /// As after the system suspended the app: the sound has stopped, and nobody said so.
    @Test(.needsSound) func soundThatStopsPauses() async throws {
        let player = Player(managesAudioSession: true, volume: 0.001)
        let (tts, log) = (try await KittenTTS(pico(), interruptions: .pause) { player }, WordLog())
        let speech = Task { try await tts.speak(sentence, onWord: log.add) }
        try await wait { log.all.count == 2 }
        try #require(player.audioEngine).stop()
        try await wait { tts.state == .paused }
        try await wait { player.audioEngine == nil }
        #expect(log.all.count <= 3)
        let start = ContinuousClock.now
        #expect(await tts.resume())
        let result = try await speech.value
        // It knows where it was, although the clock went on for long.
        let left = result.audio - log.all[1].start
        #expect(ContinuousClock.now - start > left - .milliseconds(100))
        #expect(ContinuousClock.now - start < left + .seconds(1.5))
        #expect(log.all.count == 6)
    }

    /// Otherwise somebody could resume it forever.
    @Test(.needsSound) func soundThatStopsAgainAtOnceIsAnError() async throws {
        let player = Player(managesAudioSession: true, volume: 0.001)
        let tts = try await KittenTTS(pico(), interruptions: .pause) { player }
        let speech = Task { try await tts.speak(text) }
        try await wait { await player.heard() ?? 0 > 4800 }
        // Once it has played for a while, it may stop again.
        for _ in 0..<2 {
            try #require(player.audioEngine).stop()
            try await wait { tts.state == .paused }
            #expect(await tts.resume())
            let from = try await position(player)
            try await wait { await player.heard() ?? 0 > from + 24_000 }
        }
        try #require(player.audioEngine).stop()
        try await wait { tts.state == .paused }
        #expect(await tts.resume())
        try #require(player.audioEngine).stop()
        await #expect {
            try await speech.value
        } throws: { error in
            guard case .audioOutput? = error as? KittenError else { return false }
            return true
        }
        #expect(tts.state == .idle)
        #expect(player.audioEngine == nil)
    }

    /// The second change comes before the player has noticed the pause for the first one.
    @Test(.needsSound) func twoChangesAtOnceAreOneFailure() async throws {
        let starts = FakeStarts()
        let player = Player(managesAudioSession: true, volume: 0.001, startEngine: starts.start)
        let tts = try await KittenTTS(pico(), interruptions: .pause) { player }
        let speech = Task { try await tts.speak(sentence) }
        try await wait { await player.heard() ?? 0 > 4800 }
        let engine = try #require(player.audioEngine)
        starts.error = CocoaError(.featureUnsupported)
        player.queue.suspend()
        for _ in 0..<2 { NotificationCenter.default.post(name: .AVAudioEngineConfigurationChange, object: engine) }
        player.queue.resume()
        try await wait { tts.state != .speaking }
        try await wait { player.audioEngine == nil }
        #expect(tts.state == .paused)
        starts.error = nil
        #expect(await tts.resume())
        #expect(try await speech.value.audio > .zero)
    }

    /// The session that an early `resume` has taken is the one of the speech.
    @Test(.needsSound) func holdsOneSession() async throws {
        let session = FakeSession()
        let player = Player(managesAudioSession: true, volume: 0.001, session: session.session)
        player.pause()
        #expect(await resume(player))
        #expect(session.users == 1)
        try player.start { _ in Issue.record("interrupted") }
        #expect(session.users == 1)
        await player.enqueue([Float](repeating: 0, count: 12_000))
        player.pause()
        session.refuses = true
        #expect(await !resume(player))
        #expect(session.users == 0 && player.audioEngine == nil)
        session.refuses = false
        #expect(await resume(player))
        #expect(session.users == 1)
        await player.finish()
        #expect(session.users == 0)
    }

    @Test(.needsSound, arguments: End.allCases) func endsWhileTheRealPlayerIsPaused(_ end: End) async throws {
        let player = Player(managesAudioSession: true, volume: 0.001)
        let made = Flag()
        let tts = try await KittenTTS(pico()) {
            made.set() ? player as any AudioOutput : FakeOutput()
        }
        let speech = Task { try await tts.speak(text) }
        try await wait { player.audioEngine?.isRunning == true }
        tts.pause()
        try await Task.sleep(for: .milliseconds(200))
        let start = ContinuousClock.now
        var newer: Task<Void, any Error>?
        switch end {
        case .stop: tts.stop()
        case .cancel: speech.cancel()
        case .close: tts.close()
        case .newSpeak: newer = Task { _ = try await tts.speak(sentence) }
        case .newStream: newer = Task { for try await _ in tts.stream(sentence) {} }
        }
        _ = await speech.result
        #expect(ContinuousClock.now - start < atOnce)
        try await newer?.value
        let goesOn = await resume(player)
        #expect(!goesOn)
        #expect(player.audioEngine == nil)
    }

    #if os(iOS)
    // MARK: The audio session

    private static let headphonesGone = [
        AVAudioSessionRouteChangeReasonKey: AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue,
    ]
    private static let began = [AVAudioSessionInterruptionTypeKey: AVAudioSession.InterruptionType.began.rawValue]

    @Test(.needsSound) func releasesTheSessionDuringAPause() async throws {
        #expect(AudioSession.isFree)
        let player = Player(managesAudioSession: true, volume: 0.001)
        let tts = try await KittenTTS(pico()) { player }
        let speech = Task { try await tts.speak(sentence) }
        try await wait { player.audioEngine?.isRunning == true }
        #expect(!AudioSession.isFree)
        tts.pause()
        try await wait { AudioSession.isFree }
        // As if the app had used it meanwhile.
        try AVAudioSession.sharedInstance().setCategory(.ambient)
        #expect(await tts.resume())
        #expect(!AudioSession.isFree)
        #expect(AVAudioSession.sharedInstance().category == .playback)
        _ = try await speech.value
        #expect(AudioSession.isFree)
    }

    @Test(.needsSound) func theSystemPausesTheSpeech() async throws {
        for (name, info, managed) in [
            (AVAudioSession.interruptionNotification, Self.began, true),
            (AVAudioSession.interruptionNotification, Self.began, false),
            (AVAudioSession.routeChangeNotification, Self.headphonesGone, true),
            (AVAudioSession.mediaServicesWereResetNotification, [:], true),
        ] {
            let player = Player(managesAudioSession: managed, volume: 0.001)
            let tts = try await KittenTTS(pico(), interruptions: .pause) { player }
            let speech = Task { try await tts.speak(sentence) }
            try await wait { player.audioEngine?.isRunning == true }
            NotificationCenter.default.post(name: name, object: nil, userInfo: info)
            try await wait { tts.state == .paused }
            #expect(await tts.resume())
            _ = try await speech.value
        }
    }

    /// The headphones are then the business of the app.
    @Test(.needsSound, arguments: [InterruptionBehavior.stop, .pause])
    func unpluggedHeadphonesOfAnAppWithItsOwnSession(_ interruptions: InterruptionBehavior) async throws {
        let player = Player(managesAudioSession: false, volume: 0.001)
        let tts = try await KittenTTS(pico(), interruptions: interruptions) { player }
        let speech = Task { try await tts.speak(sentence) }
        try await wait { player.audioEngine?.isRunning == true }
        NotificationCenter.default.post(
            name: AVAudioSession.routeChangeNotification, object: nil, userInfo: Self.headphonesGone)
        try await Task.sleep(for: .milliseconds(300))
        #expect(tts.state == .speaking)
        _ = try await speech.value
    }
    #endif

    // MARK: Helpers

    /// A speech whose first output has got all of it.
    private func speaking(
        interruptions: InterruptionBehavior = .stop, holdsFinish: Bool = true, slowly: Bool = false,
        next: FakeOutput = FakeOutput()
    ) async throws -> (KittenTTS, FakeOutput, Task<SpeechResult, any Error>) {
        let (output, made) = (FakeOutput(holdsFinish: holdsFinish), Flag())
        let fakes = Fakes { made.set() ? output : next }
        output.fakes = fakes
        // Slowly: the second piece takes 2 s.
        let tts = slowly
            ? try await openSlow { fakes.next() }
            : try await KittenTTS(pico(), interruptions: interruptions) { fakes.next() }
        let speech = Task { [text = slowly ? slowText : sentence] in
            defer { _ = fakes }
            return try await tts.speak(text)
        }
        try await output.until { slowly ? $0.pieces == 1 : $0.finishing }
        return (tts, output, speech)
    }

    /// Once its clock runs.
    private func position(_ player: Player) async throws -> Int {
        let place = OSAllocatedUnfairLock<Int?>(initialState: nil)
        try await wait {
            let heard = await player.heard()
            place.withLock { $0 = heard }
            return heard != nil
        }
        return try #require(place.withLock { $0 })
    }

    private func resume(_ player: Player) async -> Bool {
        await withCheckedContinuation { continuation in player.resume { continuation.resume(returning: $0) } }
    }

    /// Speaks again and again, while three others do things at random moments.
    private func expectNoHang(
        _ tts: KittenTTS, rounds: Int, pause: ClosedRange<Int>, interrupt: @escaping @Sendable () -> Void
    ) async throws {
        let done = Flag()
        let work = Task {
            for _ in 0..<rounds {
                let speech = Task { try await tts.speak(sentence, onWord: { _ in }) }
                await withTaskGroup { group in
                    for _ in 0..<3 {
                        group.addTask {
                            for _ in 0..<4 {
                                switch Int.random(in: 0..<10) {
                                case 0..<4: tts.pause()
                                case 4..<8: await tts.resume()
                                case 8: interrupt()
                                default: if Int.random(in: 0..<4) == 0 { tts.stop() }
                                }
                                try? await Task.sleep(for: .milliseconds(Int.random(in: pause)))
                            }
                        }
                    }
                }
                switch Int.random(in: 0..<3) {
                case 0: speech.cancel()
                case 1: tts.stop()
                default:
                    // By now it can have been replaced only by the next one.
                    let next = Task { for try await _ in tts.stream(sentence) {} }
                    _ = await next.result
                }
                _ = await speech.result
                #expect(tts.state == .idle)
            }
            done.set()
        }
        let deadline = ContinuousClock.now + .seconds(120)
        while !done.isSet {
            guard ContinuousClock.now < deadline else {
                work.cancel()
                throw WaitedTooLong()
            }
            try await Task.sleep(for: .milliseconds(20))
        }
    }
} }

/// An audio session that the system can refuse, also on a Mac.
private final class FakeSession: Sendable {
    private let state = OSAllocatedUnfairLock(initialState: (refuses: false, users: 0))
    var refuses: Bool {
        get { state.withLock { $0.refuses } }
        set { state.withLock { $0.refuses = newValue } }
    }
    var users: Int { state.withLock { $0.users } }

    var session: AudioSession {
        AudioSession { [state] isHeld in
            try state.withLock { state in
                if state.refuses { throw AudioSession.Refused(message: "refused") }
                if !isHeld { state.users += 1 }
            }
        } release: { [state] in state.withLock { $0.users -= 1 } }
    }
}

/// Starts audio engines, unless it has an error.
private final class FakeStarts: Sendable {
    static let insufficientPriority = NSError(domain: "com.apple.coreaudio.avfaudio", code: 0x2170_7269) // "!pri"

    private let state = OSAllocatedUnfairLock<(any Error)?>(initialState: nil)
    var error: (any Error)? {
        get { state.withLock { $0 } }
        set { state.withLock { $0 = newValue } }
    }

    @Sendable func start(_ engine: AVAudioEngine) throws {
        if let error { throw error }
        try engine.start()
    }
}
