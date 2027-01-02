import Foundation

/// Samples that are made ahead of the cursor.
private let ahead = 45 * sampleRate
private let block = 1_200
private let tickSeconds = 0.03
private let fadeSteps = 50
private let fadeStepSeconds = 0.1
private let rightsSeconds = 1.0
private let stallSeconds = 3.0

public final class StoredSpeechPlayer: SpeechPlayer {
    /// A place in the sound: a sentence, and samples from its beginning.
    private struct Place {
        var sentence: Int
        var offset: Int
        init(_ sentence: Int, _ offset: Int) { (self.sentence, self.offset) = (sentence, offset) }
    }

    /// What was given to the output by one write: `before` is ``written`` before it.
    private struct Chunk {
        var before: Int
        var place: Place
        var count: Int
    }

    /// A stream that is being made. `next` is the sentence that it will give next.
    private final class Run {
        var next: Int
        var task: Task<Void, Never>?
        /// Set while it waits for more to be needed.
        var waiting: CheckedContinuation<Void, Never>?
        init(_ next: Int) { self.next = next }
        func goOn() {
            waiting?.resume()
            waiting = nil
        }
    }

    /// A call of ``makeAll(_:)`` that waits.
    private struct Making {
        var onProgress: (Double, Double) -> Void
        var done: CheckedContinuation<Void, any Error>
    }

    public let state = Live(PlayerState())
    public let sentences = Live<[Range<Int>]>([])
    public var onFault: ((EngineFault) -> Void)?

    private let engines: any Engines
    private let output: any SoundOutput
    private let rights: any SoundRights
    private let timing: any Timing
    private let folder: URL

    private var text = ""
    private var spans: [Range<Int>] = []
    private var voice = Voice.standard
    private var askedSpeed = 1.0
    private var options = EngineOptions()
    private var store: SoundStore?
    private var stores = 0
    private var lengths = Lengths([], rate: charactersPerSecond)

    /// What goes to the output next.
    private var cursor = Place(0, 0)
    private var wantsPlay = false
    private var hasStarted = false
    private var hasFinished = false
    private var cause: Cause?
    private var isLocked = false

    /// Samples given to the output since the last flush.
    private var written = 0
    private var chunks: [Chunk] = []
    private var ticking: Later?
    private var fading: Later?
    /// Set while the right to make sound is kept after the end.
    private var releasing: Later?
    /// What was heard when it last moved, and when that was.
    private var movedTo = 0
    private var movedAt: Double?

    private var run: Run?
    /// Seconds that the engine took for this sound.
    private var computing = 0.0
    private var making: Making?

    /// The bar and the time never go back until a jump or a change.
    private var leastPlayed = 0.0
    private var leastFraction = 0.0

    private var speed: Double { voice.model.hasSpeed ? askedSpeed : 1 }

    /// `folder` is for its sound files: it is emptied at the start.
    public init(engines: any Engines, output: any SoundOutput, rights: any SoundRights, timing: any Timing, folder: URL) {
        (self.engines, self.output, self.rights, self.timing, self.folder) = (engines, output, rights, timing, folder)
        let files = FileManager.default
        for old in (try? files.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? [] {
            try? files.removeItem(at: old)
        }
        rights.onLost = { [weak self] in self?.pause($0) }
    }

    public func open(_ text: String, voice: Voice, speed: Double, sentence: Int) {
        if isLocked { return }
        dropRun()
        output.pause()
        flush()
        endFade()
        stopTicking()
        // Right after the end the right is kept: the next chapter may ask for it from the locked screen.
        if releasing == nil { rights.giveBack() }
        store?.close()
        wantsPlay = false
        hasStarted = false
        cause = nil
        (self.text, self.voice, askedSpeed) = (text, voice, speed)
        spans = splitSentences(text)
        newSound(rate: charactersPerSecond * self.speed)
        cursor = Place(max(min(sentence, spans.count - 1), 0), 0)
        lengths.hold(before: cursor.sentence)
        sentences.set(spans)
        publish()
    }

    public func play() {
        if isLocked || spans.isEmpty { return }
        guard rights.take() else {
            // The system refuses during a call.
            cause = .otherSound
            return publish()
        }
        keepRights()
        movedAt = nil
        if store == nil { store = newStore() }
        if store == nil {
            pauseNow(.full)
            return publish()
        }
        if hasFinished { move(to: Place(0, 0)) }
        endFade()
        do {
            try output.play()
            wantsPlay = true
            hasStarted = true
            cause = nil
            steer()
            fill()
            startTicking()
        } catch {
            hasStarted = true
            pauseNow(.failed)
        }
        publish()
    }

    public func pause(_ cause: Cause?) {
        if isLocked { return }
        pauseNow(cause)
        publish()
    }

    public func jump(to sentence: Int) {
        if isLocked || spans.isEmpty { return }
        move(to: Place(max(min(sentence, spans.count - 1), 0), 0))
        publish()
    }

    public func jump(by seconds: Int) {
        if isLocked || spans.isEmpty { return }
        // Right after a jump nothing is heard yet, so this is where that jump went.
        let from = position()
        // A jump by time would start a last sentence that is still being made again.
        if seconds > 0, from.sentence == spans.count - 1, !isComplete(from.sentence) {
            move(to: Place(from.sentence, size(from.sentence)))
        } else {
            let time = lengths.before(from.sentence) + Double(from.offset) / Double(sampleRate)
            move(toTime: time + Double(seconds), forwardFrom: seconds > 0 ? from.sentence : nil)
        }
        publish()
    }

    public func jump(toFraction fraction: Double) {
        if isLocked || spans.isEmpty { return }
        move(toTime: fraction * lengths.total(), forwardFrom: nil)
        publish()
    }

    public func set(voice: Voice) {
        if isLocked || voice == self.voice { return }
        change { self.voice = voice }
    }

    public func set(speed: Double) {
        if isLocked { return }
        if voice.model.hasSpeed && speed != askedSpeed { change { askedSpeed = speed } } else { askedSpeed = speed }
    }

    public func set(options: EngineOptions) {
        if isLocked || options == self.options { return }
        change { self.options = options }
    }

    public func fadeOut() {
        if isLocked || !wantsPlay { return }
        endFade()
        fade(1)
    }

    public func makeAll(_ onProgress: @escaping (Double, Double) -> Void) async throws -> any MadeSound {
        pauseNow(nil)
        isLocked = true
        publish()
        defer {
            dropRun()
            publish()
        }
        if store == nil { store = newStore() }
        guard let store else { throw CocoaError(.fileWriteOutOfSpace) }
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { done in
                making = Making(onProgress: onProgress, done: done)
                if Task.isCancelled { return endMaking(CancellationError()) }
                tellProgress()
                steer()
            }
        } onCancel: {
            Task { @MainActor in self.endMaking(CancellationError()) }
        }
        return store
    }

    public func unlock() {
        isLocked = false
        // Saving has made sentences before the place: the time there is better known now, also if it is less.
        (leastPlayed, leastFraction) = (0, 0)
        publish()
    }

    // MARK: - Playing

    private func pauseNow(_ cause: Cause?) {
        stop(cause)
        keepRights()
        rights.giveBack()
    }

    /// Ends the timer that would give the right back.
    private func keepRights() {
        releasing?.cancel()
        releasing = nil
    }

    /// Silent and not wanted, with the right to make sound as it is.
    private func stop(_ cause: Cause?) {
        output.pause()
        wantsPlay = false
        self.cause = cause
        endFade()
        stopTicking()
    }

    private func startTicking() {
        if ticking != nil || !wantsPlay { return }
        ticking = timing.after(tickSeconds) { [weak self] in self?.tick() }
    }

    private func stopTicking() {
        ticking?.cancel()
        ticking = nil
    }

    private func tick() {
        ticking = nil
        if !wantsPlay { return }
        steer()
        fill()
        watchOutput()
        if wantsPlay, cursor.sentence >= spans.count, output.heard >= written { reachEnd() }
        startTicking()
        publish()
    }

    /// An output can stop without saying so, as after a change of device.
    private func watchOutput() {
        if !wantsPlay { return }
        let heard = output.heard
        guard let since = movedAt, heard == movedTo, heard < written else {
            (movedTo, movedAt) = (heard, timing.now)
            return
        }
        if timing.now - since < stallSeconds { return }
        // Only once, until it has moved again.
        movedAt = .infinity
        do { try output.play() } catch { pauseNow(.failed) }
    }

    /// Gives the output all that it has room for and that is ready.
    private func fill() {
        guard wantsPlay, let store else { return }
        while cursor.sentence < spans.count, output.room > 0 {
            let sound: [Int16]
            do {
                sound = try store.read(cursor.sentence, from: cursor.offset, count: min(block, output.room))
            } catch {
                return pauseNow(.full)
            }
            if !sound.isEmpty {
                chunks.append(Chunk(before: written, place: cursor, count: sound.count))
                // Only what is older than the chunk that is heard can be forgotten.
                _ = position()
                output.write(sound)
                written += sound.count
                cursor.offset += sound.count
            } else if store.isComplete(cursor.sentence) {
                cursor = Place(cursor.sentence + 1, 0)
            } else {
                return
            }
        }
    }

    private func reachEnd() {
        // A fade is the sleep timer: finishing would start the next chapter.
        let isFading = fading != nil
        if isFading { return pauseNow(nil) }
        if let store, store.firstMissing(from: 0) == spans.count, spans.indices.allSatisfy({ store.size($0) == 0 }) {
            // There was nothing to say.
            pauseNow(nil)
            hasStarted = false
            cursor = Place(0, 0)
            chunks = []
        } else {
            stop(nil)
            hasFinished = true
            releasing = timing.after(rightsSeconds) { [weak self] in
                self?.releasing = nil
                self?.rights.giveBack()
            }
        }
    }

    private func fade(_ step: Int) {
        fading = timing.after(fadeStepSeconds) { [weak self] in
            guard let self else { return }
            output.setVolume(1 - Double(step) / Double(fadeSteps))
            if step < fadeSteps { return fade(step + 1) }
            pauseNow(nil)
            publish()
        }
    }

    private func endFade() {
        guard let fading else { return }
        fading.cancel()
        self.fading = nil
        output.setVolume(1)
    }

    // MARK: - Places

    /// Throws away what is on its way to the output.
    private func flush() {
        output.flush()
        chunks = []
        written = 0
        movedAt = nil
        hasFinished = false
        leastPlayed = 0
        leastFraction = 0
    }

    private func move(to place: Place) {
        flush()
        // After the flush, so that nothing of the old place is heard at full volume.
        endFade()
        cursor = place
        lengths.hold(before: place.sentence)
        steer()
        fill()
    }

    private func move(toTime seconds: Double, forwardFrom: Int?) {
        let last = spans.count - 1
        if seconds >= lengths.total() {
            return move(to: Place(last, isComplete(last) ? size(last) : 0))
        }
        var (sentence, into) = lengths.at(max(seconds, 0))
        if isComplete(sentence) {
            return move(to: Place(sentence, max(min(Int(into * Double(sampleRate)), size(sentence)), 0)))
        }
        // Forward must not go back to the start of the sentence that is heard.
        if let forwardFrom, sentence <= forwardFrom { sentence = min(forwardFrom + 1, last) }
        move(to: Place(sentence, 0))
    }

    /// Where the voice is. Not the cursor, which is up to a second ahead.
    private func position() -> Place {
        let heard = output.heard
        while chunks.count > 1 && chunks[1].before <= heard { chunks.removeFirst() }
        var at = cursor
        if let chunk = chunks.first {
            at = Place(chunk.place.sentence, chunk.place.offset + max(min(heard - chunk.before, chunk.count), 0))
        }
        // A sentence that was heard to its end is done: the next one will be.
        while at.sentence < spans.count - 1, isComplete(at.sentence), at.offset >= size(at.sentence) {
            at = Place(at.sentence + 1, 0)
        }
        if at.sentence >= spans.count && !spans.isEmpty { return Place(spans.count - 1, size(spans.count - 1)) }
        return at
    }

    // MARK: - Making

    /// An empty store for the text as it is to be spoken now.
    private func newSound(rate: Double) {
        lengths = Lengths(spans, rate: rate)
        computing = 0
        store = newStore()
    }

    private func newStore() -> SoundStore? {
        stores += 1
        do {
            // The system may have removed it while the app lives.
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            return try SoundStore(folder.appending(path: "sound-\(stores)"), sentences: spans.count)
        } catch {
            cause = .full
            return nil
        }
    }

    /// The voice or the like changes: the sound is made again, from the start of the sentence that is heard.
    private func change(_ edit: () -> Void) {
        if spans.isEmpty { return edit() }
        let sentence = hasFinished ? 0 : position().sentence
        dropRun()
        store?.close()
        var old = lengths
        let oldSpeed = speed
        edit()
        // The rate and the time up to here are taken over, so that the place on the bar hardly moves.
        newSound(rate: old.rate / oldSpeed * speed)
        lengths.carry(&old, before: sentence, times: oldSpeed / speed)
        move(to: Place(sentence, 0))
        if store == nil { pauseNow(.full) }
        publish()
    }

    private func isComplete(_ sentence: Int) -> Bool { store?.isComplete(sentence) == true }

    private func size(_ sentence: Int) -> Int { store?.size(sentence) ?? 0 }

    private func note(_ sentence: Int) {
        if sentence < spans.count { lengths.set(sentence, size: size(sentence), isComplete: isComplete(sentence)) }
    }

    /// Decides what is made.
    private func steer() {
        guard let store else { return }
        let need = store.firstMissing(from: making == nil ? cursor.sentence : 0)
        if let run, run.next != need { dropRun() }
        guard need < spans.count, wantsPlay || making != nil else { return }
        if making == nil && isFarAhead() { return }
        if let run { run.goOn() } else { startRun(need, store) }
    }

    /// Whether 45 seconds are ready behind the cursor.
    private func isFarAhead() -> Bool {
        var samples = -cursor.offset
        var sentence = cursor.sentence
        while sentence < spans.count && samples < ahead {
            samples += size(sentence)
            if !isComplete(sentence) { break }
            sentence += 1
        }
        return samples >= ahead
    }

    private func dropRun() {
        guard let dropped = run else { return }
        run = nil
        dropped.task?.cancel()
        dropped.goOn()
        store?.dropIncomplete()
        note(dropped.next)
    }

    private func startRun(_ first: Int, _ store: SoundStore) {
        let mine = Run(first)
        run = mine
        let rest = text.part(spans[first].lowerBound..<text.length)
        var cutter = PieceCutter(text, spans, first: first)
        mine.task = Task { [voice, options, speed] in
            do {
                // A run that was dropped before it began must not open its voice again.
                guard run === mine else { return }
                let engine = try await engines.engine(for: voice, options: options)
                // A call of `speak` would end the newer run.
                guard run === mine else { return }
                let source = engine.speak(rest, voice: voice, speed: speed)
                while true {
                    let asked = timing.now
                    let piece = try await source.next()
                    guard run === mine else { return }
                    computing += timing.now - asked
                    guard let piece else { break }
                    try keep(mine, store, cutter.cut(piece))
                    if mine.next >= spans.count || store.isComplete(mine.next) { return endRun(mine) }
                    // Not asking keeps the engine from computing it.
                    while run === mine && making == nil && isFarAhead() {
                        await withCheckedContinuation { mine.waiting = $0 }
                    }
                    guard run === mine else { return }
                }
                try keep(mine, store, cutter.end())
                endRun(mine)
            } catch {
                failed(mine, error)
            }
        }
    }

    private func keep(_ mine: Run, _ store: SoundStore, _ parts: [Part]) throws {
        for part in parts {
            try store.add(part)
            note(part.sentence)
            mine.next = part.isComplete ? part.sentence + 1 : part.sentence
        }
        tellProgress()
        // Sound that was waited for starts at once, not at the next tick.
        if wantsPlay {
            fill()
            publish()
        }
    }

    private func endRun(_ mine: Run) {
        guard run === mine else { return }
        run = nil
        steer()
    }

    private func tellProgress() {
        guard let making else { return }
        making.onProgress(lengths.made, lengths.total())
        if store?.firstMissing(from: 0) == spans.count { endMaking(nil) }
    }

    private func endMaking(_ error: (any Error)?) {
        guard let done = making?.done else { return }
        making = nil
        if let error { done.resume(throwing: error) } else { done.resume() }
    }

    private func failed(_ mine: Run, _ error: any Error) {
        guard run === mine else { return }
        dropRun()
        let fault = error as? EngineFault
        // Something else took the engine: ask for it again, if it is still needed.
        if fault == .replaced || error is CancellationError { return steer() }
        if making != nil { return endMaking(error) }
        switch fault {
        case .missing, .damaged, .unsupported: pauseNow(nil)
        case .other, .replaced: pauseNow(.failed)
        case nil: pauseNow(.full)
        }
        publish()
        if let fault, fault != .other { onFault?(fault) }
    }

    // MARK: - State

    private func publish() {
        var new = PlayerState()
        new.cause = cause
        new.isLocked = isLocked
        if spans.isEmpty { return state.set(new) }
        let at = position()
        let isStarved = cursor.sentence < spans.count && !isComplete(cursor.sentence)
            && cursor.offset >= size(cursor.sentence) && output.heard >= written
        new.phase =
            if hasFinished { .finished } else if wantsPlay { isStarved ? .gettingReady : .playing }
            else if hasStarted { .paused } else { .ready }
        new.sentence = at.sentence
        if hasStarted && !hasFinished {
            new.word = store?.words(at.sentence).last { $0.start <= at.offset }?.source
        }
        new.spokenUntil = hasFinished ? text.length : new.word?.lowerBound ?? spans[at.sentence].lowerBound
        new.played =
            hasFinished ? lengths.total() : max(leastPlayed, lengths.before(at.sentence) + Double(at.offset) / Double(sampleRate))
        leastPlayed = new.played
        new.total = max(lengths.total(), new.played)
        if hasFinished {
            leastFraction = 1
        } else if new.total > 0 {
            leastFraction = max(leastFraction, new.played / new.total)
        }
        new.fraction = leastFraction
        if hasFinished, let store, store.firstMissing(from: 0) == spans.count {
            let samples = spans.indices.reduce(0) { $0 + store.size($1) }
            new.madeIn = MadeIn(speech: Double(samples) / Double(sampleRate), computing: computing)
        }
        state.set(new)
    }
}
