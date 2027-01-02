import CBokbok
import Foundation
import os

/// A piece of speech, and how long it took to compute.
struct Piece: Sendable {
    let samples: [Float]
    let words: [SpokenWord]
    let computing: Duration
}

/// How to speak a text: what the engines have between them. Each uses its own part.
struct Manner: Sendable {
    /// For `BokbokTTS`.
    var speed: Float = 1
    /// For `ChatterboxTTS`, with the seed.
    var sampling = ChatterboxSampling()
    var seed: UInt64 = 0
}

/// What an `Engine` speaks with. Used on its queue only, except for `checked`.
protocol SpeechModel: Sendable {
    /// The first is the default.
    func voices() -> [String]
    /// The library's spelling of a voice that somebody asks for. Throws if there is none. It would find the same
    /// mistakes, but only after the request before has ended.
    func checked(_ voice: String, among voices: [String]) throws -> String
    func start(_ text: String, voice: String?, _ manner: Manner) throws
    /// Nil at the end. The words are looked up in `text`.
    func next(_ text: inout SentText) throws -> (samples: [Float], words: [SpokenWord])?
    /// Returns what is in use from now on, and why if that is something else. If this throws, the model speaks only
    /// after another call that does not.
    func use(_ accelerator: Accelerator) throws -> (inUse: Accelerator, problem: String?)
    /// Computes what the first speech would wait for. Once, after the first `use`.
    func prepare() throws
    /// Turns into the CPU if the accelerator fails on the way.
    func acceleratorInUse() -> Accelerator
    func free()
}

extension SpeechModel {
    func prepare() throws {}
}

/// The native engine on a queue of its own, which makes every native call: they compute for long and cannot be
/// interrupted, so they must not hold up Swift's shared threads.
///
/// It serves one request at a time, the newest. Whatever ends a request also answers the call that waits for it, at
/// once; when the queue gets there, it finds nobody waiting and drops the result.
final class Engine: Sendable {
    private let model: any SpeechModel
    private let queue: DispatchQueue
    private let state: OSAllocatedUnfairLock<State>

    /// The first is the default.
    var voices: [String] { state.withLock { $0.voices } }
    /// What is in use, and why that is not what was asked for.
    var accelerator: (inUse: Accelerator, problem: String?) { state.withLock { $0.accelerator } }

    /// One text to speak.
    final class Request: @unchecked Sendable {
        /// Whether `endCurrent` ended it. Under the engine's lock.
        fileprivate var stopped = false
        /// On the queue only.
        fileprivate var text: SentText
        /// On the queue only. The one that speaks it, once it has begun. Nil for the default.
        fileprivate var voice: String?

        fileprivate init(text: SentText) { self.text = text }
    }

    /// How a request ended: successfully by `endCurrent`, otherwise by a newer request or by `close`.
    typealias Ending = Result<Void, any Error>

    private struct State {
        var voices: [String]
        var accelerator: (inUse: Accelerator, problem: String?)
        var closed = false
        var newest: Request?
        /// Whether the newest request is over: cancelled, ended, failed or read to the end.
        var over = true
        /// The call that waits for the queue. It always belongs to the newest request, which is not over.
        var waiting: Waiting?
        /// Tells the owner of the newest request that something else ended it, even if it has been read to the end.
        var onEnd: (@Sendable (Ending) -> Void)?

        /// Takes both, to be called without the lock.
        mutating func takeOwner() -> Owner {
            defer { onEnd = nil }
            return Owner(waiting: takeWaiting(), onEnd: onEnd)
        }

        mutating func takeWaiting() -> Waiting? {
            defer { waiting = nil }
            return waiting
        }
    }

    private struct Owner: Sendable {
        let waiting: Waiting?
        let onEnd: (@Sendable (Ending) -> Void)?

        func tell(_ ending: Ending) {
            onEnd?(ending) // first, since it silences the sound
            waiting?.resume(with: ending.map { nil })
        }
    }

    private typealias Waiting = CheckedContinuation<Piece?, any Error>

    private init(
        model: any SpeechModel, accelerator: (inUse: Accelerator, problem: String?), queue: DispatchQueue
    ) {
        self.model = model
        self.queue = queue
        state = OSAllocatedUnfairLock(initialState: State(voices: model.voices(), accelerator: accelerator))
    }

    deinit {
        close()
    }

    /// Runs `load` on the queue.
    static func open(
        accelerator: Accelerator = .cpu, _ load: @escaping @Sendable () throws -> any SpeechModel
    ) async throws -> Engine {
        let queue = DispatchQueue(label: "Bokbok", qos: .userInitiated)
        return try await withCheckedThrowingContinuation { continuation in
            queue.async {
                continuation.resume(with: Result {
                    let model = try load()
                    do {
                        let inUse = try model.use(accelerator)
                        try model.prepare()
                        return Engine(model: model, accelerator: inUse, queue: queue)
                    } catch {
                        model.free()
                        throw error
                    }
                })
            }
        }
    }

    /// Begins a text. Ends the request before, unless the voice or the speed is wrong.
    ///
    /// `onBegin` is called when the request becomes the newest one, before anything else can happen to it. It is called
    /// under the lock, so it must not call the engine. `onEnd` is called at most once, when something else ends the
    /// request: a newer one, `endCurrent` or `close`. The caller then has to call `end`, if this did not throw.
    func begin(
        text: String, voice: String?, _ manner: Manner = Manner(), onBegin: (@Sendable () -> Void)? = nil,
        onEnd: (@Sendable (Ending) -> Void)? = nil
    ) async throws -> Request {
        try Task.checkCancellation()
        if state.withLock({ $0.closed }) { throw BokbokError.closed }
        guard (BB_SPEED_MIN...BB_SPEED_MAX).contains(manner.speed) else {
            throw BokbokError.speedOutOfRange(manner.speed)
        }
        let known = try voice.map { try model.checked($0, among: voices) }
        let text = SentText(text)
        let request = Request(text: text)
        let old = try state.withLock { state in
            if state.closed { throw BokbokError.closed }
            let old = state.takeOwner()
            state.newest = request
            state.over = false
            state.onEnd = onEnd
            onBegin?()
            return old
        }
        old.tell(.failure(BokbokError.replaced))
        do {
            _ = try await onQueue(for: request) { model in
                try model.start(text.bytes, voice: known, manner)
                request.voice = known
                return nil
            }
        } catch {
            end(request)
            throw error
        }
        return request
    }

    /// Computes the next piece of a request, or returns nil at the end. One call at a time.
    func next(_ request: Request) async throws -> Piece? {
        let piece = try await onQueue(for: request) { model in
            let start = ContinuousClock.now
            guard let piece = try model.next(&request.text) else { return nil }
            return Piece(samples: piece.samples, words: piece.words, computing: ContinuousClock.now - start)
        }
        if piece == nil { end(request, with: .success(nil)) }
        return piece
    }

    /// Ends a request, if it is still the newest: `next` then returns nil, also a call that is waiting. `onEnd` is not
    /// called any more.
    func end(_ request: Request) {
        let owner = state.withLock { state -> Owner? in
            guard state.newest === request else { return nil }
            state.over = true
            return state.takeOwner()
        }
        owner?.waiting?.resume(returning: nil)
    }

    /// Ends a request that has been read to the end. Throws if anything else has ended it before, `CancellationError`
    /// also after `endCurrent`; from here on, nothing else can.
    func complete(_ request: Request) throws {
        try state.withLock { state in
            if request.stopped || Task.isCancelled { throw CancellationError() }
            if state.closed { throw BokbokError.closed }
            if state.newest !== request { throw BokbokError.replaced }
            state.over = true
            state.onEnd = nil
        }
    }

    /// Ends the newest request, whichever it is. Its `next` returns nil from now on, also after a newer request.
    func endCurrent() {
        let owner = state.withLock { state in
            state.newest?.stopped = true
            state.over = true
            return state.takeOwner()
        }
        owner.tell(.success(()))
    }

    /// Whether a call waits for the queue. For tests.
    var isComputing: Bool { state.withLock { $0.waiting != nil } }

    /// Ends everything and returns at once. The memory is freed after the running native call.
    func close() {
        let (first, owner) = state.withLock { state in
            defer { state.closed = true }
            return (!state.closed, state.takeOwner())
        }
        owner.tell(.failure(BokbokError.closed))
        if first {
            queue.async { [model] in model.free() }
        }
    }

    /// Runs `change` on the queue, after the running native call. If it returns the voice of the newest request, that
    /// ends as by `endCurrent`.
    func changeVoices(_ change: @escaping @Sendable (any SpeechModel) throws -> String) async throws {
        try Task.checkCancellation()
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
            queue.async { continuation.resume(with: Result { try self.change(change) }) }
        }
    }

    /// On the queue. If the engine is open now, the memory is there until this is over.
    private func change(_ change: (any SpeechModel) throws -> String) throws {
        if state.withLock({ $0.closed }) { throw BokbokError.closed }
        let result = Result { try change(model) }
        let voices = model.voices()
        let changed = try? result.get()
        let owner = state.withLock { state -> Owner? in
            state.voices = voices
            // One that has yet to begin does so with the new voices.
            guard let changed, let newest = state.newest, let voice = newest.voice, isSameVoice(voice, changed)
            else { return nil }
            newest.stopped = true
            state.over = true
            return state.takeOwner()
        }
        owner?.tell(.success(()))
        _ = try result.get()
    }

    /// Changes the accelerator on the queue, after the running native call. The newest request goes on.
    func use(_ accelerator: Accelerator) async throws {
        try Task.checkCancellation()
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
            queue.async {
                continuation.resume(with: Result {
                    if self.state.withLock({ $0.closed }) { throw BokbokError.closed }
                    do {
                        let now = try self.model.use(accelerator)
                        self.state.withLock { $0.accelerator = now }
                    } catch {
                        let now = (self.model.acceleratorInUse(), error.localizedDescription)
                        self.state.withLock { $0.accelerator = now }
                        throw error
                    }
                })
            }
        }
    }

    private func end(_ request: Request, with result: Result<Piece?, any Error>) {
        let waiting = state.withLock { state -> Waiting? in
            guard state.newest === request else { return nil }
            state.over = true
            return state.takeWaiting()
        }
        waiting?.resume(with: result)
    }

    /// Runs `work` on the queue and waits for it, until the request ends.
    private func onQueue(
        for request: Request, _ work: @escaping @Sendable (any SpeechModel) throws -> Piece?
    ) async throws -> Piece? {
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let refusal = state.withLock { state -> Result<Piece?, any Error>? in
                    // Checked under the lock: a later cancellation then finds the continuation.
                    if Task.isCancelled { return .failure(CancellationError()) }
                    if state.closed { return .failure(BokbokError.closed) }
                    if request.stopped { return .success(nil) }
                    if state.newest !== request { return .failure(BokbokError.replaced) }
                    if state.over { return .success(nil) }
                    precondition(state.waiting == nil, "two calls at once for one request")
                    state.waiting = continuation
                    return nil
                }
                if let refusal { return continuation.resume(with: refusal) }
                queue.async { self.answer(request, with: work) }
            }
        } onCancel: {
            end(request, with: .failure(CancellationError()))
        }
    }

    /// On the queue. While somebody waits for this request, the engine is open: `close` takes the waiting call before
    /// it queues the freeing.
    private func answer(_ request: Request, with work: (any SpeechModel) throws -> Piece?) {
        guard state.withLock({ $0.newest === request && $0.waiting != nil }) else { return }
        let result = Result { try work(model) }
        let inUse = model.acceleratorInUse()
        let waiting = state.withLock { state -> Waiting? in
            if state.accelerator.inUse != inUse {
                state.accelerator = (inUse, "The GPU stopped working in the middle of a text.")
            }
            guard state.newest === request else { return nil }
            if case .failure = result { state.over = true }
            return state.takeWaiting()
        }
        waiting?.resume(with: result)
    }
}

/// The library keeps its last error per thread, so this goes into the same block as the call that failed.
func lastError() -> String {
    let (message, prefix) = (String(cString: bb_last_error()), "bokbok: ")
    // The cases of `BokbokError` say enough about where it comes from.
    return message.hasPrefix(prefix) ? String(message.dropFirst(prefix.count)) : message
}

/// What `bb_tts_next` and `bb_tts_words` give, or those of another engine. Copies all: it is gone with the next piece.
func nextPiece(
    of files: any LocalFiles, in text: inout SentText,
    next: (inout UnsafePointer<Float>?, inout Int64) -> Int32, words: (inout Int32) -> UnsafePointer<bb_word>?
) throws -> (samples: [Float], words: [SpokenWord])? {
    var samples: UnsafePointer<Float>?
    var count: Int64 = 0
    let status = next(&samples, &count)
    // Some damage shows only now.
    guard status >= 0 else { throw files.error(lastError(), kind: bb_last_error_kind()) }
    guard status > 0 else { return nil }
    var wordCount: Int32 = 0
    let words = words(&wordCount)
    return (
        Array(UnsafeBufferPointer(start: samples, count: Int(count))),
        UnsafeBufferPointer(start: words, count: Int(wordCount)).map { word in
            SpokenWord(
                text: String(cString: word.text), source: text.source(of: Int(word.text_start)..<Int(word.text_end)),
                start: .samples(Int(word.start)), end: .samples(Int(word.end)))
        }
    )
}

/// The names that the library gives for 0, 1 and so on.
func voiceNames(_ count: Int32, _ name: (Int32) -> UnsafePointer<CChar>?) -> [String] {
    (0..<count).compactMap { name($0).map { String(cString: $0) } }
}

/// The C API of `bokbok.h`.
struct BokbokNative: SpeechModel, @unchecked Sendable {
    private let tts: OpaquePointer
    private let files: BokbokModelFiles

    /// For `Engine.open`.
    init(_ files: BokbokModelFiles, threads: Int, precision: BokbokTTS.Precision, cpuFallback: Bool) throws {
        try files.check()
        guard let tts = bb_tts_open(files.url.path, nativeThreads(threads)) else {
            throw files.error(lastError(), kind: bb_last_error_kind())
        }
        // `Engine.open` sets the accelerator after these, as it has to be.
        guard bb_tts_set_precision(tts, precision.native) >= 0, bb_tts_set_cpu_fallback(tts, cpuFallback ? 1 : 0) == 0
        else {
            defer { bb_tts_free(tts) }
            throw BokbokError.engine(lastError())
        }
        (self.tts, self.files) = (tts, files)
    }

    func voices() -> [String] { voiceNames(bb_tts_voice_count(tts)) { bb_tts_voice_name(tts, $0) } }

    func checked(_ voice: String, among voices: [String]) throws -> String { try checkedVoice(voice, among: voices) }

    func start(_ text: String, voice: String?, _ manner: Manner) throws {
        guard bb_tts_start(tts, text, voice, manner.speed) == 0 else { throw BokbokError.engine(lastError()) }
    }

    func next(_ text: inout SentText) throws -> (samples: [Float], words: [SpokenWord])? {
        try nextPiece(of: files, in: &text) { bb_tts_next(tts, &$0, &$1) } words: { bb_tts_words(tts, &$0) }
    }

    func use(_ accelerator: Accelerator) throws -> (inUse: Accelerator, problem: String?) {
        let inUse = bb_tts_set_accelerator(tts, accelerator.native)
        guard inUse >= 0 else { throw files.error(lastError(), kind: bb_last_error_kind()) }
        return inUse == accelerator.native ? (accelerator, nil) : (.cpu, lastError())
    }

    func acceleratorInUse() -> Accelerator { bb_tts_get_accelerator(tts) == BB_ACCELERATOR_GPU ? .gpu : .cpu }

    func free() { bb_tts_free(tts) }
}

/// More than 64 would be an error.
func nativeThreads(_ threads: Int) -> Int32 { Int32(min(max(threads, 1), 64)) }

extension Accelerator {
    var native: Int32 {
        switch self {
        case .cpu: BB_ACCELERATOR_CPU
        case .gpu: BB_ACCELERATOR_GPU
        }
    }
}

private extension BokbokTTS.Precision {
    var native: Int32 {
        switch self {
        case .exact: BB_PRECISION_FP32
        case .halfPrecision: BB_PRECISION_FP16_VOCODER
        case .fast: BB_PRECISION_FAST
        }
    }
}

/// A voice or a mix of voices in the library's own spelling, so that it cannot disagree about them.
func checkedVoice(_ voice: String, among voices: [String]) throws -> String {
    func known(_ name: String) throws -> String {
        guard let known = voices.first(where: { $0.lowercased() == name.lowercased() }) else {
            throw BokbokError.unknownVoice(name)
        }
        return known
    }
    if let single = try? known(voice) { return single }
    let hasShares = voice.contains(":")
    return try voice.split(separator: "+", omittingEmptySubsequences: false).map { part in
        let sides = part.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        let name = try known(sides[0])
        guard hasShares else { return name }
        guard sides.count == 2, sides[1].allSatisfy("0123456789.".contains), let share = Double(sides[1]),
            (0.001...1000).contains(share)
        else { throw BokbokError.unknownVoice(voice) }
        return "\(name):\(share)"
    }.joined(separator: "+")
}
