import CBokbok
import Foundation
import os

/// A piece of speech, and how long it took to compute.
struct Piece: Sendable {
    let samples: [Float]
    let words: [SpokenWord]
    let computing: Duration
}

/// The native engine on a queue of its own, which makes every native call: they compute for long and cannot be
/// interrupted, so they must not hold up Swift's shared threads.
///
/// It serves one request at a time, the newest. Whatever ends a request also answers the call that waits for it, at
/// once; when the queue gets there, it finds nobody waiting and drops the result.
final class Engine: Sendable {
    /// The first is the default.
    let voices: [String]

    private let files: BokbokModelFiles
    private let handle: Handle
    private let queue: DispatchQueue
    private let state = OSAllocatedUnfairLock(initialState: State())

    /// One text to speak.
    final class Request: @unchecked Sendable {
        /// Whether `endCurrent` ended it. Under the engine's lock.
        fileprivate var stopped = false
        /// On the queue only.
        fileprivate var text: SentText

        fileprivate init(text: SentText) { self.text = text }
    }

    /// How a request ended: successfully by `endCurrent`, otherwise by a newer request or by `close`.
    typealias Ending = Result<Void, any Error>

    private struct State {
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

    /// Used on the queue only.
    private struct Handle: @unchecked Sendable {
        let tts: OpaquePointer
    }

    private init(files: BokbokModelFiles, handle: Handle, voices: [String], queue: DispatchQueue) {
        self.files = files
        self.handle = handle
        self.voices = voices
        self.queue = queue
    }

    deinit {
        close()
    }

    static func open(_ files: BokbokModelFiles, threads: Int, precision: BokbokTTS.Precision) async throws -> Engine {
        let queue = DispatchQueue(label: "Bokbok", qos: .userInitiated)
        return try await withCheckedThrowingContinuation { continuation in
            queue.async {
                continuation.resume(with: Result {
                    try files.check()
                    // More than 64 would be an error.
                    guard let tts = bb_tts_open(files.url.path, Int32(min(max(threads, 1), 64))) else {
                        throw files.error(lastError(), kind: bb_last_error_kind())
                    }
                    let voices = (0..<bb_tts_voice_count(tts)).compactMap { i in
                        bb_tts_voice_name(tts, i).map { String(cString: $0) }
                    }
                    // From here on, the engine frees the handle.
                    let engine = Engine(files: files, handle: Handle(tts: tts), voices: voices, queue: queue)
                    guard bb_tts_set_precision(tts, precision.native) >= 0 else {
                        throw BokbokError.engine(lastError())
                    }
                    return engine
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
        text: String, voice: String?, speed: Float, onBegin: (@Sendable () -> Void)? = nil,
        onEnd: (@Sendable (Ending) -> Void)? = nil
    ) async throws -> Request {
        try Task.checkCancellation()
        if state.withLock({ $0.closed }) { throw BokbokError.closed }
        guard (BB_SPEED_MIN...BB_SPEED_MAX).contains(speed) else { throw BokbokError.speedOutOfRange(speed) }
        let known = try voice.map { try checkedVoice($0, among: voices) }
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
            _ = try await onQueue(for: request) { tts in
                guard bb_tts_start(tts, text.bytes, known, speed) == 0 else { throw BokbokError.engine(lastError()) }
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
        let piece = try await onQueue(for: request) { [files] tts in
            var samples: UnsafePointer<Float>?
            var count: Int64 = 0
            let start = ContinuousClock.now
            let status = bb_tts_next(tts, &samples, &count)
            // Some damage shows only now.
            guard status >= 0 else { throw files.error(lastError(), kind: bb_last_error_kind()) }
            guard status > 0 else { return nil }
            let computing = ContinuousClock.now - start
            return Piece(
                samples: Array(UnsafeBufferPointer(start: samples, count: Int(count))),
                words: words(tts, in: &request.text), computing: computing)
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

    /// Ends everything and returns at once. The memory is freed after the running native call.
    func close() {
        let (first, owner) = state.withLock { state in
            defer { state.closed = true }
            return (!state.closed, state.takeOwner())
        }
        owner.tell(.failure(BokbokError.closed))
        if first {
            queue.async { [handle] in bb_tts_free(handle.tts) }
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
        for request: Request, _ work: @escaping @Sendable (OpaquePointer) throws -> Piece?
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
    private func answer(_ request: Request, with work: (OpaquePointer) throws -> Piece?) {
        guard state.withLock({ $0.newest === request && $0.waiting != nil }) else { return }
        let result = Result { try work(handle.tts) }
        let waiting = state.withLock { state -> Waiting? in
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

/// The words of the piece that was computed last. Copies them: they are gone with the next piece.
private func words(_ tts: OpaquePointer, in text: inout SentText) -> [SpokenWord] {
    var count: Int32 = 0
    let words = bb_tts_words(tts, &count)
    return UnsafeBufferPointer(start: words, count: Int(count)).map { word in
        SpokenWord(
            text: String(cString: word.text), source: text.source(of: Int(word.text_start)..<Int(word.text_end)),
            start: .samples(Int(word.start)), end: .samples(Int(word.end)))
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

/// A voice or a mix of voices in the library's own spelling, so that it cannot disagree about them. It would find the
/// same mistakes, but only after the request before has ended.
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
