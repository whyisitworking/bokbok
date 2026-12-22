import CKittenOxide
import Foundation
import os

/// A piece of speech, and how long it took to compute.
struct Piece: Sendable {
    let samples: [Float]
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

    private let handle: Handle
    private let queue: DispatchQueue
    private let state = OSAllocatedUnfairLock(initialState: State())

    private struct State {
        var closed = false
        /// The number of the newest request. 0 is none.
        var newest = 0
        /// Whether the newest request is over: cancelled, ended, failed or read to the end.
        var over = true
        /// The call that waits for the queue. It always belongs to the newest request, which is not over.
        var waiting: Waiting?

        mutating func takeWaiting() -> Waiting? {
            defer { waiting = nil }
            return waiting
        }
    }

    private typealias Waiting = CheckedContinuation<Piece?, any Error>

    /// Used on the queue only.
    private struct Handle: @unchecked Sendable {
        let tts: OpaquePointer
    }

    private init(handle: Handle, voices: [String], queue: DispatchQueue) {
        self.handle = handle
        self.voices = voices
        self.queue = queue
    }

    deinit {
        close()
    }

    static func open(_ files: KittenModelFiles, threads: Int, precision: KittenTTS.Precision) async throws -> Engine {
        let queue = DispatchQueue(label: "KittenOxide", qos: .userInitiated)
        return try await withCheckedThrowingContinuation { continuation in
            queue.async {
                continuation.resume(with: Result {
                    try files.check()
                    // More than 64 would be an error.
                    guard let tts = kt_tts_open(files.path, Int32(min(max(threads, 1), 64))) else {
                        throw KittenError.modelDamaged(lastError())
                    }
                    let voices = (0..<kt_tts_voice_count(tts)).compactMap { i in
                        kt_tts_voice_name(tts, i).map { String(cString: $0) }
                    }
                    // From here on, the engine frees the handle.
                    let engine = Engine(handle: Handle(tts: tts), voices: voices, queue: queue)
                    guard kt_tts_set_precision(tts, precision.native) >= 0 else {
                        throw KittenError.engine(lastError())
                    }
                    return engine
                })
            }
        }
    }

    /// Begins a text and returns the number of the request. Ends the one before, unless the voice or the speed is
    /// wrong.
    func begin(text: String, voice: String?, speed: Float) async throws -> Int {
        try Task.checkCancellation()
        if state.withLock({ $0.closed }) { throw KittenError.closed }
        guard (0.5...4).contains(speed) else { throw KittenError.speedOutOfRange(speed) }
        // By the library's own spelling, so that it cannot disagree about the name.
        let known = try voice.map { voice in
            guard let known = voices.first(where: { $0.lowercased() == voice.lowercased() }) else {
                throw KittenError.unknownVoice(voice)
            }
            return known
        }
        // C would take a NUL for the end. By scalar: a search in the string misses a NUL before a combining accent.
        let text = String(String.UnicodeScalarView(text.unicodeScalars.filter { $0 != "\0" }))

        let (request, interrupted) = state.withLock { state in
            state.newest += 1
            state.over = false
            return (state.newest, state.takeWaiting())
        }
        interrupted?.resume(throwing: KittenError.interrupted)
        _ = try await onQueue(for: request) { tts in
            guard kt_tts_start(tts, text, known, speed) == 0 else { throw KittenError.engine(lastError()) }
            return nil
        }
        return request
    }

    /// Computes the next piece of a request, or returns nil at the end. One call at a time.
    func next(_ request: Int) async throws -> Piece? {
        let piece = try await onQueue(for: request) { tts in
            var samples: UnsafePointer<Float>?
            var count: Int64 = 0
            let start = ContinuousClock.now
            let status = kt_tts_next(tts, &samples, &count)
            guard status >= 0 else { throw KittenError.engine(lastError()) }
            guard status > 0 else { return nil }
            let computing = ContinuousClock.now - start
            return Piece(samples: Array(UnsafeBufferPointer(start: samples, count: Int(count))), computing: computing)
        }
        if piece == nil { end(request) }
        return piece
    }

    /// Ends a request, if it is still the newest: `next` then returns nil, also a call that is waiting.
    func end(_ request: Int) {
        end(request, with: .success(nil))
    }

    /// Ends everything and returns at once. The memory is freed after the running native call.
    func close() {
        let (first, waiting) = state.withLock { state in
            defer { state.closed = true }
            return (!state.closed, state.takeWaiting())
        }
        waiting?.resume(throwing: KittenError.closed)
        if first {
            queue.async { [handle] in kt_tts_free(handle.tts) }
        }
    }

    private func end(_ request: Int, with result: Result<Piece?, any Error>) {
        let waiting = state.withLock { state -> Waiting? in
            guard state.newest == request else { return nil }
            state.over = true
            return state.takeWaiting()
        }
        waiting?.resume(with: result)
    }

    /// Runs `work` on the queue and waits for it, until the request ends.
    private func onQueue(
        for request: Int, _ work: @escaping @Sendable (OpaquePointer) throws -> Piece?
    ) async throws -> Piece? {
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let refusal = state.withLock { state -> Result<Piece?, any Error>? in
                    // Checked under the lock: a later cancellation then finds the continuation.
                    if Task.isCancelled { return .failure(CancellationError()) }
                    if state.closed { return .failure(KittenError.closed) }
                    if state.newest != request { return .failure(KittenError.interrupted) }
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
    private func answer(_ request: Int, with work: (OpaquePointer) throws -> Piece?) {
        guard state.withLock({ $0.newest == request && $0.waiting != nil }) else { return }
        let result = Result { try work(handle.tts) }
        let waiting = state.withLock { state -> Waiting? in
            guard state.newest == request else { return nil }
            if case .failure = result { state.over = true }
            return state.takeWaiting()
        }
        waiting?.resume(with: result)
    }
}

/// The library keeps its last error per thread, so this goes into the same block as the call that failed.
private func lastError() -> String {
    String(cString: kt_last_error())
}

private extension KittenTTS.Precision {
    var native: Int32 {
        switch self {
        case .exact: KT_PRECISION_FP32
        case .halfPrecision: KT_PRECISION_FP16_VOCODER
        case .fast: KT_PRECISION_FAST
        }
    }
}
