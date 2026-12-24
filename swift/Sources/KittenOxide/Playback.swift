import Foundation
import os

/// What ``KittenTTS/speak(_:voice:speed:onWord:)`` is doing.
///
/// Minor versions may add cases, so a `switch` needs an `@unknown default`.
#if hasAttribute(nonexhaustive)
@nonexhaustive
#endif
public enum SpeechState: Sendable {
    /// No text is being spoken.
    case idle
    /// A text is being spoken, or computed before its first sound.
    case speaking
    /// By ``KittenTTS/pause()``, or by the system with ``InterruptionBehavior/pause``.
    case paused
}

/// What happens to the speech when the system stops the sound: on iOS for example for a call, or because the
/// headphones were unplugged.
///
/// Minor versions may add cases, so a `switch` needs an `@unknown default`.
#if hasAttribute(nonexhaustive)
@nonexhaustive
#endif
public enum InterruptionBehavior: Sendable {
    /// It ends, and `speak` throws ``KittenError/interrupted``.
    case stop
    /// It pauses, as with ``KittenTTS/pause()``. ``KittenTTS/states`` tells the app, which decides when to call
    /// ``KittenTTS/resume()``: the library never does that by itself.
    case pause
}

/// Which speech can be paused, and whether it is.
final class Playback: Sendable {
    private struct Current {
        /// The newest `speak`, until it ends.
        var speech: Speech?
        /// Counts them, so that one that comes while the sound is about to go on is not lost.
        var pauses = 0
        var state = SpeechState.idle
    }

    /// The outputs and the listeners are told under this lock, so that they get everything in the same order. All only
    /// put it on a queue of theirs.
    private let current = OSAllocatedUnfairLock(initialState: Current())
    private let listeners = Listeners()

    deinit { close() }

    var state: SpeechState { current.withLock { $0.state } }

    /// The state now, and each new one. Whoever is slow gets only the latest.
    var states: AsyncStream<SpeechState> {
        let (stream, listener) = AsyncStream.makeStream(of: SpeechState.self, bufferingPolicy: .bufferingNewest(1))
        current.withLock { listeners.add(listener, state: $0.state) }
        return stream
    }

    func begin(_ speech: Speech) {
        current.withLock { current in
            // It can have been cancelled just now.
            if speech.hasEnded { return }
            current.speech = speech
            set(.speaking, &current)
        }
    }

    func end(_ speech: Speech) {
        current.withLock { current in
            guard current.speech === speech else { return }
            current.speech = nil
            set(.idle, &current)
        }
    }

    /// Pauses the current speech, or only this one if it is the current one.
    func pause(_ speech: Speech? = nil) {
        current.withLock { current in
            guard let running = current.speech, speech == nil || speech === running else { return }
            current.pauses += 1
            set(.paused, &current)
            running.output.pause()
        }
    }

    func resume() async -> Bool {
        await withCheckedContinuation { continuation in
            let isPaused = current.withLock { current in
                guard let speech = current.speech, current.state == .paused else { return false }
                speech.output.resume { [self, pauses = current.pauses] succeeded in
                    continuation.resume(returning: succeeded && resumed(speech, pauses: pauses))
                }
                return true
            }
            if !isPaused { continuation.resume(returning: false) }
        }
    }

    /// Returns false if the speech has ended or has been paused again meanwhile.
    private func resumed(_ speech: Speech, pauses: Int) -> Bool {
        current.withLock { current in
            guard current.speech === speech, current.pauses == pauses else { return false }
            set(.speaking, &current)
            return true
        }
    }

    /// Ends the lists of states.
    func close() { listeners.close() }

    private func set(_ state: SpeechState, _ current: inout Current) {
        if state != current.state { listeners.tell(state) }
        current.state = state
    }
}

/// The lists of states that somebody reads.
///
/// They have a queue instead of a lock: a stream calls `onTermination` while Swift holds a lock of the reading task,
/// and needs that lock to deliver a state. With a lock of ours around both, two threads can wait for each other forever.
private final class Listeners: Sendable {
    private typealias Listener = AsyncStream<SpeechState>.Continuation

    private final class All: @unchecked Sendable {
        var closed = false
        var listeners: [UUID: Listener] = [:]
    }

    private let queue = DispatchQueue(label: "KittenOxide.states", qos: .userInitiated)
    /// On the queue only.
    private let all = All()

    func add(_ listener: AsyncStream<SpeechState>.Continuation, state: SpeechState) {
        let id = UUID()
        queue.async { [queue, all] in
            listener.yield(state)
            if all.closed { return listener.finish() }
            all.listeners[id] = listener
            listener.onTermination = { _ in queue.async { all.listeners[id] = nil } }
        }
    }

    func tell(_ state: SpeechState) {
        queue.async { [all] in
            // Without those that ended before `onTermination` was set.
            all.listeners = all.listeners.filter { _, listener in
                if case .terminated = listener.yield(state) { false } else { true }
            }
        }
    }

    func close() {
        queue.async { [all] in
            all.closed = true
            all.listeners.values.forEach { $0.finish() }
        }
    }
}
