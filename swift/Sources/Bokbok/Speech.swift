import os

/// A running `speak`: its output, its words, and how it ended. The first ending counts, and stops the output.
final class Speech: Sendable {
    let output: any AudioOutput
    private let playback: Playback
    private let ending = OSAllocatedUnfairLock<Engine.Ending?>(initialState: nil)
    private let (words, coming) = AsyncStream.makeStream(of: SpokenWord.self)
    private let allHeard = OSAllocatedUnfairLock(initialState: false)

    init(output: any AudioOutput, playback: Playback) {
        self.output = output
        self.playback = playback
    }

    var hasEnded: Bool { ending.withLock { $0 != nil } }

    func start(onInterruption: @escaping @Sendable (String?) -> Void) throws {
        try output.start(onInterruption: onInterruption)
    }

    // MARK: Words

    /// Words that are about to go to the output.
    func expect(_ words: [SpokenWord]) { words.forEach { coming.yield($0) } }

    /// There are no more words, and all have been heard.
    func expectNoMore() {
        allHeard.withLock { $0 = true }
        coming.finish()
    }

    /// Calls `onWord` for each word when the output reaches it. Returns after the last one, when the speech has ended,
    /// or when its task is cancelled.
    func tell(_ onWord: (@Sendable (SpokenWord) -> Void)?) async {
        guard let onWord else { return }
        var last: Int?
        for await word in words {
            // After the end, the output may be busy with stopping, so it is not asked any more.
            while !hasEnded, !allHeard.withLock({ $0 }) {
                if playback.state == .paused {
                    for await state in playback.states where state != .paused { break }
                    if Task.isCancelled { return }
                    continue
                }
                let heard = await output.heard()
                let left = heard.map { word.start - .samples($0) } ?? .zero
                if left < .zero {
                    if playback.state == .paused { continue }
                    break
                }
                // Usually only once per word. The sound can stop meanwhile, so this looks again, and does not wait for
                // too long in case the speech ends first. Without a clock, or if it stands still, the sound has not
                // begun or waits for something: nobody knows for how long, so this looks about 30 times a second.
                let stands = heard == nil || heard == last
                let pause = min(max(left + .milliseconds(3), .milliseconds(stands ? 34 : 0)), .milliseconds(250))
                last = heard
                do { try await Task.sleep(for: pause, tolerance: .milliseconds(3)) } catch { return }
            }
            if hasEnded || Task.isCancelled { return }
            onWord(word)
        }
    }

    /// Returns the ending that counts.
    @discardableResult
    func end(_ new: Engine.Ending) -> Engine.Ending {
        let (first, ending) = ending.withLock { ending in
            if let ending { return (false, ending) }
            ending = new
            return (true, new)
        }
        if first {
            output.stop()
            playback.end(self)
        }
        return ending
    }
}
