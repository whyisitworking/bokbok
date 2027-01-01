public final class SleepClock: SleepTimer {
    public let state = Live(Sleep.off)
    private let player: any SpeechPlayer
    private let timing: any Timing
    private var counting: Later?
    /// A chapter that ends while the sound fades out is the last one too.
    private var isFading = false

    public init(player: any SpeechPlayer, timing: any Timing) { (self.player, self.timing) = (player, timing) }

    public func set(_ sleep: Sleep) {
        counting?.cancel()
        isFading = false
        state.set(sleep)
        if case .minutes(let minutes) = sleep { count(minutes * 60) }
    }

    public func stopsAtChapterEnd() -> Bool {
        if state.value != .endOfChapter && !isFading { return false }
        isFading = false
        state.set(.off)
        return true
    }

    private func count(_ seconds: Int) {
        counting = timing.after(1) { [weak self] in
            guard let self else { return }
            // A pause does not use it up.
            let left = player.state.value.phase == .playing ? seconds - 1 : seconds
            if left > 0 {
                state.set(.minutes((left + 59) / 60))
                count(left)
            } else {
                fadeOut()
            }
        }
    }

    private func fadeOut() {
        state.set(.off)
        isFading = true
        player.fadeOut()
        // A little longer than the fade.
        counting = timing.after(6) { [weak self] in self?.isFading = false }
    }
}
