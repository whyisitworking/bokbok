import Foundation
import MediaPlayer

/// The lock screen, Control Center, headphones and the Mac's media keys. Shows nothing before the first Play.
public final class MediaKeys {
    private let player: any SpeechPlayer
    private let content: () -> NowPlaying
    private var isRegistered = false
    private var isShown = false
    /// What the system was told last, from which it counts on by itself.
    private var told: (state: PlayerState, content: NowPlaying, time: Double)?

    /// `content` is asked whenever it shows something.
    public init(player: any SpeechPlayer, content: @escaping () -> NowPlaying) {
        (self.player, self.content) = (player, content)
        player.state.watch { [weak self] in self?.follow($0) }
    }

    private func follow(_ state: PlayerState) {
        if hasNothing(state) {
            // One task later: between two chapters the text is opened, and played at once.
            if isShown { Task { if hasNothing(player.state.value) { takeAway() } } }
            return
        }
        if !isShown {
            if !state.phase.isRunning { return }
            isShown = true
            register()
            for command in used { command.isEnabled = true }
        }
        show(state)
    }

    private func hasNothing(_ state: PlayerState) -> Bool { state.phase == .empty || state.phase == .ready }

    private func show(_ state: PlayerState) {
        let shown = content(), now = ProcessInfo.processInfo.systemUptime
        if let told {
            let passed = told.state.phase == .playing ? now - told.time : 0
            // Not with every tick, but after a jump also inside a sentence.
            if told.state.phase == state.phase && told.content == shown && abs(state.total - told.state.total) <= 1
                && abs(state.played - told.state.played - passed) <= 1 { return }
        }
        told = (state, shown, now)
        let center = MPNowPlayingInfoCenter.default()
        center.nowPlayingInfo = [
            MPMediaItemPropertyTitle: shown.title,
            MPMediaItemPropertyArtist: shown.line,
            MPMediaItemPropertyPlaybackDuration: state.total,
            MPNowPlayingInfoPropertyElapsedPlaybackTime: state.played,
            MPNowPlayingInfoPropertyPlaybackRate: state.phase == .playing ? 1.0 : 0.0,
            MPNowPlayingInfoPropertyMediaType: MPNowPlayingInfoMediaType.audio.rawValue,
        ]
        #if os(macOS)
        center.playbackState = state.phase.isRunning ? .playing : .paused
        #endif
    }

    private func takeAway() {
        if !isShown { return }
        isShown = false
        told = nil
        let center = MPNowPlayingInfoCenter.default()
        center.nowPlayingInfo = nil
        #if os(macOS)
        center.playbackState = .stopped
        #endif
        for command in used { command.isEnabled = false }
    }

    private var used: [MPRemoteCommand] {
        let commands = MPRemoteCommandCenter.shared()
        return [
            commands.playCommand, commands.pauseCommand, commands.togglePlayPauseCommand, commands.skipBackwardCommand,
            commands.skipForwardCommand, commands.changePlaybackPositionCommand,
        ]
    }

    private func register() {
        if isRegistered { return }
        isRegistered = true
        let commands = MPRemoteCommandCenter.shared()
        for command in [
            commands.stopCommand, commands.nextTrackCommand, commands.previousTrackCommand, commands.seekBackwardCommand,
            commands.seekForwardCommand, commands.changePlaybackRateCommand, commands.changeRepeatModeCommand,
            commands.changeShuffleModeCommand, commands.ratingCommand, commands.likeCommand, commands.dislikeCommand,
            commands.bookmarkCommand, commands.enableLanguageOptionCommand, commands.disableLanguageOptionCommand,
        ] { command.isEnabled = false }
        commands.skipBackwardCommand.preferredIntervals = [10]
        commands.skipForwardCommand.preferredIntervals = [10]
        on(commands.playCommand) { player, _ in player.play() }
        on(commands.pauseCommand) { player, _ in player.pause(nil) }
        on(commands.togglePlayPauseCommand) { player, _ in
            if player.state.value.phase.isRunning { player.pause(nil) } else { player.play() }
        }
        on(commands.skipBackwardCommand) { player, _ in player.jump(by: -10) }
        on(commands.skipForwardCommand) { player, _ in player.jump(by: 10) }
        on(commands.changePlaybackPositionCommand) { player, time in
            let total = player.state.value.total
            if total > 0 { player.jump(toFraction: min(max(time / total, 0), 1)) }
        }
    }

    /// `action` gets the player, and the place that was asked for, which only a change of position has.
    private func on(_ command: MPRemoteCommand, _ action: @escaping (any SpeechPlayer, Double) -> Void) {
        command.addTarget(handler: Self.handler { [weak self] time in
            guard let self, !player.state.value.isLocked else { return false }
            action(player, time)
            return true
        })
    }

    /// Nonisolated: the system does not say on which thread it calls.
    nonisolated private static func handler(
        _ action: @escaping @MainActor @Sendable (Double) -> Bool
    ) -> @Sendable (MPRemoteCommandEvent) -> MPRemoteCommandHandlerStatus {
        { event in
            let time = (event as? MPChangePlaybackPositionCommandEvent)?.positionTime ?? 0
            guard Thread.isMainThread else {
                Task { @MainActor in _ = action(time) }
                return .success
            }
            return MainActor.assumeIsolated { action(time) } ? .success : .commandFailed
        }
    }
}
