import AVFoundation
import os

/// How a player takes and releases the audio session of the app.
struct AudioSession: Sendable {
    /// The system allows no sound now, for example during a call.
    struct Refused: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    /// Activates it. The argument says whether the player holds it already.
    let take: @Sendable (Bool) throws -> Void
    let release: @Sendable () -> Void

    #if os(iOS)
    /// The app has one, for all engines. It is released when the last speech ends.
    static let system: AudioSession? = AudioSession { isHeld in
        try users.withLock { users in
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback, mode: .spokenAudio, options: .duckOthers)
            do { try session.setActive(true) } catch { throw Refused(message: error.localizedDescription) }
            if !isHeld { users += 1 }
        }
    } release: {
        users.withLock { users in
            users -= 1
            guard users == 0 else { return }
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        }
    }

    private static let users = OSAllocatedUnfairLock(initialState: 0)

    /// For the tests.
    static var isFree: Bool { users.withLock { $0 == 0 } }
    #else
    /// A Mac has none.
    static let system: AudioSession? = nil
    #endif
}
