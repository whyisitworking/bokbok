import Foundation

nonisolated public enum Phase: Equatable, Sendable {
    /// No text.
    case empty
    /// Not started.
    case ready
    /// The person pressed Play, and the sound is not made yet.
    case gettingReady
    case playing, paused
    /// Heard to the end.
    case finished

    /// The person wants to hear it: the button shows Pause.
    public var isRunning: Bool { self == .gettingReady || self == .playing }
}

/// Why it paused, if it was not the person.
nonisolated public enum Cause: Equatable, Sendable {
    /// A call or another app's sound: an iPhone does not say which.
    case otherSound
    case headphones, full, failed
}

/// In seconds.
nonisolated public struct MadeIn: Equatable, Sendable {
    public var speech: Double
    public var computing: Double
    public init(speech: Double, computing: Double) { (self.speech, self.computing) = (speech, computing) }
}

nonisolated public struct PlayerState: Equatable, Sendable {
    public var phase = Phase.empty
    /// The sentence that is heard, or will be next.
    public var sentence = 0
    /// The word that is heard, in the text. Nil before the first and in silence at the start.
    public var word: Range<Int>?
    /// Everything before this place in the text has the strong colour.
    public var spokenUntil = 0
    /// In seconds, as `total`.
    public var played = 0.0
    public var total = 0.0
    /// 0 to 1, for the bar.
    public var fraction = 0.0
    public var cause: Cause?
    /// In ``Phase/finished``, if the whole text was made since it was opened or changed.
    public var madeIn: MadeIn?
    /// While a file is being saved. Nothing can be played or changed.
    public var isLocked = false
    public init() {}
}

/// The finished sound of a text, sentence by sentence. For any thread.
nonisolated public protocol MadeSound: AnyObject, Sendable {
    var sentences: Int { get }
    /// Samples of this sentence.
    func size(_ sentence: Int) -> Int
    /// Up to `count` samples. Empty at the end.
    func read(_ sentence: Int, from: Int, count: Int) throws -> [Int16]
    func words(_ sentence: Int) -> [Word]
}

/// Each call has taken effect, and ``state`` shows it, when it returns.
public protocol SpeechPlayer: AnyObject {
    var state: Live<PlayerState> { get }
    /// Where the sentences of the text are. They cover it without gaps.
    var sentences: Live<[Range<Int>]> { get }
    /// What the page has to tell the person: a model that is missing, damaged or not for this device.
    var onFault: ((EngineFault) -> Void)? { get set }

    /// A new text, not playing. Forgets the sound of the one before.
    func open(_ text: String, voice: Voice, speed: Double, sentence: Int)
    /// From the beginning if it was heard to the end.
    func play()
    func pause(_ cause: Cause?)
    func jump(to sentence: Int)
    /// Positive or negative seconds.
    func jump(by seconds: Int)
    func jump(toFraction fraction: Double)
    /// These make the sound again, and go on from the start of the current sentence. After the end: from the beginning.
    func set(voice: Voice)
    func set(speed: Double)
    func set(options: EngineOptions)
    /// The sound fades out over 5 seconds, then it pauses.
    func fadeOut()
    /// Pauses, locks the player, and makes what is missing. The sound can be read until ``unlock()``, which has to be called
    /// in any case. Throws ``EngineFault``, `CancellationError`, or the system's error if the device is full.
    func makeAll(_ onProgress: @escaping (_ made: Double, _ total: Double) -> Void) async throws -> any MadeSound
    func unlock()
}

/// What the lock screen shows.
nonisolated public struct NowPlaying: Equatable, Sendable {
    public var title: String
    public var line: String
    public init(title: String, line: String) { (self.title, self.line) = (title, line) }
}

nonisolated public enum Sleep: Equatable, Sendable { case off, minutes(Int), endOfChapter }

public protocol SleepTimer: AnyObject {
    var state: Live<Sleep> { get }
    func set(_ sleep: Sleep)
    /// The page asks before it goes on with the next chapter. True if it has to stop here; the timer is then off.
    func stopsAtChapterEnd() -> Bool
}

/// The loudspeaker for 24 kHz, one channel, 16 bits. Starts paused.
public protocol SoundOutput: AnyObject {
    /// Samples heard since the last `flush`, up to all that were written. Never goes back in between, also when the output changes.
    var heard: Int { get }
    /// How many samples it takes now. It holds one second.
    var room: Int { get }
    /// At most `room` samples.
    func write(_ samples: [Int16])
    /// Throws if the system gives no sound.
    func play() throws
    /// Silent at once. Nothing that was written is lost.
    func pause()
    /// Throws away what was not heard yet, and counts from zero.
    func flush()
    /// 0 to 1.
    func setVolume(_ volume: Double)
}

/// The right to make sound: the audio session, and headphones that stay plugged in.
public protocol SoundRights: AnyObject {
    /// Called once when the right is lost. It is given back by then.
    var onLost: ((Cause) -> Void)? { get set }
    /// False if the system refuses, for example during a call. Again while it has it: true.
    func take() -> Bool
    func giveBack()
}
