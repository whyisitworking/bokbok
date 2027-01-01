public final class SleepClock: SleepTimer {
    public let state = Live(Sleep.off)
    public init(player: any SpeechPlayer, timing: any Timing) { fatalError("Task 7") }
    public func set(_ sleep: Sleep) { fatalError("Task 7") }
    public func stopsAtChapterEnd() -> Bool { fatalError("Task 7") }
}
