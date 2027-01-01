/// iPhone: the audio session, its interruptions and routes. Mac: the output device.
public final class DeviceRights: SoundRights {
    public var onLost: ((Cause) -> Void)?
    public init() { fatalError("Task 3") }
    public func take() -> Bool { fatalError("Task 3") }
    public func giveBack() { fatalError("Task 3") }
}
