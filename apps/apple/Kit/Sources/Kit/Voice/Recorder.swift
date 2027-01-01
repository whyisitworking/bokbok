public final class Recorder: Microphone {
    public init() { fatalError("Task 5") }
    public func isAllowed() async -> Bool { fatalError("Task 5") }
    public func record(_ onSeconds: @escaping (Double) -> Void) async -> [Float]? { fatalError("Task 5") }
    public func stop() { fatalError("Task 5") }
}
