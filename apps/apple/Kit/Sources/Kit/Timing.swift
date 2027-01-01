import Foundation

/// Time, so that tests need not wait. Seconds.
public protocol Timing: AnyObject {
    /// Never goes back.
    var now: Double { get }
    /// Calls `work` once, later, on the main actor, unless it is cancelled before.
    @discardableResult
    func after(_ seconds: Double, _ work: @escaping () -> Void) -> Later
}

/// Something that is going to happen.
public final class Later {
    var work: (() -> Void)?
    init(_ work: @escaping () -> Void) { self.work = work }
    public func cancel() { work = nil }
    func run() {
        let work = work
        self.work = nil
        work?()
    }
}

public final class RealTiming: Timing {
    public init() {}
    public var now: Double { ProcessInfo.processInfo.systemUptime }

    public func after(_ seconds: Double, _ work: @escaping () -> Void) -> Later {
        let later = Later(work)
        Task {
            try? await Task.sleep(for: .seconds(seconds), tolerance: .milliseconds(2))
            later.run()
        }
        return later
    }
}
