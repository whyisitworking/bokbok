import Foundation

/// Brings one file. Belongs to the lock of the store.
final class Transfer: @unchecked Sendable {
    typealias Waiter = (continuation: CheckedContinuation<Void, any Error>, meter: Meter)

    var task: Task<Void, Never>?
    var waiting: [UUID: Waiter] = [:]
    /// Nobody can join any more, and it must not make files.
    private(set) var isAbandoned = false

    func takeWaiting() -> [Waiter] {
        defer { waiting = [:] }
        return Array(waiting.values)
    }

    /// The caller has to `end` the result after it has left the lock.
    func abandon() -> Abandoned {
        isAbandoned = true
        return Abandoned(task: task, waiting: takeWaiting())
    }

    struct Abandoned: Sendable {
        let task: Task<Void, Never>?
        let waiting: [Waiter]

        func end() {
            task?.cancel()
            waiting.forEach { $0.continuation.resume(throwing: CancellationError()) }
        }
    }
}

/// Adds up the progress of one call of `download`, and tells the app of one step at a time, none after `close`.
final class Meter: @unchecked Sendable {
    private let total: Int64
    private let progress: @Sendable (DownloadProgress) -> Void
    private let lock = NSLock()
    private var received: [String: Int64] = [:]
    private var last: Int64?
    private var isClosed = false

    init(total: Int64, progress: @escaping @Sendable (DownloadProgress) -> Void) {
        self.total = total
        self.progress = progress
    }

    func set(_ files: [(name: String, received: Int64)]) {
        lock.withLock {
            for file in files { received[file.name] = file.received }
            let sum = received.values.reduce(0, +)
            if isClosed || sum == last { return }
            last = sum
            progress(DownloadProgress(received: sum, total: total))
        }
    }

    func close() { lock.withLock { isClosed = true } }
}
