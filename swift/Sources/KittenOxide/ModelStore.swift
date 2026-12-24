import CryptoKit
import Foundation
import os

/// A file of a model, as this version of the package needs it.
struct ModelFile: Sendable {
    let name: String
    let size: Int64
    /// In hexadecimal.
    let sha256: String
}

/// The downloaded models: `<root>/<revision>/<name>`, and `<name>.part` until a file is complete and checked.
///
/// The unit of work is a transfer, which brings one file. Every `download` waits for one transfer after another, and
/// calls that need the same file wait for the same one. A transfer that nobody waits for is abandoned.
struct ModelStore: Sendable {
    let root: URL
    let revision: String
    let files: [KittenModel: [ModelFile]]
    private let freeSpace: @Sendable (URL) -> Int64?

    private struct Work {
        var calls: [UUID: (model: KittenModel, task: Task<KittenModelFiles, any Error>)] = [:]
        /// By the name of the file.
        var transfers: [String: Transfer] = [:]
    }

    /// The final names, and which `.part` files are begun, change only under this lock. All copies share it.
    ///
    /// Tasks and continuations are never cancelled or resumed under it: that takes a lock of the task, which is also
    /// held while the cancellation handler in `fetch` waits for this one.
    private let work = OSAllocatedUnfairLock(initialState: Work())

    init(
        root: URL, revision: String, files: [KittenModel: [ModelFile]],
        freeSpace: @escaping @Sendable (URL) -> Int64? = Self.freeSpace
    ) {
        self.root = root
        self.revision = revision
        self.files = files
        self.freeSpace = freeSpace
    }

    // MARK: What is there

    func downloadSize(_ model: KittenModel) -> Int64 { files[model]!.reduce(0) { $0 + $1.size } }

    func isDownloaded(_ model: KittenModel) -> Bool { files[model]!.allSatisfy(isPresent) }

    /// By name and size. The hash was checked before the file got its name.
    private func isPresent(_ file: ModelFile) -> Bool { size(of: url(file)) == file.size }

    private var folder: URL { root.appendingPathComponent(revision, isDirectory: true) }
    private func url(_ file: ModelFile) -> URL { folder.appendingPathComponent(file.name) }
    private func partial(_ file: ModelFile) -> URL { folder.appendingPathComponent("\(file.name).part") }

    private func size(of url: URL) -> Int64? {
        (try? FileManager.default.attributesOfItem(atPath: url.path))?[.size] as? Int64
    }

    /// What counts as received: a `.part` that is too long is of no use.
    private func partialSize(_ file: ModelFile) -> Int64 {
        let size = size(of: partial(file)) ?? 0
        return size > file.size ? 0 : size
    }

    private static func freeSpace(at url: URL) -> Int64? {
        let keys: Set<URLResourceKey> = [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey]
        guard let values = try? url.resourceValues(forKeys: keys) else { return nil }
        // The first counts what the system would clear away, but is 0 on some volumes.
        return [values.volumeAvailableCapacityForImportantUsage, values.volumeAvailableCapacity.map(Int64.init)]
            .compactMap { $0 }.max()
    }

    // MARK: Downloading

    func download(
        _ model: KittenModel, from source: URL, progress: @escaping @Sendable (DownloadProgress) -> Void = { _ in }
    ) async throws -> KittenModelFiles {
        let id = UUID()
        // A task of its own, so that `deleteDownload` can cancel it.
        let task = work.withLock { work in
            let task = Task { try await call(id, model, source, progress) }
            work.calls[id] = (model, task)
            return task
        }
        return try await withTaskCancellationHandler { try await task.value } onCancel: { task.cancel() }
    }

    private func call(
        _ id: UUID, _ model: KittenModel, _ source: URL, _ progress: @escaping @Sendable (DownloadProgress) -> Void
    ) async throws -> KittenModelFiles {
        let files = files[model]!
        let meter = Meter(total: downloadSize(model), progress: progress)
        defer { meter.close() }
        do {
            try Task.checkCancellation()
            if !isDownloaded(model) {
                try makeFolder()
                for file in files where !isPresent(file) { try await reuse(file) }
            }
            while true {
                meter.set(files.map { ($0.name, isPresent($0) ? $0.size : partialSize($0)) })
                let missing = files.filter { !isPresent($0) }
                if !missing.isEmpty {
                    guard ["http", "https"].contains(source.scheme?.lowercased()) else {
                        throw KittenError.download("The address \(source.absoluteString) is not one of http or https.")
                    }
                    try checkSpace(for: missing)
                }
                for file in missing {
                    try await fetch(file, from: source, for: id, meter)
                    meter.set([(file.name, file.size)])
                }
                let isWhole = try work.withLock { work in
                    try Task.checkCancellation()
                    // The shared file can have gone since, if it was damaged.
                    guard isDownloaded(model) else { return false }
                    // From here on, `deleteDownload` finds a complete model and no call.
                    work.calls[id] = nil
                    // It costs space only, and the next call tries again.
                    try? removeOldRevisions(of: model)
                    return true
                }
                if isWhole { return KittenModelFiles(url: folder.appendingPathComponent(model.rawValue)) }
            }
        } catch {
            work.withLock { $0.calls[id] = nil }
            if Task.isCancelled { throw CancellationError() }
            if error is KittenError { throw error }
            let cause = error as NSError
            throw KittenError.download("\(cause.localizedDescription) (\(cause.domain) \(cause.code))")
        }
    }

    private func makeFolder() throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        var root = root
        try root.setResourceValues(values)
    }

    /// Lets the app open the file while the iPhone is locked, from the first time that it was unlocked. That is the
    /// default, but an app can have a stricter one for its files. A model is no secret.
    private func allowWhileLocked(_ file: URL) {
        #if os(iOS)
        // If this fails, the file is as good as before.
        try? FileManager.default.setAttributes(
            [.protectionKey: FileProtectionType.completeUntilFirstUserAuthentication], ofItemAtPath: file.path)
        #endif
    }

    private func checkSpace(for missing: [ModelFile]) throws {
        let needed = missing.reduce(0) { $0 + $1.size - partialSize($1) }
        guard let free = freeSpace(root), free < needed else { return }
        let (need, have) = (needed.formatted(.byteCount(style: .file)), free.formatted(.byteCount(style: .file)))
        throw KittenError.download("There is not enough free space: it needs \(need), and there is \(have).")
    }

    /// Waits until the file is there. Joins the transfer that is under way, or begins one.
    private func fetch(_ file: ModelFile, from source: URL, for id: UUID, _ meter: Meter) async throws {
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
                let result: Result<Void, any Error>? = work.withLock { work in
                    if Task.isCancelled { return .failure(CancellationError()) }
                    // Another call may have brought it since this one looked.
                    if isPresent(file) { return .success(()) }
                    let last = work.transfers[file.name]
                    let transfer = last.flatMap { $0.isAbandoned ? nil : $0 } ?? Transfer()
                    transfer.waiting[id] = (continuation, meter)
                    if transfer === last { return nil }
                    work.transfers[file.name] = transfer
                    transfer.task = Task { [last = last?.task] in
                        // An abandoned one may still have the `.part` open.
                        await last?.value
                        await run(transfer, file, source)
                    }
                    return nil
                }
                if let result { continuation.resume(with: result) }
            }
        } onCancel: {
            let (waiter, abandoned) = work.withLock { work -> (Transfer.Waiter?, Transfer.Abandoned?) in
                guard let transfer = work.transfers[file.name], let waiter = transfer.waiting.removeValue(forKey: id)
                else { return (nil, nil) }
                return (waiter, transfer.waiting.isEmpty ? transfer.abandon() : nil)
            }
            waiter?.continuation.resume(throwing: CancellationError())
            abandoned?.end()
        }
    }

    /// How many calls wait for the file. For tests.
    func callers(of name: String) -> Int { work.withLock { $0.transfers[name]?.waiting.count ?? 0 } }

    // MARK: A transfer

    private func run(_ transfer: Transfer, _ file: ModelFile, _ source: URL) async {
        let result: Result<Void, any Error>
        do {
            try await receive(transfer, file, source)
            try await install(transfer, file)
            result = .success(())
        } catch {
            result = .failure(error)
        }
        let waiting = work.withLock { work in
            if work.transfers[file.name] === transfer { work.transfers[file.name] = nil }
            return transfer.takeWaiting()
        }
        waiting.forEach { $0.continuation.resume(with: result) }
    }

    /// Completes the `.part`.
    private func receive(_ transfer: Transfer, _ file: ModelFile, _ source: URL) async throws {
        let partial = partial(file)
        if let size = size(of: partial), size > file.size { try remove(partial) }
        while true {
            let offset = partialSize(file)
            report(offset, of: file, transfer)
            if offset == file.size { return }

            let handle = try whileWanted(transfer) {
                let descriptor = open(partial.path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0o644)
                guard descriptor >= 0 else { throw POSIXError.last }
                return FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
            }
            defer { try? handle.close() }
            allowWhileLocked(partial)
            let connection = Connection(file: file, offset: offset, handle: handle) {
                report($0, of: file, transfer)
            }
            do {
                return try await connection.run(source.appendingPathComponent(file.name))
            } catch {
                if connection.isSpoilt { try remove(partial) }
                // Happens once at most: the next request has no range.
                guard error is Connection.RangeRefused else { throw error }
            }
        }
    }

    /// Checks the whole `.part` and gives it its final name. An engine may have an older file of that name open: it
    /// keeps that one, since renaming replaces the file and does not write to it.
    private func install(_ transfer: Transfer, _ file: ModelFile) async throws {
        let (partial, final) = (partial(file), url(file))
        guard try await sha256(of: partial, storing: true) == file.sha256 else {
            try? remove(partial)
            throw KittenError.download("\(file.name) is not the expected file: its checksum differs.")
        }
        try whileWanted(transfer) {
            guard rename(partial.path, final.path) == 0 else { throw POSIXError.last }
        }
    }

    private func report(_ received: Int64, of file: ModelFile, _ transfer: Transfer) {
        let meters = work.withLock { _ in transfer.waiting.values.map(\.meter) }
        // Not under the lock, because this calls the app.
        meters.forEach { $0.set([(file.name, received)]) }
    }

    /// For what makes files. After `deleteDownload`, an abandoned transfer must not bring them back.
    private func whileWanted<T: Sendable>(_ transfer: Transfer, _ act: @Sendable () throws -> T) throws -> T {
        try work.withLock { _ in
            if transfer.isAbandoned { throw CancellationError() }
            return try act()
        }
    }

    /// For work that takes a while, and so must not hold up the threads that all Swift tasks share.
    private static let disk = DispatchQueue(label: "KittenOxide.disk", attributes: .concurrent)

    /// `storing` is for a file that is about to get its final name.
    private func sha256(of url: URL, storing: Bool = false) async throws -> String {
        let isCancelled = OSAllocatedUnfairLock(initialState: false)
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                Self.disk.async {
                    continuation.resume(with: Result {
                        if storing { try Self.store(url) }
                        return try Self.sha256(of: url) { isCancelled.withLock { $0 } }
                    })
                }
            }
        } onCancel: {
            isCancelled.withLock { $0 = true }
        }
    }

    /// Brings the contents to the disk before anything that is written later. Otherwise the new name could survive a
    /// power failure, and the contents not. The order is enough: a file that is lost with its name is downloaded again.
    private static func store(_ url: URL) throws {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        while fcntl(handle.fileDescriptor, F_BARRIERFSYNC) == -1 {
            if errno == EINTR { continue }
            // Not every file system has it. Any other error is one of the disk, which may not be reported a second time.
            guard [ENOTSUP, ENOTTY, EINVAL].contains(errno) else { throw POSIXError.last }
            return try handle.synchronize()
        }
    }

    private static func sha256(of url: URL, isCancelled: () -> Bool) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hash = SHA256()
        while try autoreleasepool(invoking: {
            guard let block = try handle.read(upToCount: 1 << 20), !block.isEmpty else { return false }
            hash.update(data: block)
            return true
        }) {
            if isCancelled() { throw CancellationError() }
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    // MARK: Deleting

    /// Ends the downloads of the model with `CancellationError`. Goes on if its own task is cancelled.
    func deleteDownload(_ model: KittenModel) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
            Self.disk.async { continuation.resume(with: Result { try delete(model) }) }
        }
    }

    private func delete(_ model: KittenModel) throws {
        dispatchPrecondition(condition: .onQueue(Self.disk)) // never the caller's thread: it may be the main one
        // Before the model's own files: if the app ends in between, the model is still there to be deleted again.
        do { try removeDamaged(split(model).shared) } catch { throw KittenError.storage(error.localizedDescription) }
        while true {
            let running = work.withLock { work in
                work.calls.values.filter { $0.model == model && !$0.task.isCancelled }.map(\.task)
            }
            running.forEach { $0.cancel() }
            let done = work.withLock { work -> (abandoned: [Transfer.Abandoned], result: Result<Void, any Error>)? in
                // A new call has come in between.
                if work.calls.values.contains(where: { $0.model == model && !$0.task.isCancelled }) { return nil }
                let files = filesToDelete(of: model, work)
                let abandoned = files.compactMap { work.transfers[$0.name]?.abandon() }
                return (abandoned, Result { try remove(files, of: model) })
            }
            guard let done else { continue }
            done.abandoned.forEach { $0.end() }
            do { return try done.result.get() } catch { throw KittenError.storage(error.localizedDescription) }
        }
    }

    private func filesToDelete(of model: KittenModel, _ work: Work) -> [ModelFile] {
        let (own, shared) = split(model)
        let othersNeedShared = files.keys.contains { $0 != model && isDownloaded($0) }
            || work.calls.values.contains { $0.model != model && !$0.task.isCancelled }
        return othersNeedShared ? own : own + shared
    }

    /// Removes shared files that would be kept for another model, but are of no use to it either: whoever deletes a
    /// damaged model has to get a good one with the next download. Only the hash tells, since the size is right.
    private func removeDamaged(_ files: [ModelFile]) throws {
        for file in files where isPresent(file) {
            let checked = number(of: url(file))
            // Not under the lock, since it takes a while. A file that cannot be read may be good.
            guard let hash = try? Self.sha256(of: url(file), isCancelled: { false }), hash != file.sha256
            else { continue }
            // Unless a download has replaced it since.
            try work.withLock { _ in if number(of: url(file)) == checked { try remove(url(file)) } }
        }
    }

    /// The file system's own number of a file.
    private func number(of url: URL) -> Int? {
        (try? FileManager.default.attributesOfItem(atPath: url.path))?[.systemFileNumber] as? Int
    }

    private func remove(_ files: [ModelFile], of model: KittenModel) throws {
        for file in files {
            try remove(partial(file))
            try remove(url(file))
        }
        try removeOldRevisions(of: model)
    }

    private func split(_ model: KittenModel) -> (own: [ModelFile], shared: [ModelFile]) {
        let others = Set(files.filter { $0.key != model }.values.joined().map(\.name))
        return (files[model]!.filter { !others.contains($0.name) }, files[model]!.filter { others.contains($0.name) })
    }

    private func remove(_ url: URL) throws {
        do { try FileManager.default.removeItem(at: url) } catch CocoaError.fileNoSuchFile {}
    }

    // MARK: Other revisions, from before an update of the app

    private func oldFolders() -> [URL] {
        let all = try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: [.isDirectoryKey])
        return (all ?? []).filter {
            $0.lastPathComponent != revision
                && (try? $0.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true
        }
    }

    /// Links to a file of another revision if it is the same one.
    private func reuse(_ file: ModelFile) async throws {
        for old in oldFolders().map({ $0.appendingPathComponent(file.name) }) where size(of: old) == file.size {
            let hash = try? await sha256(of: old)
            try Task.checkCancellation()
            guard hash == file.sha256 else { continue }
            let isThere = try work.withLock { work in
                try Task.checkCancellation()
                if isPresent(file) { return true }
                // One of the wrong size.
                try remove(url(file))
                // Fails if another call has just removed the old one. Then there is a download instead.
                guard link(old.path, url(file).path) == 0 else { return false }
                allowWhileLocked(url(file))
                if work.transfers[file.name] == nil { try remove(partial(file)) }
                return true
            }
            if isThere { return }
        }
    }

    /// Keeps what other models have there, with the files that they share.
    private func removeOldRevisions(of model: KittenModel) throws {
        let own = split(model).own
        let others = files.keys.filter { $0 != model }.flatMap { split($0).own }
        for folder in oldFolders() {
            let isUsed = others.contains { size(of: folder.appendingPathComponent($0.name)) != nil }
            if !isUsed { try remove(folder) }
            for name in own.map(\.name) where isUsed {
                try remove(folder.appendingPathComponent(name))
                try remove(folder.appendingPathComponent("\(name).part"))
            }
        }
    }
}

/// Brings one file. Belongs to the lock of the store.
private final class Transfer: @unchecked Sendable {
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
private final class Meter: @unchecked Sendable {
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

/// One request, whose answer goes to the end of a file. It checks all that can be checked before the hash.
private final class Connection: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    struct RangeRefused: Error {}

    private let file: ModelFile
    private let offset: Int64
    private let handle: FileHandle
    private let report: @Sendable (Int64) -> Void

    // On the queue of the session, and after `run`.
    private var received: Int64
    private var failure: (any Error)?
    /// What the file has in it is of no use.
    private(set) var isSpoilt = false

    /// Cancelling can bring the result before there is a continuation.
    private struct Ending {
        var continuation: CheckedContinuation<Void, any Error>?
        var result: Result<Void, any Error>?
    }

    private let ending = OSAllocatedUnfairLock(initialState: Ending())

    /// `handle` appends, and `offset` is where the file ends.
    init(file: ModelFile, offset: Int64, handle: FileHandle, report: @escaping @Sendable (Int64) -> Void) {
        self.file = file
        self.offset = offset
        self.handle = handle
        self.report = report
        received = offset
    }

    func run(_ url: URL) async throws {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.urlCache = nil
        configuration.httpCookieStorage = nil
        configuration.urlCredentialStorage = nil
        let session = URLSession(configuration: configuration, delegate: self, delegateQueue: nil)
        // The session holds its delegate until then.
        defer { session.finishTasksAndInvalidate() }

        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData)
        // Sizes and ranges are those of the plain file.
        request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
        if offset > 0 { request.setValue("bytes=\(offset)-", forHTTPHeaderField: "Range") }
        let task = session.dataTask(with: request)
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let result = ending.withLock { ending in
                    ending.continuation = ending.result == nil ? continuation : nil
                    return ending.result
                }
                if let result { continuation.resume(with: result) } else { task.resume() }
            }
        } onCancel: {
            task.cancel()
        }
    }

    // MARK: URLSessionDataDelegate

    func urlSession(
        _ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        do {
            try begin(response)
            completionHandler(.allow)
        } catch {
            failure = error
            completionHandler(.cancel)
        }
    }

    /// Leaves the file alone unless the answer looks like the model.
    private func begin(_ response: URLResponse) throws {
        guard let response = response as? HTTPURLResponse else { throw URLError(.badServerResponse) }
        let start: Int64
        switch response.statusCode {
        case 200: start = 0
        case 206 where offset > 0:
            start = offset
            let range = response.value(forHTTPHeaderField: "Content-Range") ?? "nothing"
            guard range.hasPrefix("bytes \(offset)-") else {
                throw KittenError.download("The server sent the wrong part of \(file.name): \(range).")
            }
        case 416 where offset > 0:
            isSpoilt = true
            throw RangeRefused()
        default:
            throw KittenError.download("The server answered with status \(response.statusCode) for \(file.name).")
        }
        if response.mimeType == "text/html" {
            throw KittenError.download(
                "The server sent a web page instead of \(file.name). Perhaps the network asks for a login.")
        }
        let length = response.expectedContentLength
        guard length < 0 || length == file.size - start else { throw wrongLength }
        if start < offset {
            try handle.truncate(atOffset: 0)
            received = 0
            report(0)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        if failure != nil { return }
        do {
            guard received + Int64(data.count) <= file.size else {
                isSpoilt = true
                throw wrongLength
            }
            try handle.write(contentsOf: data)
            received += Int64(data.count)
            report(received)
        } catch {
            failure = error
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?) {
        if failure == nil, error == nil, received < file.size {
            isSpoilt = true
            failure = wrongLength
        }
        let result: Result<Void, any Error> = (failure ?? error).map { .failure($0) } ?? .success(())
        let continuation = ending.withLock { ending in
            ending.result = result
            return ending.continuation.take()
        }
        continuation?.resume(with: result)
    }

    private var wrongLength: KittenError {
        .download("The server sent something else than \(file.name): its length differs.")
    }
}

private extension POSIXError {
    /// Of the call that has just failed.
    static var last: POSIXError { POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
}
