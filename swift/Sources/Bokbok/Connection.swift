import Foundation
import os

/// One request, whose answer goes to the end of a file. It checks all that can be checked before the hash.
final class Connection: NSObject, URLSessionDataDelegate, @unchecked Sendable {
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
                throw BokbokError.download("The server sent the wrong part of \(file.name): \(range).")
            }
        case 416 where offset > 0:
            isSpoilt = true
            throw RangeRefused()
        default:
            throw BokbokError.download("The server answered with status \(response.statusCode) for \(file.name).")
        }
        if response.mimeType == "text/html" {
            throw BokbokError.download(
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

    private var wrongLength: BokbokError {
        .download("The server sent something else than \(file.name): its length differs.")
    }
}
