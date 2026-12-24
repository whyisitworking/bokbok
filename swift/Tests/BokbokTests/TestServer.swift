import Foundation
import Network
import os

/// A small HTTP server on this machine, for one test. Every answer closes its connection.
final class TestServer: Sendable {
    struct Request: Sendable, Equatable {
        let path: String
        /// The names are in lower case.
        let headers: [String: String]

        var name: String { String(path.split(separator: "/").last ?? "") }
        var range: String? { headers["range"] }
        /// Where the range begins.
        var offset: Int? { range.flatMap { Int($0.dropFirst("bytes=".count).dropLast()) } }
    }

    struct Response: Sendable {
        var status = 200
        var headers: [String: String] = [:]
        var body = Data()
        /// Whether to say how long the body is.
        var tellsLength = true
        /// Breaks the connection after so many bytes of the body.
        var dropsAfter: Int?
        /// Waits for `release` after so many bytes of the body.
        var holdsAfter: Int?

        /// The file, or the part of it that was asked for.
        static func file(_ data: Data, for request: Request) -> Response {
            guard let offset = request.offset else { return Response(body: data) }
            return Response(
                status: 206, headers: ["Content-Range": "bytes \(offset)-\(data.count - 1)/\(data.count)"],
                body: data.dropFirst(offset))
        }
    }

    private struct State {
        var answer: @Sendable (Request) -> Response
        var requests: [Request] = []
        var held: [@Sendable () -> Void] = []
    }

    private let listener: NWListener
    private let queue = DispatchQueue(label: "TestServer")
    private let state: OSAllocatedUnfairLock<State>

    init(answer: @escaping @Sendable (Request) -> Response) async throws {
        state = OSAllocatedUnfairLock(initialState: State(answer: answer))
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: .ipv4(.loopback), port: .any)
        listener = try NWListener(using: parameters)
        listener.newConnectionHandler = { [weak self] connection in
            guard let self else { return connection.cancel() }
            connection.start(queue: queue)
            receive(from: connection, head: Data())
        }
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
            listener.stateUpdateHandler = { [listener] state in
                switch state {
                case .ready: continuation.resume()
                case .failed(let error): continuation.resume(throwing: error)
                default: return
                }
                listener.stateUpdateHandler = nil
            }
            listener.start(queue: queue)
        }
    }

    deinit { listener.cancel() }

    var url: URL { URL(string: "http://127.0.0.1:\(listener.port!.rawValue)/models/")! }
    var requests: [Request] { state.withLock { $0.requests } }
    /// How many answers wait for `release`.
    var held: Int { state.withLock { $0.held.count } }

    func answer(_ new: @escaping @Sendable (Request) -> Response) { state.withLock { $0.answer = new } }

    /// Sends the rest of the answers that are held.
    func release() {
        let held = state.withLock { state in
            defer { state.held = [] }
            return state.held
        }
        held.forEach { $0() }
    }

    private func receive(from connection: NWConnection, head: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65_536) {
            [weak self] data, _, isComplete, error in
            guard let self, let data, error == nil else { return connection.cancel() }
            let head = head + data
            if let end = head.range(of: Data("\r\n\r\n".utf8)) {
                answer(String(decoding: head[..<end.lowerBound], as: UTF8.self), on: connection)
            } else if isComplete {
                connection.cancel()
            } else {
                receive(from: connection, head: head)
            }
        }
    }

    private func answer(_ head: String, on connection: NWConnection) {
        let lines = head.components(separatedBy: "\r\n")
        var headers: [String: String] = [:]
        for line in lines.dropFirst() {
            guard let colon = line.firstIndex(of: ":") else { continue }
            let value = line[line.index(after: colon)...]
            headers[line[..<colon].lowercased()] = value.trimmingCharacters(in: .whitespaces)
        }
        let request = Request(path: String(lines[0].split(separator: " ")[1]), headers: headers)
        let answer = state.withLock { state in
            state.requests.append(request)
            return state.answer
        }
        let response = answer(request)

        var reply = "HTTP/1.1 \(response.status) Test\r\nConnection: close\r\n"
        if response.tellsLength { reply += "Content-Length: \(response.body.count)\r\n" }
        for (name, value) in response.headers { reply += "\(name): \(value)\r\n" }
        let body = response.body.prefix(response.dropsAfter ?? .max)
        let first = body.prefix(response.holdsAfter ?? .max)
        let rest = body.dropFirst(first.count)
        let sendRest: @Sendable () -> Void = {
            connection.send(content: rest, isComplete: true, completion: .contentProcessed { _ in connection.cancel() })
        }
        connection.send(content: Data("\(reply)\r\n".utf8) + first, completion: .contentProcessed { [state] _ in
            if response.holdsAfter == nil { sendRest() } else { state.withLock { $0.held.append(sendRest) } }
        })
    }
}
