import CryptoKit
import Foundation
import os
import Testing
@testable import KittenOxide

extension AllTests { @Suite struct ModelStoreTests {
    let shared = Fake("en_frontend.ktf", 200_000)
    let nano = [Fake("nano.ktw", 400_000), Fake("nano_en.ktv", 30_000)]
    let pico = [Fake("pico.ktw", 300_000), Fake("pico_en.ktv", 20_000)]
    let mini = [Fake("mini.ktw", 350_000), Fake("mini_en.ktv", 25_000)]
    let kokoro = [Fake("kokoro.ktw", 360_000), Fake("kokoro_en.ktv", 60_000)]
    let folder = Folder()

    // MARK: Downloading

    @Test func downloadsAndVerifies() async throws {
        let (store, server) = (makeStore(), try await serve())
        #expect(!store.isDownloaded(.pico))
        #expect(store.downloadSize(.pico) == 520_000)
        let log = ProgressLog()
        let files = try await store.download(.pico, from: server.url, progress: log.add)
        #expect(files.url.path == folder.url.appendingPathComponent("r1/pico").path)
        #expect(Set(server.requests.map(\.path)) == [
            "/models/pico.ktw", "/models/pico_en.ktv", "/models/en_frontend.ktf",
        ])
        try expectWhole(pico + [shared])
        #expect(folder.names("r1") == ["en_frontend.ktf", "pico.ktw", "pico_en.ktv"])
        #expect(store.isDownloaded(.pico))
        for model in KittenModel.allCases where model != .pico { #expect(!store.isDownloaded(model)) }
        #expect(log.all.first == DownloadProgress(received: 0, total: 520_000))
        #expect(log.all.last?.fraction == 1)
        #expect(log.neverFalls)
        #expect(try folder.url.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup == true)

        let again = ProgressLog()
        #expect(try await store.download(.pico, from: server.url, progress: again.add) == files)
        #expect(server.requests.count == 3)
        #expect(again.all.map(\.fraction) == [1])
    }

    @Test func resumes() async throws {
        let (store, server) = (makeStore(), try await serve())
        let half = 150_000
        server.answer { [answer] request in
            var response = answer(request)
            if request.name == "pico.ktw" { response.dropsAfter = half }
            return response
        }
        await expectDownloadError { try await store.download(.pico, from: server.url) }
        // The system may drop the last bytes before a lost connection.
        let kept = try #require(folder.size("r1/pico.ktw.part"))
        #expect(kept > 0 && kept <= half)

        server.answer(answer)
        let (before, log) = (server.requests.count, ProgressLog())
        let onDisk = folder.names("r1").reduce(0) { $0 + folder.size("r1/\($1)")! }
        _ = try await store.download(.pico, from: server.url, progress: log.add)
        #expect(server.requests.dropFirst(before).first { $0.name == "pico.ktw" }?.range == "bytes=\(kept)-")
        #expect(log.all.first?.received == Int64(onDisk))
        #expect(log.neverFalls)
        try expectWhole(pico + [shared])
    }

    @Test func serverIgnoresRange() async throws {
        let store = makeStore()
        let server = try await serve { [files] in Response(body: files[$0.name]!) }
        try folder.write(pico[0].data.prefix(100_000), "r1/pico.ktw.part")
        _ = try await store.download(.pico, from: server.url)
        #expect(server.requests.contains { $0.range == "bytes=100000-" })
        try expectWhole(pico + [shared])
    }

    @Test func rangeNotSatisfiable() async throws {
        let store = makeStore()
        let server = try await serve { [answer] in $0.range == nil ? answer($0) : Response(status: 416) }
        try folder.write(pico[0].data.prefix(100_000), "r1/pico.ktw.part")
        _ = try await store.download(.pico, from: server.url)
        #expect(server.requests.filter { $0.name == "pico.ktw" }.map(\.range) == ["bytes=100000-", nil])
        try expectWhole(pico + [shared])
    }

    @Test func alwaysNotSatisfiable() async throws {
        let store = makeStore()
        let server = try await serve { _ in Response(status: 416) }
        try folder.write(pico[0].data.prefix(100_000), "r1/pico.ktw.part")
        await expectDownloadError("416") { try await store.download(.pico, from: server.url) }
        #expect(server.requests.count <= 2)
    }

    @Test func wrongPartOfTheFile() async throws {
        let store = makeStore()
        let server = try await serve { [files] request in
            let all = files[request.name]!
            guard let offset = request.offset else { return Response(body: all) }
            return Response(
                status: 206, headers: ["Content-Range": "bytes 0-\(all.count - offset - 1)/\(all.count)"],
                body: all.dropLast(offset))
        }
        try folder.write(pico[0].data.prefix(100_000), "r1/pico.ktw.part")
        await expectDownloadError { try await store.download(.pico, from: server.url) }
        #expect(folder.size("r1/pico.ktw.part") == 100_000)
    }

    @Test func wrongHash() async throws {
        let store = makeStore()
        let server = try await serve { [answer] request in
            var response = answer(request)
            if request.name == "pico.ktw" { response.body = Data(count: response.body.count) }
            return response
        }
        await expectDownloadError("pico.ktw") { try await store.download(.pico, from: server.url) }
        #expect(!folder.names("r1").contains { $0.hasPrefix("pico.ktw") })
        #expect(!store.isDownloaded(.pico))
    }

    @Test func loginPage() async throws {
        let page = Data("<html><body>Welcome to our Wi-Fi</body></html>".utf8)
        for tellsLength in [true, false] {
            let store = makeStore()
            let server = try await serve { _ in
                Response(headers: ["Content-Type": "text/html"], body: page, tellsLength: tellsLength)
            }
            try folder.write(pico[0].data.prefix(100_000), "r1/pico.ktw.part")
            await expectDownloadError { try await store.download(.pico, from: server.url) }
            #expect(!store.isDownloaded(.pico))
            // What was there before is still good.
            #expect(folder.names("r1") == ["pico.ktw.part"])
            #expect(folder.size("r1/pico.ktw.part") == 100_000)
        }
    }

    /// A page that does not even say that it is one, or how long it is.
    @Test func bodyOfAnotherLength() async throws {
        for size in [1000, 5_000_000] {
            let store = makeStore()
            let server = try await serve { _ in Response(body: Data(count: size), tellsLength: false) }
            await expectDownloadError { try await store.download(.pico, from: server.url) }
            #expect(folder.names("r1") == [])
        }
    }

    @Test func httpError() async throws {
        let store = makeStore()
        for status in [404, 503] {
            let server = try await serve { _ in Response(status: status, body: Data("Sorry".utf8)) }
            await expectDownloadError("\(status)") { try await store.download(.pico, from: server.url) }
            #expect(folder.names("r1").allSatisfy { folder.size("r1/\($0)") == 0 })
        }
    }

    @Test func noServer() async throws {
        let store = makeStore()
        let url = try await serve().url
        await expectDownloadError { try await store.download(.pico, from: url) }
        await expectDownloadError("http") { try await store.download(.pico, from: folder.url) }
    }

    @Test func killedHalfway() async throws {
        let (store, server) = (makeStore(), try await serve())
        try folder.write(shared.data, "r1/en_frontend.ktf")
        try folder.write(pico[0].data.prefix(100_000), "r1/pico.ktw.part")
        #expect(!store.isDownloaded(.pico))
        let log = ProgressLog()
        _ = try await store.download(.pico, from: server.url, progress: log.add)
        #expect(server.requests.count == 2)
        #expect(Set(server.requests.map { "\($0.name) \($0.range ?? "")" })
            == ["pico.ktw bytes=100000-", "pico_en.ktv "])
        #expect(log.all.first?.received == 300_000)
        try expectWhole(pico + [shared])
    }

    @Test func partialAlreadyComplete() async throws {
        let (store, server) = (makeStore(), try await serve())
        try folder.write(shared.data, "r1/en_frontend.ktf")
        try folder.write(pico[1].data, "r1/pico_en.ktv")
        try folder.write(pico[0].data, "r1/pico.ktw.part")
        _ = try await store.download(.pico, from: server.url)
        #expect(server.requests.isEmpty)
        try expectWhole(pico + [shared])
    }

    @Test func partialTooLong() async throws {
        let (store, server) = (makeStore(), try await serve())
        try folder.write(pico[0].data + Data(count: 1), "r1/pico.ktw.part")
        let log = ProgressLog()
        _ = try await store.download(.pico, from: server.url, progress: log.add)
        #expect(server.requests.map(\.range) == [nil, nil, nil])
        #expect(log.all.first?.received == 0)
        try expectWhole(pico + [shared])
    }

    /// As on a full disk: the system refuses to make a file longer than the limit.
    @Test func writeFailsHalfway() async throws {
        let (store, server) = (makeStore(), try await serve())
        var limit = rlimit()
        #expect(getrlimit(RLIMIT_FSIZE, &limit) == 0)
        let before = limit
        let handler = signal(SIGXFSZ, SIG_IGN)
        limit.rlim_cur = 250_000
        #expect(setrlimit(RLIMIT_FSIZE, &limit) == 0)
        await expectDownloadError { try await store.download(.pico, from: server.url) }
        limit = before
        #expect(setrlimit(RLIMIT_FSIZE, &limit) == 0)
        signal(SIGXFSZ, handler)

        // What was written is good.
        let written = try #require(folder.size("r1/pico.ktw.part"))
        #expect(written > 0 && written <= 250_000)
        _ = try await store.download(.pico, from: server.url)
        #expect(server.requests[1].range == "bytes=\(written)-")
        try expectWhole(pico + [shared])
    }

    /// An engine may have the old file open, so it is replaced and not written to.
    @Test func replacesAFileOfTheWrongSize() async throws {
        let (store, server) = (makeStore(), try await serve())
        try folder.write(Data(count: 10), "r1/pico.ktw")
        let open = try FileHandle(forReadingFrom: folder.url.appendingPathComponent("r1/pico.ktw"))
        #expect(!store.isDownloaded(.pico))
        _ = try await store.download(.pico, from: server.url)
        #expect(try open.readToEnd() == Data(count: 10))
        try expectWhole(pico + [shared])
    }

    @Test func noSpace() async throws {
        let store = makeStore(freeSpace: { _ in 1024 })
        let server = try await serve()
        await expectDownloadError("space") { try await store.download(.pico, from: server.url) }
        #expect(server.requests.isEmpty)
    }

    /// Hugging Face does the same, to another host.
    @Test func followsRedirects() async throws {
        let store = makeStore()
        let server = try await serve { [answer] request in
            request.path.hasPrefix("/cdn/")
                ? answer(request) : Response(status: 302, headers: ["Location": "/cdn/\(request.name)"])
        }
        try folder.write(pico[0].data.prefix(100_000), "r1/pico.ktw.part")
        _ = try await store.download(.pico, from: server.url)
        #expect(server.requests.contains { $0.path == "/cdn/pico.ktw" && $0.range == "bytes=100000-" })
        try expectWhole(pico + [shared])
    }

    // MARK: Several calls

    @Test func cancelKeepsPartial() async throws {
        let (store, server) = (makeStore(), try await serve(holdAfter: 100_000))
        let log = ProgressLog()
        let call = Task { try await store.download(.pico, from: server.url, progress: log.add) }
        try await wait { (log.all.last?.received ?? 0) == 100_000 }
        call.cancel()
        await #expect(throws: CancellationError.self) { try await call.value }

        // At once, while the first may still be closing its file.
        server.answer(answer)
        _ = try await store.download(.pico, from: server.url)
        let requests = server.requests
        #expect(requests.count == 4)
        #expect(requests[1].name == requests[0].name && requests[1].range == "bytes=100000-")
        try expectWhole(pico + [shared])
    }

    /// The file is large, and empty on the disk, so that checking it takes long enough to be caught at it.
    @Test func cancelledWhileChecking() async throws {
        let size = 1 << 30
        var expected = SHA256()
        let block = Data(count: 1 << 20)
        let whole = ContinuousClock().measure { for _ in 0..<(size >> 20) { expected.update(data: block) } }
        let sum = expected.finalize().map { String(format: "%02x", $0) }.joined()
        let store = ModelStore(
            root: folder.url, revision: "r1",
            files: [.pico: [ModelFile(name: "pico.ktw", size: Int64(size), sha256: sum)]], freeSpace: { _ in .max })
        let server = try await serve()
        try folder.write(Data(), "r1/pico.ktw.part")
        let partial = folder.url.appendingPathComponent("r1/pico.ktw.part").path
        #expect(truncate(partial, off_t(size)) == 0)

        let call = Task { try await store.download(.pico, from: server.url) }
        // Nothing is missing, so only the check opens it.
        try await wait { isOpen(partial) }
        let cancelled = ContinuousClock.now
        call.cancel()
        await #expect(throws: CancellationError.self) { try await call.value }
        try await wait { !isOpen(partial) }
        #expect(ContinuousClock.now - cancelled < whole / 2, "it went on to the end")
        #expect(folder.names("r1") == ["pico.ktw.part"])

        _ = try await store.download(.pico, from: server.url)
        #expect(folder.names("r1") == ["pico.ktw"])
        #expect(server.requests.isEmpty)
    }

    @Test func cancelledBeforeItBegins() async throws {
        let (store, server) = (makeStore(), try await serve())
        let call = Task {
            while !Task.isCancelled { await Task.yield() }
            return try await store.download(.pico, from: server.url)
        }
        call.cancel()
        await #expect(throws: CancellationError.self) { try await call.value }
        #expect(server.requests.isEmpty)
    }

    @Test func twoCallsOneDownload() async throws {
        let (store, server) = (makeStore(), try await serve(holdAfter: 10_000))
        let logs = [ProgressLog(), ProgressLog()]
        let calls = logs.map { log in Task { try await store.download(.pico, from: server.url, progress: log.add) } }
        try await wait { store.callers(of: "pico.ktw") == 2 && server.held == 1 }
        server.answer(answer)
        server.release()
        for call in calls { _ = try await call.value }
        #expect(server.requests.map(\.name).sorted() == ["en_frontend.ktf", "pico.ktw", "pico_en.ktv"])
        #expect(logs.allSatisfy { $0.neverFalls && $0.all.last?.fraction == 1 })
        try expectWhole(pico + [shared])
    }

    @Test func oneOfTwoCallersLeaves() async throws {
        let (store, server) = (makeStore(), try await serve(holdAfter: 10_000))
        let logs = [ProgressLog(), ProgressLog()]
        let calls = logs.map { log in Task { try await store.download(.pico, from: server.url, progress: log.add) } }
        try await wait { store.callers(of: "pico.ktw") == 2 && server.held == 1 }
        calls[0].cancel()
        // Although the server says nothing.
        await #expect(throws: CancellationError.self) { try await calls[0].value }
        server.answer(answer)
        server.release()
        _ = try await calls[1].value
        #expect(server.requests.count == 3)
        try expectWhole(pico + [shared])
    }

    @Test func allModelsOneSharedFile() async throws {
        let store = makeStore()
        let server = try await serve { [answer] request in
            var response = answer(request)
            if request.name == "en_frontend.ktf" { response.holdsAfter = 10_000 }
            return response
        }
        let calls = KittenModel.allCases.map { model in Task { try await store.download(model, from: server.url) } }
        try await wait { store.callers(of: "en_frontend.ktf") == 4 && server.held == 1 }
        server.release()
        for call in calls { _ = try await call.value }
        #expect(server.requests.filter { $0.name == "en_frontend.ktf" }.count == 1)
        try expectWhole(all + [shared])
    }

    /// Many callers of all models come and go while the models are deleted: nobody waits forever, and what is there is
    /// whole.
    @Test(.timeLimit(.minutes(5))) func callersComeAndGo() async throws {
        let (store, server) = (makeStore(), try await serve())
        for round in 0..<150 {
            // The same in every run, as far as chance goes. What the threads make of it is another matter.
            var random = SeededNumbers(seed: UInt64(round))
            let pauses = (0...5).map { _ in Duration.microseconds(Int.random(in: 0...12_000, using: &random)) }
            let deleted = KittenModel.allCases.randomElement(using: &random)!
            await withTaskGroup(of: Void.self) { group in
                for caller in 0..<8 {
                    group.addTask {
                        let call = Task {
                            try await store.download(KittenModel.allCases[caller % 4], from: server.url)
                        }
                        if caller < 5 {
                            try? await Task.sleep(for: pauses[caller])
                            call.cancel()
                        }
                        do {
                            _ = try await call.value
                        } catch {
                            #expect(error is CancellationError, "\(error)")
                        }
                    }
                }
                group.addTask {
                    try? await Task.sleep(for: pauses[5])
                    await #expect(throws: Never.self) { try await store.deleteDownload(deleted) }
                }
            }
            try expectWhole((all + [shared]).filter { folder.names("r1").contains($0.name) })
            for model in KittenModel.allCases { try await store.deleteDownload(model) }
            #expect(folder.names("r1") == [])
        }
        for model in KittenModel.allCases { _ = try await store.download(model, from: server.url) }
        try expectWhole(all + [shared])
    }

    // MARK: Several models, two revisions

    @Test func sharedFile() async throws {
        let (store, server) = (makeStore(), try await serve())
        _ = try await store.download(.nano, from: server.url)
        _ = try await store.download(.pico, from: server.url)
        #expect(server.requests.filter { $0.name == "en_frontend.ktf" }.count == 1)
        try await store.deleteDownload(.nano)
        #expect(!store.isDownloaded(.nano))
        #expect(store.isDownloaded(.pico))
        #expect(folder.names("r1") == ["en_frontend.ktf", "pico.ktw", "pico_en.ktv"])
        try await store.deleteDownload(.pico)
        #expect(folder.names("r1") == [])
        try await store.deleteDownload(.pico)
    }

    /// Whichever goes first, the shared file goes with the last.
    @Test func sharedFileOfFourModels() async throws {
        let own = [KittenModel.nano: nano, .pico: pico, .mini: mini, .kokoro: kokoro]
        for order in [KittenModel.allCases, KittenModel.allCases.reversed(), [.mini, .nano, .kokoro, .pico]] {
            let (store, server) = (makeStore(), try await serve())
            for model in order { _ = try await store.download(model, from: server.url) }
            #expect(server.requests.count == 9)
            for (index, model) in order.enumerated() {
                try await store.deleteDownload(model)
                let left = order[(index + 1)...]
                #expect(KittenModel.allCases.filter(store.isDownloaded) == KittenModel.allCases.filter(left.contains))
                let files = left.flatMap { own[$0]! } + (left.isEmpty ? [] : [shared])
                #expect(folder.names("r1") == files.map(\.name).sorted())
            }
        }
    }

    /// Two are there, one is on its way, and the fourth was never wanted.
    @Test func sharedFileStaysForADownloadAmongFour() async throws {
        let (store, server) = (makeStore(), try await serve())
        for model in [KittenModel.nano, .mini] { _ = try await store.download(model, from: server.url) }
        server.answer { [answer] request in
            var response = answer(request)
            response.holdsAfter = 10_000
            return response
        }
        let call = Task { try await store.download(.kokoro, from: server.url) }
        try await wait { server.held == 1 }
        try await store.deleteDownload(.nano)
        try await store.deleteDownload(.mini)
        #expect(folder.names("r1").contains("en_frontend.ktf"))
        server.answer(answer)
        server.release()
        _ = try await call.value
        #expect(server.requests.filter { $0.name == "en_frontend.ktf" }.count == 1)
        try expectWhole(kokoro + [shared])
        try await store.deleteDownload(.kokoro)
        #expect(folder.names("r1") == [])
    }

    /// Its size is right, so only the hash tells. The other model keeps the file, but not if that is of no use.
    @Test func deletingRepairsTheSharedFile() async throws {
        let (store, server) = (makeStore(), try await serve())
        for model in [KittenModel.nano, .pico] { _ = try await store.download(model, from: server.url) }
        try folder.write(Data(count: shared.data.count), "r1/en_frontend.ktf")
        // An engine that has it open goes on with it.
        let open = try FileHandle(forReadingFrom: folder.url.appendingPathComponent("r1/en_frontend.ktf"))
        try await store.deleteDownload(.nano)
        #expect(folder.names("r1") == ["pico.ktw", "pico_en.ktv"])
        #expect(!store.isDownloaded(.pico))
        #expect(try open.readToEnd() == Data(count: shared.data.count))

        let before = server.requests.count
        _ = try await store.download(.pico, from: server.url)
        #expect(server.requests.dropFirst(before).map(\.name) == ["en_frontend.ktf"])
        try expectWhole(pico + [shared])
    }

    /// The app can end at any moment. Once the model has gone, nobody would ask to delete the damaged file.
    @Test func damagedSharedFileGoesFirst() async throws {
        let (store, server) = (makeStore(), try await serve())
        for model in [KittenModel.nano, .pico] { _ = try await store.download(model, from: server.url) }
        try folder.write(Data(count: shared.data.count), "r1/en_frontend.ktf")
        let path = folder.url.appendingPathComponent("r1/nano.ktw").path
        try FileManager.default.setAttributes([.immutable: true], ofItemAtPath: path)
        defer { try? FileManager.default.setAttributes([.immutable: false], ofItemAtPath: path) }
        await #expect(throws: KittenError.self) { try await store.deleteDownload(.nano) }
        #expect(folder.names("r1").contains("nano.ktw"))
        #expect(!folder.names("r1").contains("en_frontend.ktf"))
    }

    /// The storage may be faulty there. A new file gets another place.
    @Test func sharedFileCannotBeRead() async throws {
        let (store, server) = (makeStore(), try await serve())
        for model in [KittenModel.nano, .pico] { _ = try await store.download(model, from: server.url) }
        try #require(chmod(folder.url.appendingPathComponent("r1/en_frontend.ktf").path, 0) == 0)
        try await store.deleteDownload(.nano)
        #expect(folder.names("r1") == ["pico.ktw", "pico_en.ktv"])
        #expect(!store.isDownloaded(.pico))
        _ = try await store.download(.pico, from: server.url)
        #expect(store.isDownloaded(.pico))
    }

    /// The download has found the shared file there, and is on its way with the others when that goes.
    @Test func sharedFileGoesDuringADownload() async throws {
        let (store, server) = (makeStore(), try await serve())
        _ = try await store.download(.nano, from: server.url)
        try folder.write(Data(count: shared.data.count), "r1/en_frontend.ktf")
        server.answer { [answer] request in
            var response = answer(request)
            response.holdsAfter = 10_000
            return response
        }
        let log = ProgressLog()
        let call = Task { try await store.download(.pico, from: server.url, progress: log.add) }
        try await wait { server.held == 1 }
        try await store.deleteDownload(.nano)
        #expect(!folder.names("r1").contains("en_frontend.ktf"))
        server.answer(answer)
        server.release()
        _ = try await call.value
        #expect(log.all.last?.fraction == 1)
        try expectWhole(pico + [shared])
    }

    #if os(iOS) && !targetEnvironment(simulator)
    /// So that an app can open them while the iPhone is locked, even if it protects its other files more strictly. The
    /// simulator protects nothing, and says so, so this needs an iPhone.
    @Test func protection() async throws {
        let (store, server) = (makeStore(), try await serve())
        try FileManager.default.createDirectory(at: folder.url, withIntermediateDirectories: true)
        try FileManager.default.setAttributes(
            [.protectionKey: FileProtectionType.complete], ofItemAtPath: folder.url.path)
        _ = try await store.download(.pico, from: server.url)
        for name in folder.names("r1") {
            let file = folder.url.appendingPathComponent("r1/\(name)")
            let protection = try FileManager.default.attributesOfItem(atPath: file.path)[.protectionKey]
            #expect(protection as? FileProtectionType == .completeUntilFirstUserAuthentication, "\(name)")
        }
    }
    #endif

    @Test func deleteEndsTheDownload() async throws {
        let (store, server) = (makeStore(), try await serve(holdAfter: 10_000))
        let log = ProgressLog()
        let call = Task { try await store.download(.pico, from: server.url, progress: log.add) }
        try await wait { (log.all.last?.received ?? 0) == 10_000 }
        try await store.deleteDownload(.pico)
        #expect(folder.names("r1") == [])
        await #expect(throws: CancellationError.self) { try await call.value }
        server.release()
        try await Task.sleep(for: .milliseconds(50))
        #expect(folder.names("r1") == [])
    }

    /// An app may delete damaged files in a task that is being cancelled.
    @Test func deleteIgnoresCancellation() async throws {
        let (store, server) = (makeStore(), try await serve())
        _ = try await store.download(.pico, from: server.url)
        let call = Task {
            while !Task.isCancelled { await Task.yield() }
            try await store.deleteDownload(.pico)
        }
        call.cancel()
        try await call.value
        #expect(folder.names("r1") == [])
    }

    /// The other model needs the shared file, although it is not complete yet.
    @Test func deleteWhileTheOtherModelDownloads() async throws {
        let (store, server) = (makeStore(), try await serve())
        _ = try await store.download(.nano, from: server.url)
        server.answer { [answer] request in
            var response = answer(request)
            response.holdsAfter = 10_000
            return response
        }
        let call = Task { try await store.download(.pico, from: server.url) }
        try await wait { server.held == 1 }
        try await store.deleteDownload(.nano)
        server.answer(answer)
        server.release()
        _ = try await call.value
        #expect(server.requests.filter { $0.name == "en_frontend.ktf" }.count == 1)
        try expectWhole(pico + [shared])
    }

    @Test func newRevision() async throws {
        let old = makeStore()
        let server = try await serve()
        _ = try await old.download(.nano, from: server.url)
        _ = try await old.download(.pico, from: server.url)

        // The same size, so that only the hash tells.
        let changed = Fake("nano.ktw", 400_000, seed: 1)
        let new = makeStore(revision: "r2", files: [.nano: [changed, nano[1], shared], .pico: pico + [shared]])
        server.answer { request in
            request.name == "nano.ktw" ? .file(changed.data, for: request) : Response(status: 500)
        }
        #expect(!new.isDownloaded(.nano))
        let (before, log) = (server.requests.count, ProgressLog())
        _ = try await new.download(.nano, from: server.url, progress: log.add)
        #expect(server.requests.dropFirst(before).map(\.name) == ["nano.ktw"])
        #expect(log.all.first?.received == 230_000)
        try expectWhole([changed, nano[1], shared], in: "r2")
        #expect(folder.names("r1") == ["en_frontend.ktf", "pico.ktw", "pico_en.ktv"])

        // Nothing of pico has changed.
        _ = try await new.download(.pico, from: server.url)
        #expect(server.requests.count == before + 1)
        try expectWhole(pico, in: "r2")
        #expect(folder.names("") == ["r2"])
    }

    @Test func deleteTakesOldRevisionsToo() async throws {
        let server = try await serve()
        _ = try await makeStore().download(.pico, from: server.url)
        try await makeStore(revision: "r2").deleteDownload(.pico)
        #expect(folder.names("") == [])
    }

    @Test func deletingFails() async throws {
        let (store, server) = (makeStore(), try await serve())
        _ = try await store.download(.pico, from: server.url)
        let path = folder.url.appendingPathComponent("r1").path
        try #require(chmod(path, 0o500) == 0)
        defer { chmod(path, 0o700) }
        await #expect {
            try await store.deleteDownload(.pico)
        } throws: { error in
            guard case .storage(let message)? = error as? KittenError else { return false }
            return message.contains("pico")
        }
    }

    // MARK: The public side

    /// Mac apps without a sandbox share the folder that this is in.
    @Test func eachAppHasAFolder() {
        var folder = URL.applicationSupportDirectory
        #if os(macOS)
        #expect(ModelStore.folderOfTheApp(identifier: "com.example.app", process: "App").lastPathComponent
            == "com.example.app")
        folder.appendPathComponent(Bundle.main.bundleIdentifier ?? ProcessInfo.processInfo.processName)
        #endif
        #expect(ModelStore.standard.root.path == folder.appendingPathComponent("kitten-oxide").path)
    }

    @Test func theReleasedFiles() throws {
        #expect(KittenModel.nano.downloadSize == 95_324_080)
        #expect(KittenModel.pico.downloadSize == 55_120_656)
        #expect(KittenModel.mini.downloadSize == 355_001_888)
        #expect(KittenModel.kokoro.downloadSize == 363_938_320)
        #expect(
            KittenModel.defaultSource.absoluteString
                == "https://huggingface.co/gareeeb/kitten-oxide/resolve/8cb18b33b15fb17d4943ba6b1e1ab46e2100ef07/tts/")
        // The models that the other tests use are those of the release.
        let models = KittenOxideTests.pico().url.deletingLastPathComponent()
        for file in ModelStore.standard.files.values.joined() {
            let data = try Data(contentsOf: models.appendingPathComponent(file.name), options: .alwaysMapped)
            #expect(Int64(data.count) == file.size)
            #expect(hash(data) == file.sha256)
        }
    }

    @Test func bundled() throws {
        for name in ["pico.ktw", "pico_en.ktv", "en_frontend.ktf"] {
            try folder.write(Data(count: 1), "App.bundle/\(name)")
        }
        let url = folder.url.appendingPathComponent("App.bundle")
        let bundle = try #require(Bundle(url: url))
        #expect(try KittenModel.pico.bundled(in: bundle).url.resolvingSymlinksInPath()
            == url.appendingPathComponent("pico").resolvingSymlinksInPath())
        try FileManager.default.removeItem(at: url.appendingPathComponent("pico_en.ktv"))
        #expect(throws: KittenError.modelMissing(file: "pico_en.ktv")) { try KittenModel.pico.bundled(in: bundle) }
    }

    // MARK: Helpers

    typealias Response = TestServer.Response

    private var files: [String: Data] {
        Dictionary(uniqueKeysWithValues: (all + [shared]).map { ($0.name, $0.data) })
    }

    /// Without the shared one.
    private var all: [Fake] { nano + pico + mini + kokoro }

    /// What a good server says.
    private var answer: @Sendable (TestServer.Request) -> Response {
        { [files] request in files[request.name].map { .file($0, for: request) } ?? Response(status: 404) }
    }

    private func serve(_ other: (@Sendable (TestServer.Request) -> Response)? = nil) async throws -> TestServer {
        try await TestServer(answer: other ?? answer)
    }

    private func serve(holdAfter count: Int) async throws -> TestServer {
        try await serve { [answer] request in
            var response = answer(request)
            response.holdsAfter = count
            return response
        }
    }

    private func makeStore(
        revision: String = "r1", files: [KittenModel: [Fake]]? = nil,
        freeSpace: @escaping @Sendable (URL) -> Int64? = { _ in .max }
    ) -> ModelStore {
        ModelStore(
            root: folder.url, revision: revision,
            files: (files ?? [
                .nano: nano + [shared], .pico: pico + [shared], .mini: mini + [shared], .kokoro: kokoro + [shared],
            ]).mapValues { $0.map(\.file) },
            freeSpace: freeSpace)
    }

    private func expectWhole(_ files: [Fake], in revision: String = "r1") throws {
        for file in files {
            let data = try Data(contentsOf: folder.url.appendingPathComponent("\(revision)/\(file.name)"))
            #expect(data == file.data, "\(file.name)")
        }
    }

    private func expectDownloadError(_ part: String = "", _ body: () async throws -> KittenModelFiles) async {
        do {
            _ = try await body()
            Issue.record("no error")
        } catch KittenError.download(let message) {
            #expect(part.isEmpty || message.contains(part), "\(message)")
        } catch {
            Issue.record(error)
        }
    }
} }

private func hash(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }

/// Whether this process has the file open.
private func isOpen(_ path: String) -> Bool {
    var file = stat()
    guard stat(path, &file) == 0 else { return false }
    // New descriptors get the lowest free number.
    return (Int32(0)..<1024).contains { descriptor in
        var other = stat()
        return fstat(descriptor, &other) == 0 && other.st_ino == file.st_ino && other.st_dev == file.st_dev
    }
}

/// SplitMix64.
private struct SeededNumbers: RandomNumberGenerator {
    private var state: UInt64
    init(seed: UInt64) { state = seed }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

/// A small file in the place of one of a model.
struct Fake: Sendable {
    let name: String
    let data: Data

    init(_ name: String, _ size: Int, seed: UInt64 = 0) {
        self.name = name
        var state = name.utf8.reduce(seed) { $0 &* 31 &+ UInt64($1) }
        data = Data((0..<size).map { _ in
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return UInt8(truncatingIfNeeded: state >> 56)
        })
    }

    var file: ModelFile { ModelFile(name: name, size: Int64(data.count), sha256: hash(data)) }
}

/// A temporary folder that goes away with the test.
final class Folder: Sendable {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("KittenOxideTests-\(UUID().uuidString)")

    deinit { try? FileManager.default.removeItem(at: url) }

    func write(_ data: Data, _ path: String) throws {
        let file = url.appendingPathComponent(path)
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: file)
    }

    func names(_ path: String) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: url.appendingPathComponent(path).path)) ?? []).sorted()
    }

    func size(_ path: String) -> Int? {
        (try? Data(contentsOf: url.appendingPathComponent(path)))?.count
    }
}

private final class ProgressLog: Sendable {
    private let state = OSAllocatedUnfairLock(initialState: [DownloadProgress]())

    @Sendable func add(_ progress: DownloadProgress) { state.withLock { $0.append(progress) } }

    var all: [DownloadProgress] { state.withLock { $0 } }
    var neverFalls: Bool { zip(all, all.dropFirst()).allSatisfy { $0.received <= $1.received } }
}
