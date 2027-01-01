import CBokbok
import Foundation
import Metal
import Testing
@testable import Bokbok

/// Whether the library can use the GPU here. The simulator has none with Metal 4.
private let hasGPU: Bool = {
    #if targetEnvironment(simulator)
    return false
    #else
    guard #available(iOS 26, macOS 26, *) else { return false }
    return MTLCreateSystemDefaultDevice()?.supportsFamily(.metal4) ?? false
    #endif
}()

/// At least 3 pieces.
private let threePieces = String(repeating: "One more sentence about the kitten and the moon. ", count: 30)

extension AllTests { @Suite struct AcceleratorTests {
    @Test func theDefaultIsTheCPU() async throws {
        let tts = try await BokbokTTS(files(of: .nano))
        #expect(tts.accelerator == .cpu && tts.acceleratorProblem == nil)
    }

    @Test(.enabled(if: hasGPU)) func theGPUSpeaks() async throws {
        let onCPU = try await pieces(BokbokTTS(files(of: .nano)).stream(sentence)).flatMap { $0 }
        let tts = try await BokbokTTS(files(of: .nano), accelerator: .gpu)
        #expect(tts.accelerator == .gpu && tts.acceleratorProblem == nil)
        let onGPU = try await pieces(tts.stream(sentence)).flatMap { $0 }
        #expect(tts.accelerator == .gpu && tts.acceleratorProblem == nil)
        try #require(onGPU.count == onCPU.count && !onGPU.isEmpty)
        #expect(onGPU.allSatisfy { $0.isFinite })
        #expect(onGPU != onCPU, "one can tell who spoke")
        let signal = onCPU.reduce(0) { $0 + Double($1 * $1) }
        let difference = zip(onCPU, onGPU).reduce(0) { $0 + pow(Double($1.0 - $1.1), 2) }
        #expect(10 * log10(signal / difference) > 20)
    }

    @Test(.enabled(if: !hasGPU)) func withoutAGPUItSaysSo() async throws {
        do {
            _ = try await BokbokTTS(files(of: .nano), accelerator: .gpu)
            Issue.record("it should not open")
        } catch BokbokError.acceleratorFailed(let why) {
            #expect(!why.isEmpty)
        }
        let tts = try await BokbokTTS(files(of: .nano), accelerator: .gpu, cpuFallback: true)
        #expect(tts.accelerator == .cpu && tts.acceleratorProblem != nil)
        #expect(try await !pieces(tts.stream(sentence)).isEmpty)
        #expect(tts.acceleratorProblem != nil)
        try await tts.use(.cpu)
        #expect(tts.acceleratorProblem == nil)
    }

    @Test(.enabled(if: !hasGPU)) func itStaysUsableWithoutAGPU() async throws {
        let tts = try await BokbokTTS(files(of: .nano))
        await #expect(throws: BokbokError.self) { try await tts.use(.gpu) }
        #expect(tts.acceleratorProblem != nil)
        await #expect(throws: BokbokError.self) { try await pieces(tts.stream(sentence)) }
        try await tts.use(.cpu)
        #expect(tts.acceleratorProblem == nil)
        #expect(try await !pieces(tts.stream(sentence)).isEmpty)
    }

    @Test(.enabled(if: hasGPU)) func changesInTheMiddleOfAText() async throws {
        let lengths = try await pieces(BokbokTTS(files(of: .nano)).stream(threePieces)).map(\.count)
        try #require(lengths.count >= 3)
        let tts = try await BokbokTTS(files(of: .nano))
        var (found, stream) = ([Int](), tts.stream(threePieces).makeAsyncIterator())
        while let piece = try await stream.next() {
            found.append(piece.samples.count)
            if found.count == 1 {
                try await tts.use(.gpu)
                #expect(tts.accelerator == .gpu)
            } else if found.count == 2 {
                #expect(tts.accelerator == .gpu)
                try await tts.use(.cpu)
                #expect(tts.accelerator == .cpu)
            }
        }
        #expect(found == lengths)
        #expect(tts.accelerator == .cpu && tts.acceleratorProblem == nil)
    }

    @Test func afterClosing() async throws {
        let tts = try await BokbokTTS(files(of: .nano))
        tts.close()
        await #expect(throws: BokbokError.closed) { try await tts.use(.cpu) }
    }

    @Test func theKindOfTheError() {
        #expect(files(of: .nano).error("no GPU", kind: BB_ERROR_ACCELERATOR) == .acceleratorFailed("no GPU"))
    }
} }
