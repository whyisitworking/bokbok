import Testing
@testable import Kit

struct OutputTests {
    @Test func `hears everything once, and holds still while paused`() async throws {
        let output = SourceOutput()
        output.setVolume(0)
        #expect(output.room == 24_000)
        output.write(Array(repeating: 1000, count: 12_000))
        #expect(output.room == 12_000 && output.heard == 0)
        do { try output.play() } catch { return }  // a Mac without any loudspeaker
        try await Task.sleep(for: .milliseconds(250))
        output.pause()
        let heard = output.heard
        #expect(heard > 0 && heard < 12_000)
        try await Task.sleep(for: .milliseconds(200))
        #expect(output.heard - heard < 1_500)  // what was on its way
        try output.play()
        try await Task.sleep(for: .seconds(1))
        #expect(output.heard == 12_000)  // all of it, though nothing follows
        output.flush()
        #expect(output.heard == 0 && output.room == 24_000)
        output.pause()
    }
}
