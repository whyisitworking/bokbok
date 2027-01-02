import Foundation
import Testing
@testable import Kit

struct OwnVoiceTests {
    private let timing = FakeTiming(), shelf = FakeShelf(), time = Date(timeIntervalSince1970: 0.077)

    @Test func `a short recording is not used`() async {
        let maker = OwnVoiceMaker(microphone: FakeMicrophone(seconds: 4), downloads: FakeDownloads(), shelf: shelf, make: { _, _, _ in })
        maker.start()
        maker.record()
        await timing.settle()
        #expect(maker.step.value == .read(.tooShort(seconds: 4)) && maker.recording == nil)
    }
    @Test func `with only Turbo there, no other Chatterbox is asked for`() {
        let maker = OwnVoiceMaker(
            microphone: FakeMicrophone(seconds: 15), downloads: FakeDownloads(ready: [.turbo]), shelf: shelf, make: { _, _, _ in })
        #expect(maker.missing == [.voiceMaker])
    }
    @Test func `waits for the downloads, makes the voice and forgets the recording`() async {
        let downloads = FakeDownloads(ready: [.chatterbox])
        var made: [String] = []
        let maker = OwnVoiceMaker(
            microphone: FakeMicrophone(seconds: 15), downloads: downloads, shelf: shelf,
            make: { _, name, file in made.append("\(name) \(file.lastPathComponent)") }, now: { [time] in time })
        #expect(maker.missing == [.voiceMaker])
        maker.start()
        maker.record()
        await timing.settle()
        #expect(maker.step.value == .listen(seconds: 15))
        maker.make(" Me ")
        await timing.settle()
        #expect(maker.step.value == .downloading(received: 0, total: 268_000_000, held: .voiceMaker) && made.isEmpty)
        downloads.set(.voiceMaker, .running(received: 5_000_000, total: 268_000_000))
        #expect(maker.step.value == .downloading(received: 5_000_000, total: 268_000_000, held: nil))
        downloads.set(.voiceMaker, .ready)
        await timing.settle()
        #expect(made == ["own-77 own-77.cbv"])
        let voice = Voice(.chatterbox, "own-77", "Me", file: "own-77.cbv")
        #expect(maker.step.value == .ready(voice) && shelf.voices.value == [voice] && maker.recording == nil)
    }
    @Test func `a useless recording can be made again`() async {
        let maker = OwnVoiceMaker(
            microphone: FakeMicrophone(seconds: 15), downloads: FakeDownloads(ready: [.chatterbox, .voiceMaker]), shelf: shelf,
            make: { _, _, _ in throw EngineFault.other })
        maker.start()
        maker.record()
        await timing.settle()
        maker.make("Me")
        await timing.settle()
        #expect(maker.step.value == .read(.noVoice))
    }
    @Test func `a page that goes by itself keeps what was recorded, and never a running recording`() async {
        let maker = OwnVoiceMaker(microphone: FakeMicrophone(seconds: 15), downloads: FakeDownloads(), shelf: shelf, make: { _, _, _ in })
        maker.start()
        maker.record()
        maker.pageGone()
        await timing.settle()
        #expect(maker.step.value == .start && maker.recording == nil)
        maker.start()
        maker.record()
        await timing.settle()
        maker.pageGone()
        #expect(maker.step.value == .listen(seconds: 15) && maker.recording != nil)
        maker.make("Me")
        maker.pageGone()
        #expect(maker.step.value != .start)
    }
    @Test func `leaving while the voice is made keeps nothing`() async {
        let timing = timing
        let maker = OwnVoiceMaker(
            microphone: FakeMicrophone(seconds: 15), downloads: FakeDownloads(ready: [.chatterbox, .voiceMaker]), shelf: shelf,
            make: { _, _, _ in await timing.sleep(5) })
        maker.start()
        maker.record()
        await timing.settle()
        maker.make("Me")
        await timing.settle()
        #expect(maker.step.value == .making(name: "Me"))
        maker.leave()
        await timing.pass(6)
        #expect(maker.step.value == .start && shelf.voices.value.isEmpty && maker.recording == nil)
    }
}
