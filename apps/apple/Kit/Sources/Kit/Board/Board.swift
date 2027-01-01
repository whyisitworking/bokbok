#if DEBUG
import SwiftUI

/// A screen of the board, with the name that it has there.
public struct BoardScene {
    public var name: String
    /// Sets the fakes to what the board shows.
    var prepare: (Board) -> Void
    init(_ name: String, _ prepare: @escaping (Board) -> Void) { (self.name, self.prepare) = (name, prepare) }
}

/// The app with fakes, for looking at screens without models, sound or waiting. The app shows one with `-screen Name`.
public final class Board {
    let timing = FakeTiming()
    let library = FakeLibrary(), player = FakePlayer(), downloads = FakeDownloads(), sleep = FakeSleep()
    let previews = FakePreviews(), microphone = FakeMicrophone(seconds: 15), reader = FakeReader()
    let shelf: FakeShelf
    let preferences: FakePreferences
    public let parts: Parts
    public let shell = Shell()

    public static var scenes: [BoardScene] { pageScenes + voiceScenes + saveScenes + ownScenes + settingsScenes + smallScenes + macScenes }

    /// A page with `text`, or with the sample of the first start.
    init(text: String? = nil, voice: Voice = .standard, shelf: [Voice] = [], hasChatterbox: Bool = true) {
        self.shelf = FakeShelf(shelf)
        var choices = Choices()
        choices.voice = voice.key
        preferences = FakePreferences(choices)
        let engines = FakeEngines("", timing)
        let page = PageModel(
            library: library, shelf: self.shelf, preferences: preferences, player: player, sleep: sleep, downloads: downloads,
            engines: engines, reader: reader, timing: timing, sampleText: text ?? Words.sampleText)
        parts = Parts(
            library: library, shelf: self.shelf, preferences: preferences, player: player, sleep: sleep, downloads: downloads,
            previews: previews, microphone: microphone, page: page,
            own: OwnVoiceMaker(microphone: microphone, downloads: downloads, shelf: self.shelf, make: { _, _, _ in }),
            saver: Saver(player: player), hasChatterbox: hasChatterbox)
    }

    public static func show(_ name: String) -> Board? {
        guard let scene = scenes.first(where: { $0.name == name }) else { return nil }
        let board = Board(text: texts[name] ?? script, hasChatterbox: name != "NotSupported")
        scene.prepare(board)
        return board
    }
    /// Scenes that begin with another text than ``script``.
    static let texts = ["Main": Words.sampleText, "Preparing": Words.sampleText, "Playing": Words.sampleText, "Done": Words.sampleText]

    // The examples of the board.
    static let script = "Welcome back to the channel. Today we are fixing a bike that has not moved in ten years. First, let us see if the wheels still turn."
    static let alice =
        "Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do. Once or twice she had peeped into the book her sister was reading, but it had no pictures or conversations in it."
    static let chapters = [
        "Down the Rabbit-Hole", "The Pool of Tears", "A Caucus-Race and a Long Tale", "The Rabbit Sends in a Little Bill",
        "Advice from a Caterpillar", "Pig and Pepper",
    ]

    /// The voice is at the first place of `word`.
    func playing(_ word: String, phase: Phase = .playing, played: Double = 3, total: Double = 8) {
        let text = parts.page.state.value.text as NSString
        let place = text.range(of: word)
        let list = splitSentences(text as String)
        player.sentences.set(list)
        parts.page.state.change { $0.isEditing = false }
        player.state.change {
            $0.phase = phase
            $0.sentence = list.sentence(at: place.location)
            $0.word = place.location..<place.location + place.length
            $0.spokenUntil = place.location + place.length
            ($0.played, $0.total, $0.fraction) = (played, total, played / total)
        }
    }
    func openAlice() {
        let id = try! library.addBook("Alice in Wonderland", Self.chapters.map { BookChapter(title: $0, text: $0 + "\n\n" + Self.alice) })
        parts.page.open(id)
    }
}
#endif
