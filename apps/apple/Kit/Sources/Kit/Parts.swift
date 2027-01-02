import Foundation

/// Everything of the app, made once. Screens get this and nothing else.
public final class Parts {
    public let library: any Library
    public let shelf: any VoiceShelf
    public let preferences: any Preferences
    public let player: any SpeechPlayer
    public let sleep: any SleepTimer
    public let downloads: any Downloads
    public let previews: any Previews
    public let microphone: any Microphone
    public let page: PageModel
    public let own: OwnVoiceMaker
    public let saver: Saver
    /// Whether this device can run Chatterbox.
    public let hasChatterbox: Bool
    /// Only held, so that it lives as long as the app.
    var keys: MediaKeys?

    public init(
        library: any Library, shelf: any VoiceShelf, preferences: any Preferences, player: any SpeechPlayer,
        sleep: any SleepTimer, downloads: any Downloads, previews: any Previews, microphone: any Microphone,
        page: PageModel, own: OwnVoiceMaker, saver: Saver, hasChatterbox: Bool
    ) {
        (self.library, self.shelf, self.preferences, self.player) = (library, shelf, preferences, player)
        (self.sleep, self.downloads, self.previews, self.microphone) = (sleep, downloads, previews, microphone)
        (self.page, self.own, self.saver, self.hasChatterbox) = (page, own, saver, hasChatterbox)
    }

    /// Of the Info.plist of the app.
    public static var version: String { Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "" }
    /// Nil until there is one: see the key BokbokReportAddress in the Info.plist.
    public static var reportAddress: URL? {
        (Bundle.main.infoDictionary?["BokbokReportAddress"] as? String).flatMap { $0.isEmpty ? nil : URL(string: $0) }
    }
    public static let source = URL(string: "https://github.com/whyisitworking/bokbok")!
}
