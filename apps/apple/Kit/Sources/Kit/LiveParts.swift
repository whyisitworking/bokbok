import Foundation

extension Parts {
    /// The real app. Once per start.
    public static func live() -> Parts {
        let support = URL.applicationSupportDirectory.appending(path: "Bokbok")
        let timing = RealTiming(), engines = LibraryEngines()
        let preferences = StoredPreferences(.standard)
        let library = StoredLibrary(support.appending(path: "library")), shelf = StoredShelf(support.appending(path: "voices"))
        let player = StoredSpeechPlayer(
            engines: engines, output: SourceOutput(), rights: DeviceRights(), timing: timing,
            folder: URL.cachesDirectory.appending(path: "sound"))
        let sleep = SleepClock(player: player, timing: timing)
        let downloads = LibraryDownloads(source: BokbokSource(), connection: followConnection(), preferences: preferences)
        let page = PageModel(
            library: library, shelf: shelf, preferences: preferences, player: player, sleep: sleep, downloads: downloads,
            engines: engines, reader: AppFileReader(), timing: timing)
        let microphone = Recorder()
        let parts = Parts(
            library: library, shelf: shelf, preferences: preferences, player: player, sleep: sleep, downloads: downloads,
            previews: SoundPreviews(engines: engines, player: player), microphone: microphone, page: page,
            own: OwnVoiceMaker(microphone: microphone, downloads: downloads, shelf: shelf, make: makeOwnVoice(engines: engines)),
            saver: Saver(player: player), hasChatterbox: LibraryEngines.hasChatterbox)
        parts.keys = MediaKeys(player: player) { page.nowPlaying }
        return parts
    }
}

extension PageModel {
    /// On the lock screen: the title of the text or book, and its voice or chapter.
    var nowPlaying: NowPlaying {
        let page = state.value
        let line = page.item?.isBook == true ? Words.chapterLine((page.item?.chapter ?? 0) + 1, page.voice.label) : page.voice.title
        return NowPlaying(title: page.item?.title ?? Words.appName, line: line)
    }
}
