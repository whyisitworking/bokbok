import Foundation

/// What the page shows and does. Everything has taken effect when a call returns, but for `openFile` and the two `delete`.
public final class PageModel {
    /// Only this class changes it, and the board.
    public let state: Live<PageState>

    private let library: any Library
    private let shelf: any VoiceShelf
    private let preferences: any Preferences
    private let player: any SpeechPlayer
    private let sleep: any SleepTimer
    private let downloads: any Downloads
    private let engines: any Engines
    private let reader: any FileReader
    private let timing: any Timing

    /// The text as the library has it, and as the player was opened with it.
    private var stored = ""
    private var playerText = ""
    /// The book and chapter that the player has: only for these a place is written.
    private var placed: (id: ItemID, chapter: Int)?
    /// The pencil was tapped: Play then starts at the cursor.
    private var edited = false
    private var typing: Later?
    private var placing: Later?
    /// The newest file that is being read, or was.
    private var reading: Task<Void, Never>?
    private var isPlaceDue = false
    private var previous: ItemID?
    private var offered: [Download: Voice] = [:]
    /// Closed by the person, but perhaps not yet gone from the states.
    private var dismissed: Set<Download> = []

    public init(
        library: any Library, shelf: any VoiceShelf, preferences: any Preferences, player: any SpeechPlayer,
        sleep: any SleepTimer, downloads: any Downloads, engines: any Engines, reader: any FileReader, timing: any Timing,
        sampleText: String = Words.sampleText
    ) {
        (self.library, self.shelf, self.preferences, self.player) = (library, shelf, preferences, player)
        (self.sleep, self.downloads, self.engines, self.reader, self.timing) = (sleep, downloads, engines, reader, timing)
        var first = PageState()
        first.voice = findVoice(preferences.choices.value.voice, shelf: shelf.voices.value)
        first.speed = preferences.choices.value.speed
        state = Live(first)
        start(sampleText)
        watchPlayer()
        watchDownloads()
        watchShelf()
    }

    public func newText() {
        guard !isLocked, leave() else { return }
        let old = keptItem
        emptyPage()
        if let old {
            previous = old
            state.change { $0.notice = .lastTextInRecent }
        }
    }

    /// With every change in the text view. `cursor` is a place in the text.
    public func typed(_ text: String, cursor: Int) {
        guard !isLocked, !isBook else { return }
        let old = state.value.text
        if text == old {
            state.change { $0.cursor = cursor }
            return
        }
        if replaces(old, with: text) {
            save()
            stored = ""
            state.change { $0.item = nil }
        }
        playedText = nil
        state.change {
            $0.text = text
            $0.cursor = cursor
            $0.tellsSpeed = false
        }
        typing?.cancel()
        typing = timing.after(0.4) { [weak self] in
            guard let self else { return }
            if isLocked { save() } else { flush() }
        }
    }

    /// The pencil. The cursor goes to the sentence that is heard.
    public func edit() {
        guard !isLocked, !isBook else { return }
        player.pause(nil)
        let sentences = splitSentences(state.value.text)
        let heard = player.state.value.sentence
        edited = true
        state.change {
            $0.cursor = sentences.indices.contains(heard) ? sentences[heard].lowerBound : 0
            $0.isEditing = true
        }
    }

    public func playOrPause() {
        guard !isLocked else { return }
        if player.state.value.phase.isRunning {
            player.pause(nil)
            return
        }
        let text = state.value.text
        let hasText = !isBlank(text)
        if edited && hasText {
            let sentence = splitSentences(text).sentence(at: state.value.cursor)
            if text != playerText {
                flush(sentence: sentence)
            } else {
                flush()
                player.jump(to: sentence)
            }
        } else {
            flush()
        }
        edited = false
        if hasText { play() }
    }

    public func open(_ id: ItemID) {
        guard !isLocked, id != state.value.item?.id, leave() else { return }
        load(id)
    }

    /// Pasted or from another app.
    public func openText(_ text: String, playsAtOnce: Bool) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return }
        let isAddress = (trimmed.hasPrefix("http://") || trimmed.hasPrefix("https://")) && !trimmed.contains(where: \.isWhitespace)
        if isAddress {
            if !isLocked { show(.onlyLink) }
        } else if isLocked {
            _ = try? library.addText(trimmed)
        } else if leave() {
            let old = keptItem
            guard let id = try? library.addText(trimmed) else { return tellFull() }
            load(id)
            if playsAtOnce { play() }
            // After play(), which takes this notice away.
            offerLast(old, now: id)
        }
    }

    /// `file` is the app's own copy, and is deleted afterwards.
    public func openFile(_ file: URL, name: String) {
        var isRefused = false
        if !isLocked {
            state.change { $0.opening = name }
            player.pause(nil)
            isRefused = !leave()
        }
        if isRefused {
            try? FileManager.default.removeItem(at: file)
            state.change { $0.opening = nil }
            return
        }
        let before = reading
        let atCall = (state.value.version, state.value.text)
        reading = Task {
            // One after the other. What the file before put on the page is not the person's doing.
            if let before {
                await before.value
                if !isLocked { state.change { $0.opening = name } }
            }
            let (version, text) = before == nil ? atCall : (state.value.version, state.value.text)
            let read = await reader.read(file, name: name)
            try? FileManager.default.removeItem(at: file)
            if state.value.opening == name { state.change { $0.opening = nil } }
            // The person went on with something else: the file only goes to Recent.
            let staysAway = isLocked || state.value.version != version || state.value.text != text
            take(read, name: name, opens: !staysAway)
        }
    }

    public func openChapter(_ chapter: Int) {
        // The open chapter goes on where it is.
        guard !isLocked, isBook, let id = state.value.item?.id, chapter != state.value.item?.chapter else { return }
        do {
            try library.update(id) { ($0.chapter, $0.sentence) = (chapter, 0) }
        } catch {
            return tellFull()
        }
        load(id)
    }

    /// From a book back to the last text, or to an empty page.
    public func leaveBook() {
        guard !isLocked, isBook, leave() else { return }
        if let last = library.recent.value.first(where: { !$0.isBook }) {
            load(last.id)
        } else {
            emptyPage()
        }
    }

    public func choose(_ voice: Voice) {
        guard !isLocked else { return }
        if isBook, let id = state.value.item?.id {
            do { try library.update(id) { $0.voice = voice.key } } catch { return tellFull() }
            state.change { $0.item = library.find(id) }
        } else {
            preferences.change { $0.voice = voice.key }
        }
        state.change {
            $0.voice = voice
            $0.sheet = nil
            $0.tellsSpeed = false
        }
        player.set(voice: voice)
    }

    public func set(speed: Double) {
        guard !isLocked else { return }
        if isBook, let id = state.value.item?.id {
            do { try library.update(id) { $0.speed = speed } } catch { return tellFull() }
            state.change { $0.item = library.find(id) }
        } else {
            preferences.change { $0.speed = speed }
        }
        state.change {
            $0.speed = speed
            $0.tellsSpeed = false
        }
        player.set(speed: speed)
    }

    public func set(options: EngineOptions) {
        guard !isLocked else { return }
        preferences.change { $0.options = options }
        state.change { $0.tellsSpeed = false }
        player.set(options: options)
    }

    /// Asks about mobile data if needed. `voice` is offered when it is ready.
    public func get(_ downloads: [Download], voice: Voice?) {
        guard !isLocked else { return }
        if self.downloads.isOnWifi {
            fetch(downloads, voice: voice, mobileToo: false)
        } else {
            show(.mobileData(downloads, voice))
        }
    }

    /// The answer to ``Sheet/mobileData(_:_:)``.
    public func getAnyway(_ downloads: [Download], voice: Voice?, mobileToo: Bool) {
        guard !isLocked else { return }
        show(nil)
        fetch(downloads, voice: voice, mobileToo: mobileToo)
    }

    public func delete(_ download: Download) async {
        guard !isLocked else { return }
        if state.value.voice.model.download == download {
            player.pause(nil)
            choose(.standard)
        }
        await engines.close()
        await downloads.delete(download)
    }

    public func delete(_ voice: Voice) async {
        guard !isLocked else { return }
        if state.value.voice.isSame(as: voice) { player.pause(nil) }
        await engines.forget(voice)
        do { try shelf.delete(voice) } catch { tellFull() }
    }

    /// From Recent. The page gets empty if it is open there.
    public func remove(_ id: ItemID) {
        if id == state.value.item?.id {
            // A file that is being saved keeps its page.
            guard !isLocked else { return }
            save()
            savePlace()
            emptyPage()
        }
        if id == previous, state.value.notice == .lastTextInRecent {
            state.change { $0.notice = downloading() }
        }
        library.remove(id)
    }

    public func show(_ sheet: Sheet?) { state.change { $0.sheet = sheet } }

    public func closeNotice() {
        if case .downloading(let download) = state.value.notice {
            dismissed.insert(download)
            downloads.cancel(download)
        }
        state.change { $0.notice = downloading() }
    }

    /// "Undo", "Use it" or "Try again".
    public func acceptNotice() {
        guard !isLocked else { return }
        switch state.value.notice {
        case .lastTextInRecent:
            state.change { $0.notice = downloading() }
            if let previous { open(previous) }
        case .downloadReady(let voice):
            state.change { $0.notice = downloading() }
            choose(voice)
        case .downloading(let download):
            if case .stopped = downloads.states.value[download] {
                let wanted = preferences.choices.value.wanted.first { $0.download == download }
                downloads.start(download, mobileToo: wanted?.mobileToo ?? false)
            }
        case nil:
            break
        }
    }

    /// The app goes to the background: store everything now.
    public func store() {
        // Not leave(): the voice goes on while the app is in the background.
        if !save() { tellFull() }
        savePlace()
    }

    /// What was spoken last from this page, for a report. Nil if it was changed or nothing was played.
    public private(set) var playedText: String?

    private var isLocked: Bool { player.state.value.isLocked }
    private var isBook: Bool { state.value.item?.isBook == true }
    /// The text on the page, if it stays in Recent when the page changes.
    private var keptItem: ItemID? { isBlank(state.value.text) ? nil : state.value.item?.id }
    private var chosenVoice: Voice { findVoice(preferences.choices.value.voice, shelf: shelf.voices.value) }

    private func start(_ sampleText: String) {
        player.set(options: preferences.choices.value.options)
        let recent = library.recent.value
        if let open = recent.first(where: { $0.id == preferences.choices.value.openItem }) {
            load(open.id)
        } else if recent.isEmpty {
            if let id = try? library.addText(sampleText) {
                load(id)
            } else {
                // A full device: the sample is on the page all the same.
                state.change { $0.text = sampleText }
                flush()
            }
        }
    }

    private func load(_ id: ItemID) {
        guard let item = library.find(id), let text = try? library.text(id, chapter: item.isBook ? item.chapter : 0)
        else { return }
        // A voice that is gone shows as the default, and stays stored as it is.
        let voice = findVoice((item.isBook ? item.voice : nil) ?? preferences.choices.value.voice, shelf: shelf.voices.value)
        let speed = (item.isBook ? item.speed : nil) ?? preferences.choices.value.speed
        (stored, edited, playedText) = (text, false, nil)
        state.change {
            $0.item = item
            $0.text = text
            $0.version += 1
            $0.cursor = 0
            $0.isEditing = !item.isBook
            $0.chapters = item.isBook ? library.chapters(id) : []
            $0.voice = voice
            $0.speed = speed
            $0.isEnglish = isEnglish(text)
            $0.tellsSpeed = false
            if $0.notice == .lastTextInRecent { $0.notice = downloading() }
        }
        preferences.change { $0.openItem = id }
        openPlayer(text, sentence: item.isBook ? item.sentence : 0)
        if item.isBook { placed = (id, item.chapter) }
    }

    private func emptyPage() {
        (stored, edited, playedText, placed) = ("", false, nil, nil)
        preferences.change { $0.openItem = nil }
        state.change {
            $0.item = nil
            $0.text = ""
            $0.version += 1
            $0.cursor = 0
            $0.isEditing = true
            $0.chapters = []
            $0.voice = chosenVoice
            $0.speed = preferences.choices.value.speed
            $0.isEnglish = true
            $0.tellsSpeed = false
        }
        if !playerText.isEmpty { openPlayer("") }
    }

    private func openPlayer(_ text: String, sentence: Int = 0) {
        placed = nil
        playerText = text
        player.open(text, voice: state.value.voice, speed: state.value.speed, sentence: sentence)
    }

    /// Puts the typed text into the library. False if it could not be stored.
    @discardableResult
    private func save() -> Bool {
        if isBook { return true }
        let text = state.value.text
        if isBlank(text) {
            // Also without an item: after all was deleted, the one before is still noted as open.
            preferences.change { $0.openItem = nil }
            state.change { $0.item = nil }
            return true
        }
        do {
            let id: ItemID
            if let item = state.value.item {
                if text == stored { return true }
                id = item.id
                try library.setText(id, text)
            } else {
                id = try library.addText(text)
                preferences.change { $0.openItem = id }
            }
            stored = text
            state.change { $0.item = library.find(id) }
            return true
        } catch {
            return false
        }
    }

    /// `save`, and the player gets the text.
    private func flush(sentence: Int = 0) {
        let isKept = save()
        let text = state.value.text
        if text != playerText {
            openPlayer(text, sentence: sentence)
            state.change { $0.isEnglish = isEnglish(text) }
        }
        // After open(), which forgets why it paused.
        if !isKept { tellFull() }
    }

    private func savePlace() {
        guard let placed, placed.id == state.value.item?.id, let item = library.find(placed.id),
            item.chapter == placed.chapter
        else { return }
        let sentence = player.state.value.sentence
        if item.sentence == sentence { return }
        do {
            try library.update(placed.id) { $0.sentence = sentence }
            state.change { $0.item = library.find(placed.id) }
        } catch {
            // A place that is lost must not keep the person on this book.
            tellFull()
        }
    }

    /// Writes the place now, and then at most every 5 seconds.
    private func placeChanged() {
        if placing != nil {
            isPlaceDue = true
            return
        }
        savePlace()
        placing = timing.after(5) { [weak self] in
            guard let self else { return }
            placing = nil
            if isPlaceDue {
                isPlaceDue = false
                placeChanged()
            }
        }
    }

    /// Before another page. False, and told, if this one has to stay because its text could not be stored.
    private func leave() -> Bool {
        let isKept = save()
        if isKept { savePlace() } else { player.pause(.full) }
        return isKept
    }

    /// The words come with a pause, so nothing is said while the voice is heard.
    private func tellFull() {
        if !player.state.value.phase.isRunning { player.pause(.full) }
    }

    private func play() {
        player.play()
        playedText = state.value.text
        state.change {
            $0.isEditing = false
            $0.tellsSpeed = false
            if $0.notice == .lastTextInRecent { $0.notice = downloading() }
        }
    }

    private func offerLast(_ old: ItemID?, now: ItemID) {
        guard let old, old != now else { return }
        previous = old
        state.change { $0.notice = .lastTextInRecent }
    }

    /// What came from a file.
    private func take(_ read: ReadFile, name: String, opens: Bool) {
        let add: () throws -> ItemID
        switch read {
        case .text(let text): add = { try self.library.addText(text) }
        case .book(let title, let chapters): add = { try self.library.addBook(title, chapters) }
        case .noText: return opens ? show(.noText(file: name)) : ()
        case .locked: return opens ? show(.lockedBook) : ()
        case .unreadable: return opens ? show(.unreadable(file: name)) : ()
        }
        guard let id = try? add() else { return opens ? tellFull() : () }
        // The person may have played on while the file was read: store the place again.
        guard opens, leave() else { return }
        let old = keptItem
        load(id)
        offerLast(old, now: id)
    }

    private func finished(_ ended: PlayerState) {
        guard save() else {
            state.change { $0.isEditing = true }
            return tellFull()
        }
        guard let id = state.value.item?.id, let item = library.find(id) else { return }
        if item.isBook { nextChapter(after: item) } else { textFinished(item, ended) }
    }

    private func nextChapter(after item: Item) {
        guard item.chapter + 1 < state.value.chapters.count else { return }
        let stops = sleep.stopsAtChapterEnd()
        do {
            try library.update(item.id) { ($0.chapter, $0.sentence) = (item.chapter + 1, 0) }
        } catch {
            return tellFull()
        }
        load(item.id)
        if !stops { play() }
    }

    private func textFinished(_ item: Item, _ ended: PlayerState) {
        let tells = ended.madeIn != nil && !item.toldSpeed
        let seconds = Int(ended.total)
        do {
            try library.update(item.id) {
                if seconds > 0 { $0.seconds = seconds }
                if tells { $0.toldSpeed = true }
            }
        } catch {
            tellFull()
        }
        state.change {
            $0.item = library.find(item.id)
            $0.isEditing = true
            $0.tellsSpeed = tells
        }
    }

    /// Later, as a watcher must not change what it watches, and what follows here may change the player.
    private func soon(_ work: @escaping (PageModel) -> Void) {
        timing.after(0) { [weak self] in
            if let self { work(self) }
        }
    }

    private func watchPlayer() {
        var last = player.state.value
        player.state.watch { [weak self] now in
            let changed = now.phase != last.phase
            let moved = now.sentence != last.sentence
            last = now
            guard let self else { return }
            if changed && now.phase == .finished {
                // Not if another page was opened meanwhile.
                soon { if $0.player.state.value.phase == .finished { $0.finished(now) } }
            }
            if changed && now.phase == .paused { soon { $0.store() } }
            if moved { soon { if $0.placed != nil { $0.placeChanged() } } }
        }
        player.onFault = { [weak self] fault in self?.soon { $0.take(fault) } }
    }

    private func take(_ fault: EngineFault) {
        let model = state.value.voice.model
        guard let download = model.download else { return }
        switch fault {
        case .damaged:
            Task {
                await engines.close()
                await downloads.delete(download)
                show(.damaged(model, isMissing: false))
            }
        case .missing: show(.damaged(model, isMissing: true))
        case .unsupported: choose(.standard)
        case .replaced, .other: break
        }
    }

    private func fetch(_ wanted: [Download], voice: Voice?, mobileToo: Bool) {
        for download in wanted {
            if let voice { offered[download] = voice }
            dismissed.remove(download)
            downloads.start(download, mobileToo: mobileToo)
        }
    }

    private func watchDownloads() {
        var before = downloads.states.value
        // One that was already under way when the app started.
        state.change { $0.notice = downloading() }
        downloads.states.watch { [weak self] states in
            guard let self else { return }
            var ready: Download?
            var started = false
            for download in Download.allCases {
                let now = states[download] ?? .absent
                let old = before[download] ?? .absent
                if !now.isActive { dismissed.remove(download) }
                if now.isActive && !old.isActive { started = true }
                if now == .ready && old != .ready && download != .voiceMaker { ready = download }
                // Only a new try makes a new value, so each is told once.
                if case .noSpace(let needed, let free) = now, now != old {
                    show(.noSpace(download, needed: needed, free: free))
                }
            }
            before = states
            state.change {
                if let ready, let voice = self.offeredVoice(ready) {
                    $0.notice = .downloadReady(voice)
                } else if started || $0.notice == nil {
                    $0.notice = self.downloading()
                } else if case .downloading = $0.notice {
                    $0.notice = self.downloading()
                }
            }
        }
    }

    private func offeredVoice(_ download: Download) -> Voice? {
        offered[download] ?? Model.allCases.first { $0.download == download }.map { builtInVoices($0)[0] }
    }

    private func downloading() -> Notice? {
        let active = Download.allCases.filter { downloads.states.value[$0]?.isActive == true && !dismissed.contains($0) }
        let running = active.first {
            if case .running = downloads.states.value[$0] { true } else { false }
        }
        return (running ?? active.first).map { .downloading($0) }
    }

    /// A voice of the shelf can be deleted while it is on the page.
    private func watchShelf() {
        shelf.voices.watch { [weak self] voices in
            guard let self else { return }
            let shown = state.value.voice
            let found = findVoice(shown.key, shelf: voices)
            if found != shown {
                state.change { $0.voice = found }
                player.set(voice: found)
            }
        }
    }
}

nonisolated private func isBlank(_ text: String) -> Bool { text.allSatisfy(\.isWhitespace) }

nonisolated private func isEnglish(_ text: String) -> Bool { looksEnglish(String(text.prefix(2_000))) }

/// Whether one change left less than a tenth of the old characters: then it is another text.
nonisolated private func replaces(_ old: String, with new: String) -> Bool {
    let (oldLength, newLength) = (old.length, new.length)
    let start = alike(old.utf16, new.utf16)
    let end = min(alike(old.utf16.reversed(), new.utf16.reversed()), min(oldLength, newLength) - start)
    return (start + end) * 10 < oldLength
}

/// How many are the same from the beginning.
nonisolated private func alike(_ one: some Sequence<UInt16>, _ other: some Sequence<UInt16>) -> Int {
    var count = 0
    for (a, b) in zip(one, other) {
        if a != b { break }
        count += 1
    }
    return count
}
