import SwiftUI

/// The key of the recording in the previews.
private let recordingKey = "recording"

struct OwnVoiceScreen: View {
    let parts: Parts
    let shell: Shell
    /// Here, so that the name stays when no voice could be made and the person reads again.
    @State private var name = Words.ownDefaultName

    var body: some View {
        Watch(parts.own.step) { step in
            switch step {
            case .start: StartStep(parts: parts, back: back, start: start)
            case .read(let problem): ReadStep(problem: problem, recorded: nil, back: back, record: record, stop: parts.own.stop)
            case .recording(let seconds):
                ReadStep(problem: nil, recorded: seconds, back: back, record: record, stop: parts.own.stop)
            case .listen(let seconds):
                ListenStep(
                    parts: parts, seconds: seconds, name: $name, back: back,
                    make: {
                        parts.previews.stop()
                        parts.own.make(name)
                    }, again: start)
            case .downloading(let received, let total, let held):
                WaitingStep(back: back) {
                    DownloadingParts(parts: parts, received: received, total: total, held: held, get: get)
                }
            case .making(let voice):
                WaitingStep(back: back) { MakingParts(name: voice) }
            case .ready(let voice): ReadyStep(parts: parts, voice: voice, back: back, use: { use(voice) })
            }
        }
        .onAppear {
            parts.previews.stop()
            parts.player.pause(nil)
        }
        .onDisappear {
            // A page that is opened on top of this one, to free up space, does not leave it.
            guard !shell.path.contains(.ownVoice) else { return }
            parts.previews.stop()
            parts.own.pageGone()
        }
    }

    private func back() {
        parts.previews.stop()
        parts.own.leave()
        shell.back()
    }

    private func start() {
        parts.previews.stop()
        parts.own.start()
        get()
    }

    /// What is on its way already is left alone: asking again would ask again about mobile data.
    private func get() {
        let wanted = parts.own.missing.filter {
            switch parts.downloads.states.value[$0] {
            case .waitingForWifi, .waiting, .running: false
            default: true
            }
        }
        if !wanted.isEmpty { parts.page.get(wanted, voice: nil) }
    }

    private func record() {
        parts.previews.stop()
        parts.player.pause(nil)
        Task {
            if await parts.microphone.isAllowed() {
                // The page may be gone after the system's question.
                if shell.path.contains(.ownVoice) { parts.own.record() }
            } else {
                parts.page.show(.microphoneOff)
            }
        }
    }

    private func use(_ voice: Voice) {
        parts.previews.stop()
        parts.own.leave()
        parts.page.choose(voice)
        shell.home()
    }
}

private struct StartStep: View {
    let parts: Parts
    let back: () -> Void
    let start: () -> Void
    /// Empty each time.
    @State private var isAgreed = false

    var body: some View {
        Screen(Words.yourOwnVoice, onBack: back) {
            Text(Words.ownIntro).letters(.titleLarge).fixedSize(horizontal: false, vertical: true)
            Watch(parts.downloads.states) { _ in
                let bytes = parts.own.missing.reduce(0) { $0 + parts.downloads.size($1) }
                VStack(spacing: 0) {
                    ListRow(Words.ownStays, line: Words.ownStaysLine, lead: .lock)
                    ListRow(Words.ownReading, line: Words.ownReadingLine, lead: .timer)
                    if bytes > 0 {
                        ListRow(Words.ownDownload(megabytes(bytes)), line: Words.ownDownloadLine, lead: .download)
                    }
                }
            }
        } bottom: {
            TickBox(Words.ownConsent, isOn: $isAgreed)
            MainButton(Words.start, action: start).disabled(!isAgreed)
        }
    }
}

/// Before and during the recording. `recorded`: how many seconds there are, or nil if it does not record.
private struct ReadStep: View {
    let problem: OwnProblem?
    let recorded: Double?
    let back: () -> Void
    let record: () -> Void
    let stop: () -> Void

    var body: some View {
        Screen(Words.ownReadTitle, onBack: back) {
            Text(Words.ownReadText).letters(.headlineSmall).fixedSize(horizontal: false, vertical: true)
        } bottom: {
            if let problem { NoticeCard(words(problem)) }
            if let recorded { ProgressLine(recorded / Double(longestRecording)) }
            VStack(spacing: Space.l) {
                Text(recorded.map { Words.clock($0) } ?? Words.ownHold).letters(.bodyMedium).foregroundColor(.faint)
                    .multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true)
                if recorded == nil {
                    RoundButton(symbol: .mic, name: problem == nil ? Words.record : Words.recordAgain, action: record)
                } else {
                    RoundButton(symbol: .stop, name: Words.stop, action: stop)
                }
            }
            .frame(maxWidth: .infinity)
        }
    }

    private func words(_ problem: OwnProblem) -> String {
        switch problem {
        case .tooShort(let seconds): Words.ownShort(seconds)
        case .noSound: Words.ownNoSound
        case .noVoice: Words.ownFailed
        }
    }
}

/// As large as the Play button.
private struct RoundButton: View {
    let symbol: Symbol
    let name: String
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            symbol.image()
                .frame(width: Size.playWidth, height: Size.playHeight)
                .foregroundColor(.onStrong)
                .background(Color.strong, in: Capsule())
                .contentShape(Capsule())
        }
        .partButton(Capsule())
        .accessibilityLabel(name)
    }
}

private struct ListenStep: View {
    let parts: Parts
    let seconds: Double
    @Binding var name: String
    let back: () -> Void
    let make: () -> Void
    let again: () -> Void

    var body: some View {
        Screen(Words.ownListenTitle, onBack: back) {
            ListRow(Words.ownRecording, line: Words.length(Int(seconds.rounded())), lead: .mic, end: {
                HearButton(previews: parts.previews, key: recordingKey, name: Words.ownListen) {
                    guard let samples = parts.own.recording else { return }
                    parts.previews.hear(key: recordingKey, samples: samples, sampleRate: recordingRate)
                }
            })
            NameField(Words.name, text: $name)
        } bottom: {
            MainButton(Words.makeMyVoice, action: make)
                .disabled(name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            SoftButton(Words.recordAgain, icon: .mic, action: again)
        }
    }
}

/// Play, or Stop while its sound is heard.
private struct HearButton: View {
    let previews: any Previews
    let key: String
    let name: String
    let hear: () -> Void

    var body: some View {
        Watch(previews.playing) { playing in
            if playing == key {
                IconButton(.stop, Words.stopHearing, edge: .trailing) { previews.stop() }
            } else {
                IconButton(.playArrow, name, edge: .trailing, action: hear)
            }
        }
    }
}

/// A screen with its parts in the middle.
private struct WaitingStep<Content: View>: View {
    let back: () -> Void
    @ViewBuilder let content: Content

    var body: some View {
        GeometryReader { place in
            Screen(Words.yourOwnVoice, onBack: back) {
                VStack(alignment: .leading, spacing: Space.l) { content }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .frame(minHeight: max(place.size.height - Size.topBar - Space.s - Space.xl, 0))
            }
        }
    }
}

private struct DownloadingParts: View {
    let parts: Parts
    let received: Int64
    let total: Int64
    /// Nil while a download is running.
    let held: Download?
    let get: () -> Void

    var body: some View {
        let fraction = total > 0 ? Double(received) / Double(total) : 0
        if let held {
            // The state can change while the step stays the same.
            Watch(parts.downloads.states) { states in
                let state = states[held] ?? .absent
                VStack(alignment: .leading, spacing: Space.l) {
                    if let words = words(held, state) {
                        Text(words).letters(.titleLarge).fixedSize(horizontal: false, vertical: true)
                    }
                    ProgressLine(fraction).frame(height: Size.target)
                    switch state {
                    case .stopped, .noSpace: SoftButton(Words.tryAgain, icon: .refresh, action: get)
                    // Not asked for: the question about mobile data was closed without an answer.
                    case .absent:
                        let bytes = parts.own.missing.reduce(0) { $0 + parts.downloads.size($1) }
                        // It can be two downloads, so it names neither.
                        SoftButton(Words.get(megabytes(bytes)), icon: .download, action: get)
                    default: EmptyView()
                    }
                }
            }
        } else {
            Text(Words.downloading).letters(.headlineMedium).fixedSize(horizontal: false, vertical: true)
            ProgressLine(fraction).frame(height: Size.target)
            Text(Words.ownDownloading(megabytes(received), megabytes(total))).letters(.bodyMedium).foregroundColor(.faint)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func words(_ download: Download, _ state: DownloadState) -> String? {
        switch state {
        case .waitingForWifi: Words.startsOnWifi(download.title)
        case .waiting: Words.isNext(download.title)
        case .stopped(let received, let total):
            Words.stopped(download.title, megabytes(received), megabytes(total))
        case .noSpace(let needed, let free):
            Words.noSpaceText(download.title, megabytes(needed), megabytes(free))
        case .absent, .running, .ready: nil
        }
    }
}

private struct MakingParts: View {
    let name: String

    var body: some View {
        Text(Words.ownMaking(name)).letters(.headlineMedium).fixedSize(horizontal: false, vertical: true)
        MovingLine().frame(height: Size.target)
        Text(Words.ownMakingLine).letters(.bodyMedium).foregroundColor(.faint).fixedSize(horizontal: false, vertical: true)
    }
}

/// A ``ProgressLine`` for work that does not say how far it is: a piece of it runs along, once in two seconds.
private struct MovingLine: View {
    @Environment(\.accessibilityReduceMotion) private var isStill

    var body: some View {
        TimelineView(.animation(paused: isStill)) { time in
            let round = Double(1 + 1)
            let at = isStill ? 1 / round : time.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: round) / round
            GeometryReader { place in
                let piece = place.size.width / CGFloat(1 + 1)
                Capsule().fill(Color.strong).frame(width: piece)
                    .offset(x: CGFloat(at) * (place.size.width + piece) - piece)
            }
        }
        .frame(height: Size.bar)
        .background(Color.rowLine)
        .clipShape(Capsule())
        .accessibilityRepresentation { ProgressView() }
    }
}

private struct ReadyStep: View {
    let parts: Parts
    let voice: Voice
    let back: () -> Void
    let use: () -> Void

    var body: some View {
        Screen(Words.yourOwnVoice, onBack: back) {
            Text(Words.ownReady(voice.label)).letters(.headlineMedium).fixedSize(horizontal: false, vertical: true)
            ListRow(Words.ownHear, line: Words.ownHearLine, lead: .graphicEq, end: {
                HearButton(previews: parts.previews, key: voice.key, name: Words.ownHearButton) {
                    parts.previews.hear(voice, saying: Words.ownTestSentence, options: parts.preferences.choices.value.options)
                }
            })
        } bottom: {
            MainButton(Words.useThisVoice, action: use)
        }
    }
}

struct MicrophoneSheet: View {
    let parts: Parts
    let shell: Shell

    var body: some View {
        SheetFrame(Words.microphoneTitle, onClose: { parts.page.show(nil) }) {
            Text(Words.microphoneText).letters(.bodyLarge).fixedSize(horizontal: false, vertical: true)
            MainButton(Words.openSystemSettings) { shell.openSystemSettings() }
        }
    }
}
