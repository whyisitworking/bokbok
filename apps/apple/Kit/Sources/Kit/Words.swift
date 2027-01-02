import Foundation

/// Every visible or spoken word of both apps. The same as in the Android app, but for what differs between the devices.
nonisolated public enum Words {
    #if os(macOS)
    private static let isMac = true
    public static let device = "Mac"
    #else
    private static let isMac = false
    public static let device = "iPhone"
    #endif

    public static let appName = "Bokbok"
    public static let speakWithBokbok = "Speak with Bokbok"
    public static let sampleText = "Hello there. I am Otis, and I speak from your \(isMac ? "Mac" : "phone"), with no internet. Change this text to anything you like."

    // Header
    public static let newText = "New text"
    public static let recentTexts = "Recent texts"
    public static let settings = "Settings"
    public static let back = "Back"
    public static let chapters = "Chapters"
    public static func chapter(_ number: Int, of count: Int) -> String { "Chapter \(number) of \(count)" }
    public static func chapterLine(_ number: Int, _ voice: String) -> String { "Chapter \(number), \(voice)" }

    // The player
    public static let play = "Play"
    public static let pause = "Pause"
    public static let back10 = "Back 10 seconds"
    public static let forward10 = "Forward 10 seconds"
    public static let saveAudio = "Save audio"
    public static let editText = "Edit the text"
    public static let placeInText = "Place in the text"
    public static func placeSpoken(_ played: String, of total: String) -> String { "\(played) of \(total)" }
    public static func voiceButton(_ title: String) -> String { "Voice: \(title)" }
    public static func speedButton(_ value: String) -> String { "Speed \(value)" }
    /// "1.2×"
    public static func speed(_ value: Double) -> String { String(format: "%.1f×", locale: Locale(identifier: "en_US_POSIX"), value) }
    public static let sleepTimer = "Sleep timer"
    public static func sleepLeft(_ minutes: Int) -> String { "\(minutes) min" }
    public static func sleepLeftSpoken(_ minutes: Int) -> String { "Sleep timer, \(Words.minutes(minutes)) left" }
    public static let sleepChapterShort = "End of chapter"
    public static let gettingReady = "Getting ready"
    public static let pausedOther = "Paused for a call or another app"
    public static let pausedHeadphones = "Headphones taken out"
    public static let pausedFull = "This \(device) is full"
    public static let pausedFailed = "It stopped. Play tries again"
    /// `computing` in seconds: "7 seconds of speech, made in 0.2 seconds".
    public static func made(_ speech: Int, in computing: Double) -> String {
        let took = String(format: computing < 10 ? "%.1f" : "%.0f", locale: Locale(identifier: "en_US_POSIX"), max(computing, 0.1))
        return "\(length(speech)) of speech, made in \(took) seconds"
    }
    public static let playFromHere = "Play from here"

    // The page
    public static let emptyHint = isMac ? "Type, paste, or drop a file here" : "Type or paste something in English"
    public static let paste = "Paste"
    public static let openFile = "Open"
    public static let openAFile = "Open a file"
    public static let lastTextInRecent = "Your last text is in Recent"
    public static let undo = "Undo"
    public static let notEnglish = "This does not look like English. Bokbok can only read English well."
    public static let useIt = "Use it"
    public static func ready(_ name: String) -> String { "\(name) is ready" }
    public static func startsOnWifi(_ name: String) -> String { "\(name) starts on Wi-Fi" }
    public static func isNext(_ name: String) -> String { "\(name) is next" }
    public static func progress(_ name: String, _ received: Int, _ total: Int) -> String { "\(name): \(received) of \(total) MB" }
    public static func stopped(_ name: String, _ received: Int, _ total: Int) -> String {
        "No connection. \(name) stopped at \(received) of \(total) MB and keeps what it has."
    }
    public static let cancelDownload = "Cancel the download"
    public static let tryAgain = "Try again"
    public static let close = "Close"

    // Speed, sleep, chapters
    public static let speed = "Speed"
    public static let off = "Off"
    public static let minutes15 = "15 minutes"
    public static let minutes30 = "30 minutes"
    public static let endOfChapter = "End of the chapter"

    // Voices
    public static let voice = "Voice"
    public static func line(_ model: Model) -> String {
        switch model {
        case .pico, .nano, .mini: "The quickest."
        case .kokoro: "The most voices: \(builtInVoices(.kokoro).count)."
        case .chatterbox: "The most expressive.\nIts speed cannot be changed."
        case .turbo: "A fuller voice. A larger download, and slower.\nIts speed cannot be changed."
        }
    }
    public static let american = "American"
    public static let british = "British"
    public static func hear(_ name: String) -> String { "Hear \(name)" }
    public static let stopHearing = "Stop"
    public static let selected = "Selected"
    public static func get(_ name: String, _ megabytes: Int) -> String { "Get \(name), \(megabytes) MB" }
    public static func get(_ megabytes: Int) -> String { "Get \(megabytes) MB" }
    public static let mixTwoVoices = "Mix two voices"
    public static func share(of name: String) -> String { "Share of \(name)" }
    public static func percent(_ value: Int) -> String { "\(value)%" }
    public static let hearMix = "Hear the mix"
    public static let firstVoice = "First voice"
    public static let secondVoice = "Second voice"
    public static let name = "Name"
    public static func mixName(_ first: String, _ second: String) -> String { "\(first) and \(second)" }
    public static let useThisVoice = "Use this voice"
    public static let addOwnVoice = "Add your own voice"
    public static let yourOwnVoice = "Your own voice"
    public static let tooOld = "This \(device)’s processor is too old for Chatterbox. Kitten and Kokoro work here."
    public static let mobileTitle = "You are on mobile data"
    public static func mobileText(_ name: String, _ megabytes: Int) -> String { "\(name) is \(megabytes) MB." }
    public static func mobileText(_ first: String, _ second: String, _ megabytes: Int) -> String {
        "\(first) and \(second) are \(megabytes) MB."
    }
    public static let waitForWifi = "Wait for Wi-Fi"
    public static let useMobile = "Use mobile data"
    public static let noSpaceTitle = "Not enough space"
    public static func noSpaceText(_ name: String, _ needed: Int, _ free: Int) -> String {
        "\(name) needs \(needed) MB. This \(device) has \(free) MB free."
    }
    public static let freeUpSpace = "Free up space"
    public static func damagedTitle(_ name: String) -> String { "\(name) needs a new download" }
    public static let damagedText = "Its files are damaged. Your texts and voices are fine."
    public static let missingText = "Its files are not on this \(device) any more. Your texts and voices are fine."
    public static func getAgain(_ name: String, _ megabytes: Int) -> String { "Get \(name) again, \(megabytes) MB" }
    public static let useKitten = "Use Kitten for now"

    // The person's own voice
    public static let ownIntro = "Read a short text aloud, and Bokbok makes a voice that sounds like you."
    public static let ownStays = "Stays on this \(device)"
    public static let ownStaysLine = "The recording is deleted once the voice is made."
    public static let ownReading = "15 seconds of reading"
    public static let ownReadingLine = "In a quiet room, with no music."
    public static func ownDownload(_ megabytes: Int) -> String { "\(megabytes) MB to download" }
    public static let ownDownloadLine = "It goes on while you record."
    public static let ownConsent = "This is my own voice, or its owner has agreed."
    public static let start = "Start"
    public static let ownReadTitle = "Read this aloud"
    public static let ownReadText = "The quick way to a good voice is a calm one. I read this at my own pace, in a quiet room, as if I were telling a friend about my day. That is all it takes."
    public static let ownHold = isMac ? "Sit close to the Mac" : "Hold the phone in front of you"
    public static let record = "Record"
    public static let recordAgain = "Record again"
    public static let stop = "Stop"
    public static func ownShort(_ seconds: Int) -> String { "That was \(length(seconds)). Read the whole text: it takes about 15." }
    public static let ownNoSound = "The microphone gave no sound. Another app may be using it."
    public static let ownListenTitle = "Does it sound right?"
    public static let ownRecording = "Your recording"
    public static let ownListen = "Listen to the recording"
    public static let ownDefaultName = "Me"
    public static let makeMyVoice = "Make my voice"
    public static let downloading = "Downloading"
    public static func ownDownloading(_ received: Int, _ total: Int) -> String {
        "\(received) of \(total) MB. \(isMac ? "You can go on working." : "It goes on when Bokbok is open.")"
    }
    public static func ownMaking(_ name: String) -> String { "Making “\(name)”" }
    public static let ownMakingLine = isMac ? "You can go on working." : "Keep the app open."
    public static let ownFailed = "No voice could be made of this recording. Read again, a little louder and without other sounds."
    public static func ownReady(_ name: String) -> String { "“\(name)” is ready" }
    public static let ownHear = "Hear it"
    public static let ownHearLine = "A sentence you never said"
    public static let ownHearButton = "Hear your voice"
    public static let ownTestSentence = "Good evening. Nobody has ever read this sentence to me, and still it sounds like you."
    public static let microphoneTitle = "Bokbok cannot hear you"
    public static let microphoneText = "Allow the microphone in \(isMac ? "System Settings" : "Settings"). Bokbok only listens while you record."
    public static let openSystemSettings = isMac ? "Open System Settings" : "Open Settings"

    // Saving
    public static func saveChapter(_ number: Int) -> String { "Save chapter \(number)" }
    public static func saveChapterName(_ book: String, _ number: Int) -> String { "\(book), chapter \(number)" }
    public static let m4a = "M4A, smaller"
    public static let wav = "WAV, full quality"
    public static let captions = "Captions"
    public static let captionsLine = "For videos, as an SRT file"
    public static let save = "Save"
    public static func save(_ length: String) -> String { "Save, \(length)" }
    public static let saving = "Saving"
    private static let savingEnd = isMac ? "You can go on working." : "Keep the app open."
    public static func saving(_ made: Int, of total: Int) -> String { "\(made) of \(minutes(total)). \(savingEnd)" }
    /// For less than two minutes.
    public static let savingShort = savingEnd
    public static let cancel = "Cancel"
    public static let saved = "Saved"
    /// On the iPhone, the folder has the name of the app.
    public static func savedWhere(_ folder: String) -> String { isMac ? "In the folder \(folder)" : "In Files, in the folder Bokbok" }
    public static func savedFile(m4a: Bool, _ length: String) -> String { "\(m4a ? "M4A" : "WAV"), \(length)" }
    public static let srt = "SRT"
    public static let playAudio = "Play the audio"
    public static let share = "Share"
    public static let notSaved = "Not saved"
    public static func notSavedFull(_ made: Int, of total: Int) -> String {
        "The \(isMac ? "disk" : "phone") ran out of space after \(made) of \(minutes(total))."
    }
    public static let notSavedFailed = "Making the file failed. Nothing was left behind."
    public static func replaceCaptions(_ file: String) -> String { "“\(file)” is there already. Replace it?" }
    public static let replace = "Replace"

    // From elsewhere
    public static let linkTitle = "That is only a link"
    public static let linkText = isMac
        ? "Select the text on the page, then choose Speak with Bokbok." : "Select the text on the page, then share that."
    public static let noTextTitle = "No text in this file"
    public static func noText(_ file: String) -> String { "“\(file)” holds pictures of pages, and Bokbok cannot read those." }
    public static let lockedTitle = "This book is locked"
    public static let lockedText = "Its shop only lets its own app open it."
    public static let unreadableTitle = "This file cannot be opened"
    public static func unreadable(_ file: String) -> String {
        "Bokbok reads plain text, EPUB and PDF. “\(file)” is something else, or damaged."
    }
    public static let openAnother = "Open another file"
    public static func opening(_ file: String) -> String { "Opening “\(file)”" }
    public static func pages(_ first: Int, to last: Int) -> String { "Pages \(first) to \(last)" }
    public static let sharedTitle = "Ready in Bokbok"
    public static let sharedText = "Open Bokbok to hear it."

    // Recent
    public static let recent = "Recent"
    public static let recentEmpty = "Your texts and books are kept here"
    public static let recentEmptyLine = "Only on this \(device)."
    public static func recentPlaying(_ line: String) -> String { "Playing, \(line)" }
    public static func recentChapter(_ number: Int) -> String { "chapter \(number)" }
    public static let today = "Today"
    public static let yesterday = "Yesterday"
    public static func remove(_ title: String) -> String { "Remove \(title)" }
    public static func removed(_ title: String) -> String { "Removed “\(title)”" }

    // Settings
    public static let downloadsAndVoices = "Downloads and voices"
    public static func onThisDevice(_ megabytes: Int) -> String { "\(megabytes) MB on this \(device)" }
    public static let advanced = "Advanced"
    public static let report = "Report a problem"
    public static let reportLine = "Wrong sound or harmful speech"
    public static let about = "About"
    public static let aboutLine = "Version, licences, source code"
    public static let settingsPrivacy = "Your texts and voices stay on this \(device), unless you add a text to a report."
    public static func mb(_ megabytes: Int) -> String { "\(megabytes) MB" }
    public static func mbInApp(_ megabytes: Int) -> String { "\(megabytes) MB, part of the app" }
    public static func get(_ download: Download) -> String { download == .voiceMaker ? "Get the voice maker" : "Get \(download.title)" }
    public static func delete(_ name: String) -> String { "Delete \(name)" }
    public static let yourVoices = "Your voices"
    public static let madeHere = "Made on this \(device)"
    public static func mixLine(_ model: String) -> String { "A mix, \(model)" }
    public static func deleteVoice(_ name: String) -> String { "Delete the voice \(name)" }
    public static func deleteTitle(_ name: String) -> String { "Delete \(name)?" }
    public static func deleteVoiceTitle(_ name: String) -> String { "Delete “\(name)”?" }
    public static let deleteVoiceText = "It cannot be brought back. Audio that you have saved stays."
    public static func deleteEngineText(_ megabytes: Int) -> String { "Getting it again is \(megabytes) MB." }
    public static func deleteChatterboxText(_ voice: String, _ megabytes: Int) -> String {
        "“\(voice)” stays, but it needs Chatterbox to speak. Getting it again is \(megabytes) MB."
    }
    public static let delete = "Delete"
    public static let keep = "Keep"
    public static let methodFast = "Fast"
    public static let methodBalanced = "Balanced"
    public static let methodOriginal = "Original"
    public static let methodLine = "Your own voice always uses Original, which is closest to you."
    public static let watermark = "Mark its speech as computer-made"
    public static let watermarkLine = "People hardly hear it. Software can find it."
    public static let defaults = "Back to the defaults"
    public static let reportWrong = "Wrong sound"
    public static let reportHarmful = "Harmful"
    public static let reportOther = "Other"
    public static let whatHappened = "What happened"
    public static let addText = "Add the text I played"
    public static let addTextLine = "Otherwise only what you wrote is sent."
    public static let send = "Send"
    public static let reportSent = "Thank you, it is sent"
    public static let reportFailed = "It could not be sent. Check the connection and try again."
    public static func version(_ version: String) -> String { "Bokbok \(version)" }
    public static let engines = "Speech by three open engines: KittenTTS by KittenML, Kokoro by hexgrad and Chatterbox by Resemble AI."
    public static let licences = "Licences"
    public static let privacy = "Privacy"
    public static let sourceCode = "Source code"
    public static let privacyText = """
        Bokbok has no accounts, no statistics and no tracking.

        Your texts, books, recordings and voices stay on this \(device). Recordings are deleted once the voice is made. Texts, books, voices and recordings are kept out of backups.

        The network is used for two things: downloading a voice that you ask for, from Hugging Face, which sees your IP address; and sending a report, if you write one. A report holds what you wrote, the kind of problem and the version of the app, and the text you played only if you switch that on.
        """

    // Lengths of time
    public static func seconds(_ count: Int) -> String { count == 1 ? "1 second" : "\(count) seconds" }
    public static func minutes(_ count: Int) -> String { count == 1 ? "1 minute" : "\(count) minutes" }
    /// In seconds under a minute, else in whole minutes.
    public static func length(_ seconds: Int) -> String {
        seconds < 60 ? Words.seconds(seconds) : minutes(Int((Double(seconds) / 60).rounded()))
    }
    public static func minutesShort(_ seconds: Int) -> String { "\(max(Int((Double(seconds) / 60).rounded()), 1)) min" }
    /// "0:03", "12:02" or "1:02:03".
    public static func clock(_ seconds: Double) -> String {
        let all = Int(max(seconds, 0))
        let end = String(format: "%02d", all % 60)
        return all < 3600 ? "\(all / 60):\(end)" : "\(all / 3600):\(String(format: "%02d", all / 60 % 60)):\(end)"
    }
}
