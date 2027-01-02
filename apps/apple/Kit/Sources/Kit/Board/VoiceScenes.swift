#if DEBUG
extension Board {
    static var voiceScenes: [BoardScene] {
        let kokoro = builtInVoices(.kokoro)[0]
        return [
            BoardScene("Speed") {
                $0.parts.page.set(speed: 1.2)
                $0.parts.page.show(.speed)
            },
            BoardScene("VoiceKitten") { $0.parts.page.show(.voices) },
            BoardScene("VoiceNano") { $0.voices(builtInVoices(.nano)[0]) },
            BoardScene("VoiceKokoro") { $0.voices(kokoro) },
            BoardScene("VoiceKokoroReady") {
                $0.downloads.set(.kokoro, .ready)
                $0.voices(kokoro)
            },
            BoardScene("VoiceChatterbox") { $0.voices(builtInVoices(.chatterbox)[0]) },
            BoardScene("VoiceTurbo") {
                $0.downloads.set(.chatterbox, .ready)
                $0.voices(builtInVoices(.turbo)[0])
            },
            BoardScene("VoiceMe") {
                let me = Voice(.chatterbox, "own-1", Words.ownDefaultName, file: "own-1")
                try! $0.shelf.add(me)
                $0.downloads.set(.chatterbox, .ready)
                $0.voices(me)
            },
            // Needs a board whose device cannot run Chatterbox.
            BoardScene("NotSupported") { $0.voices(builtInVoices(.chatterbox)[0]) },
            BoardScene("Mix") { $0.parts.page.show(.mix(.pico)) },
            BoardScene("MobileData") { $0.parts.page.show(.mobileData([.kokoro], kokoro)) },
            BoardScene("NoSpace") { $0.parts.page.show(.noSpace(.kokoro, needed: 364_000_000, free: 210_000_000)) },
            BoardScene("Damaged") {
                $0.parts.page.choose(kokoro)
                $0.parts.page.show(.damaged(.kokoro, isMissing: false))
            },
        ]
    }

    /// The list of voices, with `voice` chosen.
    private func voices(_ voice: Voice) {
        parts.page.choose(voice)
        parts.page.show(.voices)
    }
}
#endif
