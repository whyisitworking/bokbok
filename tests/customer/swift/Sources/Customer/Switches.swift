// New cases must not break apps, so Swift 6 has to refuse a `switch` without an `@unknown default`. run.sh compiles this
// with CLOSED_SWITCHES and expects an error for each of the three. In the Swift 5 language mode it is only a warning, and
// compilers before Swift 6.2.3 say nothing.
import KittenOxide

#if CLOSED_SWITCHES
func closed(_ model: KittenModel) {
    switch model { case .nano, .pico, .mini, .kokoro: break }
}

func closed(_ precision: KittenTTS.Precision) {
    switch precision { case .exact, .halfPrecision, .fast: break }
}

func closed(_ error: KittenError) {
    switch error {
    case .modelMissing, .modelDamaged, .unknownVoice, .speedOutOfRange, .interrupted, .replaced, .closed, .audioOutput,
        .download, .storage, .engine: break
    }
}
#endif
