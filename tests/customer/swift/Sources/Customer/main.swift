// The smallest app that speaks, but silently: it only measures the sound. With --offline, the model has to be there.
import Foundation
import KittenOxide

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("error: \(message)\n".utf8))
    exit(1)
}

let model = KittenModel.pico
if CommandLine.arguments.contains("--offline"), !model.isDownloaded() {
    fail("the model is not there. Run this without --offline first")
}

do {
    let files = try await model.download()
    let tts = try await KittenTTS(files)
    let text = "Hello from an app that has only the release files."
    var (samples, words) = (0, [String]())
    for try await piece in tts.stream(text) {
        samples += piece.samples.count
        words += piece.words.map { String(text[$0.source]) }
    }

    let seconds = Double(samples) / Double(KittenTTS.sampleRate)
    print("\(files.url.path): \(String(format: "%.2f", seconds)) s of audio")
    if seconds <= 1 { fail("that is too short") }
    if words != text.split(separator: " ").map(String.init) { fail("the words are \(words)") }
} catch {
    fail(error.localizedDescription)
}
