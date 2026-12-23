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
    var samples = 0
    for try await piece in tts.stream("Hello from an app that has only the release files.") { samples += piece.count }

    let seconds = Double(samples) / Double(KittenTTS.sampleRate)
    print("\(files.url.path): \(String(format: "%.2f", seconds)) s of audio")
    if seconds <= 1 { fail("that is too short") }
} catch {
    fail(error.localizedDescription)
}
