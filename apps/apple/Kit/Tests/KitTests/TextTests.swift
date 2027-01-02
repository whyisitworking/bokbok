import Foundation
import Testing
@testable import Kit

struct SentencesTests {
    private func split(_ text: String) -> [String] { splitSentences(text).map(text.part) }

    @Test func `sentences end at marks and lines`() {
        #expect(split("One. Two! “Three?” Four") == ["One. ", "Two! ", "“Three?” ", "Four"])
        #expect(split("A title\n\nThen text. More.") == ["A title\n\n", "Then text. ", "More."])
    }
    @Test func `a point inside a sentence does not end it`() {
        #expect(split("Dr. Smith paid 3.50 to J. Doe, e.g. for tea.").count == 1)
        #expect(split("It said wait... and then nothing").count == 1)
    }
    @Test func `they cover the text without gaps`() {
        let text = "  First one. Second…\n\n\n Third (really!) one?! 🙂 Fourth"
        #expect(split(text).joined() == text)
        #expect(splitSentences(" \n ").isEmpty)
    }
    @Test func `a transcript without punctuation is still cut`() {
        let text = String(repeating: "and then we went on to the next one ", count: 300)
        #expect(split(text).joined() == text)
        #expect(split(text).allSatisfy { $0.length <= 401 && $0.hasSuffix(" ") })
    }
    @Test func `a novel in one line is cut quickly`() {
        #expect(splitSentences(String(repeating: "and then we went on 🙂 ", count: 100_000)).count > 5_000)
    }
    @Test func `finds the sentence of a place`() {
        let sentences = splitSentences("One. Two. Three.")
        #expect([0, 4, 5, 10, 999].map(sentences.sentence(at:)) == [0, 0, 1, 2, 2])
    }
}

struct EnglishTests {
    @Test func `knows other languages`() {
        #expect(!looksEnglish("Bienvenue sur la chaîne. Aujourd’hui, nous réparons un vélo."))
        #expect(!looksEnglish("El perro come en la cocina todos los días"))
        #expect(!looksEnglish("Das ist nicht der richtige Weg für uns"))
        #expect(!looksEnglish("Сегодня мы чиним велосипед"))
    }
    @Test func `does not doubt English`() {
        #expect(looksEnglish("Welcome back to the channel. Today we are fixing a bike that has not moved in ten years."))
        #expect(looksEnglish("Quantum chromodynamics lattice simulations overview"))
        #expect(looksEnglish("Bonjour"))
        #expect(looksEnglish("Café owner José said the déjà vu was real"))
        #expect(looksEnglish("🙂"))
    }
}

struct VoiceTests {
    @Test func `voices have the names a person reads`() {
        #expect(builtInVoices(.pico).map(\.label).sorted() == ["Edith", "Eleanor", "Frank", "Otis"])
        #expect(builtInVoices(.pico)[0] == .standard)
        #expect(builtInVoices(.kokoro).count == 28)
        #expect(builtInVoices(.kokoro)[0].label == "Heart")
        #expect(builtInVoices(.kokoro).count(where: { $0.isBritish }) == 8)
        #expect(builtInVoices(.chatterbox).map(\.label) == ["Chatterbox"])
    }
    @Test func `a deleted voice becomes Otis`() {
        #expect(findVoice("KOKORO/af_heart", shelf: []).title == "Heart · Kokoro")
        #expect(findVoice("CHATTERBOX/own-1", shelf: []) == .standard)
        #expect(findVoice(nil, shelf: []) == .standard)
        let me = Voice(.chatterbox, "own-1", "Me", file: "own-1.cbv")
        #expect(findVoice("TURBO/own-1", shelf: [me]) == Voice(.turbo, "own-1", "Me", file: "own-1.cbv"))
    }
    @Test func `a mix in the library's words`() {
        let eleanor = Voice(.nano, "eleanor", "Eleanor"), otis = Voice(.nano, "otis", "Otis")
        #expect(mixName(eleanor, otis, share: 30) == "eleanor:70+otis:30")
    }
    @Test func `every voice of a model has its sample in the app`() {
        for voice in Model.allCases.flatMap(builtInVoices) {
            #expect(Bundle.kitSample(voice) != nil, "\(voice.key)")
        }
    }
}

struct WordsTests {
    @Test func `times are short`() {
        #expect([0, 3, 722, 3723].map(Words.clock) == ["0:00", "0:03", "12:02", "1:02:03"])
        #expect([1, 1.2, 0.7].map(Words.speed) == ["1.0×", "1.2×", "0.7×"])
        #expect(Words.made(7, in: 0.01) == "7 seconds of speech, made in 0.1 seconds")
        #expect(Words.made(125, in: 12.4) == "2 minutes of speech, made in 12 seconds")
    }
    /// No sizes, colours or words outside their two files: what the board shows is set in one place.
    @Test func `sizes and colours come only from the tokens`() throws {
        let root = URL(filePath: #filePath).deletingLastPathComponent().appending(path: "../../Sources/Kit/UI").standardized
        let number = /\.(padding|frame|cornerRadius|font|opacity|spacing)\([^)]*\b(?!0\b|1\b)\d+|Color\((red|\.sRGB|hex)|RoundedRectangle\(cornerRadius: \d|spacing: [1-9]/
        var found: [String] = []
        for case let file as URL in FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil)!
        where file.pathExtension == "swift" && file.lastPathComponent != "Tokens.swift" {
            for (i, line) in try String(contentsOf: file, encoding: .utf8).split(separator: "\n", omittingEmptySubsequences: false).enumerated()
            where line.contains(number) { found.append("\(file.lastPathComponent):\(i + 1)") }
        }
        #expect(found == [])
    }
}
