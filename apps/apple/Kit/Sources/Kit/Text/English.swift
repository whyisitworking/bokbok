import Foundation

nonisolated private func words(_ list: String) -> Set<String> { Set(list.split(separator: " ").map(String.init)) }

nonisolated private let english = words(
    "the of and to in is you that it he was for on are as with his they at be this have from or had by not but what all "
        + "were we when your can said there use an each which she do how their if will up other about out many then them "
        + "these so some her would make like him into time has look two more go see no way could people my than first been "
        + "who its now find long down day did get come made may part i a")
nonisolated private let others = [
    "le la les des une un et est que qui dans pour sur pas plus avec nous vous ce cette il elle je ne du au sont",
    "el la los las de que y en un una por con para es se lo su al como más pero",
    "der die das und ist nicht ein eine zu den von mit sich auf für im dem wir ich sie es auch",
    "o os de que e em um uma para com não por mais é se na da do",
    "il lo la gli di che e un una per con non è sono del della si",
    "de het een en van dat op te zijn niet met voor er aan",
].map(words)

/// A count of common words. Doubts only what is clearly another language.
nonisolated public func looksEnglish(_ text: String) -> Bool {
    let letters = text.unicodeScalars.filter(\.properties.isAlphabetic)
    // Latin letters end at U+024F; U+1E00 to U+1EFF are more of them.
    let foreign = letters.filter { $0.value > 0x24F && !(0x1E00...0x1EFF).contains($0.value) }
    if foreign.count * 3 > letters.count { return false }
    let found = text.lowercased().split { !($0.isLetter || $0 == "'" || $0 == "’") }.map(String.init)
    if found.count < 4 { return true }
    let count = found.count { english.contains($0) }
    return !others.contains { other in found.count { other.contains($0) } > count }
}
