import Foundation
import Testing
@testable import KittenOxide

extension AllTests { @Suite struct VoiceTests {
    /// Only for the models that are there.
    @Test(arguments: KittenModel.allCases.filter { (try? files(of: $0).check()) != nil })
    func sameVoicesAsTheEngine(_ model: KittenModel) async throws {
        #expect(try await KittenTTS(files(of: model)).voices == model.voices.map(\.name))
    }

    @Test func gendersAndAccents() {
        for (model, female, male) in [(KittenModel.nano, 6, 4), (.pico, 2, 2), (.mini, 7, 4), (.kokoro, 15, 13)] {
            #expect(model.voices.filter { $0.gender == .female }.count == female)
            #expect(model.voices.filter { $0.gender == .male }.count == male)
            #expect(model.voices.count == female + male)
        }
        for model in [KittenModel.nano, .pico, .mini] {
            #expect(model.voices.allSatisfy { $0.accent == nil })
        }
        #expect(KittenModel.kokoro.voices.filter { $0.accent == .american }.count == 20)
        #expect(KittenModel.kokoro.voices.filter { $0.accent == .british }.count == 8)
        #expect(KittenModel.kokoro.voices.first == KittenVoice(name: "af_heart", gender: .female, accent: .american))
    }
} }

private func files(of model: KittenModel) -> KittenModelFiles {
    KittenModelFiles(url: models().appendingPathComponent(model.rawValue))
}
