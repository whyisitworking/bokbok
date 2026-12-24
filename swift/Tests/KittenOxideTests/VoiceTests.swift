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

    @Test func mixes() throws {
        let voices = ["Eleanor", "otis"]
        for (mix, sent) in [
            ("eleanor", "Eleanor"), ("OTIS+eleanor", "otis+Eleanor"), (" otis +\notis ", "otis+otis"),
            ("otis:70+eleanor:30", "otis:70.0+Eleanor:30.0"), ("otis: .5 + eleanor :1000", "otis:0.5+Eleanor:1000.0"),
        ] {
            #expect(try checkedVoice(mix, among: voices) == sent)
        }
        for (mix, blamed) in [("otis+nobody", "nobody"), ("nobody:0+otis:1", "nobody"), ("otis+", ""), ("", "")] {
            #expect(throws: KittenError.unknownVoice(blamed)) { try checkedVoice(mix, among: voices) }
        }
        let shares = ["", "0", "-1", "1001", "1e2", "nan", "0x10", "7f", "1:2", "1,5"]
        for mix in shares.map({ "otis:1+eleanor:\($0)" }) + ["otis:70+eleanor", "otis+eleanor:30"] {
            #expect(throws: KittenError.unknownVoice(mix)) { try checkedVoice(mix, among: voices) }
        }
    }

    @Test func aMixIsAVoiceOfItsOwn() async throws {
        func speak(_ voice: String) async throws -> [Float] {
            let tts = try await KittenTTS(files(of: .pico))
            var samples: [Float] = []
            for try await piece in tts.stream("Who is speaking now?", voice: voice) { samples += piece.samples }
            return samples
        }
        let mix = try await speak("otis+eleanor")
        #expect(try await speak("Otis:5 + Eleanor:5") == mix)
        for other in ["otis", "eleanor", "otis:70+eleanor:30"] { #expect(try await speak(other) != mix) }
    }
} }

private func files(of model: KittenModel) -> KittenModelFiles {
    KittenModelFiles(url: models().appendingPathComponent(model.rawValue))
}
