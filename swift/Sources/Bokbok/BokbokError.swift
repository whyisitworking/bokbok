import Foundation

/// Why something failed. Cancelling a task throws `CancellationError` instead.
///
/// Minor versions may add cases, so a `switch` needs an `@unknown default`.
#if hasAttribute(nonexhaustive)
@nonexhaustive
#endif
public enum BokbokError: LocalizedError, Equatable {
    /// The model has no file of this name in its folder.
    case modelMissing(file: String)
    /// A file of the model is damaged. The message says which and why. If the model was downloaded, delete it with
    /// `deleteDownload`, and download it again. Usually opening the model throws this, but some damage
    /// shows only when it speaks.
    case modelDamaged(String)
    /// The model has no voice of this name, or this is not how to write a mix of voices.
    case unknownVoice(String)
    /// The speed is not in 0.7 to 4.
    case speedOutOfRange(Float)
    /// The system stopped the sound: on iOS for example for a call, or because the headphones were unplugged. With
    /// ``InterruptionBehavior/pause``, the speech pauses instead.
    case interrupted
    /// A newer call of `speak`, `stream` or `save` took over. See ``BokbokTTS`` and ``ChatterboxTTS``.
    case replaced
    /// The engine has been closed.
    case closed
    /// The sound could not be played.
    case audioOutput(String)
    /// The model could not be downloaded.
    case download(String)
    /// A file could not be written or deleted: that of `save`, a voice, or those of a model.
    case storage(String)
    /// No voice can be made from the recording. The message says why, such as that it is too short. See
    /// ``ChatterboxCloningFiles/makeVoice(samples:sampleRate:name:to:)``.
    case recording(String)
    /// The ``Accelerator`` that was asked for cannot do the work on this device, or failed in the middle of a text, and
    /// the CPU may not take over. To go on, call ``BokbokTTS/use(_:)``, for example with ``Accelerator/cpu``.
    case acceleratorFailed(String)
    /// Anything else that the library reports, also when the system lacks something to open a model.
    case engine(String)

    public var errorDescription: String? {
        switch self {
        case .modelMissing(let file): "The model file \(file) is missing."
        case .modelDamaged(let message): "The model is damaged: \(message)"
        case .unknownVoice(let mix) where mix.contains { ":+".contains($0) }:
            "There is no voice “\(mix)”. A mix looks like “a+b”, or like “a:70+b:30” with numbers from 0.001 to 1000."
        case .unknownVoice(let name): "There is no voice “\(name)”."
        case .speedOutOfRange(let speed): "The speed \(speed) is not between 0.7 and 4."
        case .interrupted: "The speech was interrupted."
        case .replaced: "A newer text took over."
        case .closed: "The speech engine has been closed."
        case .audioOutput(let message): "The sound could not be played: \(message)"
        case .download(let message): "The model could not be downloaded: \(message)"
        case .storage(let message): "A file could not be written or deleted: \(message)"
        case .recording(let message): "No voice can be made from this recording: \(message)"
        case .acceleratorFailed(let message): "The GPU cannot do the work: \(message)"
        case .engine(let message): "The speech engine failed: \(message)"
        }
    }
}
