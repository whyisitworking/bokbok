import Foundation

/// Why speaking failed. Cancelling a task throws `CancellationError` instead.
public enum KittenError: LocalizedError, Equatable {
    /// The model has no file of this name in its folder.
    case modelMissing(file: String)
    /// A file of the model is damaged or cannot be read. The message says which and why.
    case modelDamaged(String)
    /// The model has no voice of this name.
    case unknownVoice(String)
    /// The speed is not in 0.5 to 4.
    case speedOutOfRange(Float)
    /// A newer request took over, or the system stopped the sound.
    case interrupted
    /// The engine has been closed.
    case closed
    /// The sound could not be played.
    case audioOutput(String)
    /// The model could not be downloaded.
    case download(String)
    /// Anything else that the library reports.
    case engine(String)

    public var errorDescription: String? {
        switch self {
        case .modelMissing(let file): "The model file \(file) is missing."
        case .modelDamaged(let message): "The model cannot be opened: \(message)"
        case .unknownVoice(let name): "There is no voice “\(name)”."
        case .speedOutOfRange(let speed): "The speed \(speed) is not between 0.5 and 4."
        case .interrupted: "The speech was interrupted."
        case .closed: "The speech engine has been closed."
        case .audioOutput(let message): "The sound could not be played: \(message)"
        case .download(let message): "The model could not be downloaded: \(message)"
        case .engine(let message): "The speech engine failed: \(message)"
        }
    }
}
