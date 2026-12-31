/// How freely ``ChatterboxTTS`` chooses among the ways to say a text. The defaults are the original's. Far from them,
/// it can stumble, repeat itself or lose its way.
public struct ChatterboxSampling: Sendable, Equatable {
    /// 0.01 to 100: higher is livelier and less certain.
    public var temperature: Float
    /// Above 0, up to 1: it chooses among the likeliest sounds that together have this probability.
    public var topP: Float
    /// At least 1: it chooses among so many of the likeliest sounds.
    public var topK: Int
    /// 0.01 to 100: above 1, what was said before becomes less likely.
    public var repetitionPenalty: Float

    /// Values that are out of range are allowed here: speaking with them throws ``BokbokError/engine(_:)``.
    public init(temperature: Float = 0.8, topP: Float = 0.95, topK: Int = 1000, repetitionPenalty: Float = 1.2) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.repetitionPenalty = repetitionPenalty
    }
}
