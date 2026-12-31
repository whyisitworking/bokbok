package io.github.whyisitworking.bokbok

/**
 * How freely [ChatterboxTts] chooses the sounds. The defaults are those of the original program. Far from them, the model
 * can stumble, repeat itself or lose its way.
 *
 * @property temperature 0.01 to 100. Higher is livelier and less certain.
 * @property topP Above 0, up to 1. It chooses among the likeliest sounds that together have this probability.
 * @property topK At least 1. It chooses among so many of the likeliest sounds.
 * @property repetitionPenalty 0.01 to 100. Above 1, what was said before becomes less likely.
 * @throws IllegalArgumentException If one of them is out of its range.
 */
public class ChatterboxSampling(
    public val temperature: Float = 0.8f,
    public val topP: Float = 0.95f,
    public val topK: Int = 1000,
    public val repetitionPenalty: Float = 1.2f,
) {
    init {
        // As in src/chatterbox/sampling.rs, which would complain only after the speech before has ended.
        require(temperature in 0.01f..100f) { "The temperature $temperature is not between 0.01 and 100." }
        require(topP > 0 && topP <= 1) { "topP is $topP, but has to be above 0 and up to 1." }
        require(topK >= 1) { "topK is $topK, but has to be at least 1." }
        require(repetitionPenalty in 0.01f..100f) {
            "The repetition penalty $repetitionPenalty is not between 0.01 and 100."
        }
    }
}
