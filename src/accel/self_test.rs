//! Whether a backend computes the right things.
use super::{Backend, TextBackend};
use crate::check;
use crate::error::Result;
use crate::model::{Bert, CoreInputs, DecoderInputs, VocoderCore, BINS, STEPS_PER_FRAME, STYLE_LEN};
use crate::runtime::Runtime;
use crate::tensor::Tensor;

/// How many tokens to try a text model with. No multiple of anything in the shaders.
pub const SELF_TEST_TOKENS: usize = 7;

/// Like [`sound`], on a few tokens.
pub fn text(backend: &mut dyn TextBackend, bert: &Bert) -> Result<()> {
    /// In dB. Working GPUs reach 50 and more.
    const MIN_RATIO: f64 = 35.0;
    let rt = &mut Runtime::new(1)?;
    let tokens: [usize; SELF_TEST_TOKENS] = std::array::from_fn(|i| i % bert.config.vocabulary);
    let x = bert.embed(rt, &tokens);
    backend.start_text(rt, &x)?;
    let found = backend.finish_text(rt)?;
    let ratio = signal_to_noise(&bert.layers(rt, x), &found);
    let correct = ratio >= MIN_RATIO;
    check!(correct, "the GPU computes wrong results for text ({ratio:.0} dB)");
    Ok(())
}

/// Compares a backend with the CPU on a tenth of a second of made-up speech. There are more kinds of GPUs and
/// drivers than anyone can try, and some have bugs; better slow than noise.
pub fn sound(backend: &mut dyn Backend, core: &VocoderCore) -> Result<()> {
    const FRAMES: usize = 4;
    /// In dB. Working GPUs reach 40 and more.
    const MIN_RATIO: f64 = 25.0;
    let rt = &mut Runtime::new(1)?;
    let inputs = made_up_inputs(rt, core, FRAMES, 1);
    let style = vec![0.1; STYLE_LEN / 2];
    backend.start(rt, core, &inputs, &style)?;
    let found = backend.finish(rt)?;
    let expected = core.run(rt, inputs, &style);
    let ratio = signal_to_noise(&expected, &found);
    // False for a ratio that is not a number.
    let correct = ratio >= MIN_RATIO;
    check!(correct, "the GPU computes wrong results ({ratio:.0} dB)");
    Ok(())
}

/// Noise with the shape and roughly the size of the real thing.
pub fn made_up_inputs(rt: &Runtime, core: &VocoderCore, frames: usize, seed: u32) -> CoreInputs {
    let mut state = seed;
    let mut random = move || {
        // The constants of Numerical Recipes. The upper bits are random enough.
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 23) as f32 - 1.0
    };
    let [front, next] = [&core.decoder.encode, &core.decoder.decode[0]].map(|block| block.conv1.singles().in_channels);
    let mut noise = |channels| {
        Tensor::from_rows(&rt.scratch, channels, frames, |_, row| row.iter_mut().for_each(|x| *x = random()))
    };
    let front = noise(front);
    let skip = noise(next - core.decoder.encode.conv2.singles().out_channels);
    let excitation = Tensor::from_rows(&rt.scratch, 2 * BINS, STEPS_PER_FRAME * frames + 1, |c, row| {
        // Magnitudes, then phases.
        row.iter_mut().for_each(|x| *x = if c < BINS { random().abs() } else { 3.0 * random() });
    });
    CoreInputs::new(rt, DecoderInputs { front, skip }, excitation)
}

/// In dB. Not a number if either is not finite.
pub fn signal_to_noise(expected: &Tensor, found: &Tensor) -> f64 {
    let (mut signal, mut noise) = (0.0, f64::MIN_POSITIVE);
    for (&x, &y) in expected.rows().flatten().zip(found.rows().flatten()) {
        signal += f64::from(x).powi(2);
        noise += (f64::from(x) - f64::from(y)).powi(2);
    }
    10.0 * (signal / noise).log10()
}
