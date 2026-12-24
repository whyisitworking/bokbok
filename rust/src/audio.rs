//! From the network's samples to something to play.
use std::ops::Range;

/// Samples per second.
pub const SAMPLE_RATE: usize = 24_000;

/// Longest fade at each end, in samples: 5 ms.
const MAX_FADE: usize = 120;

/// Trims the silent padding tokens, clips to [-1, 1] and fades both ends, in place. Returns the part of `samples`
/// to play.
///
/// For KittenTTS only: Kokoro speaks into its padding, so play what it makes as it is.
///
/// `keep_start` leaves the leading silence, as wanted for the first chunk of a text. Identical to what the
/// KittenTTS Python package does to each chunk, but for NaN, which becomes silence here. The nano network overflows to
/// NaN in some very long pauses, in PyTorch too.
pub fn postprocess(samples: &mut [f32], durations: &[i32], keep_start: bool) -> Range<usize> {
    let (&[first, ..], &[.., last]) = (durations, durations) else { return 0..0 };
    let len = samples.len();
    let frames: i64 = durations.iter().map(|&n| i64::from(n)).sum();
    let per_frame = ((len as f64 / frames.max(1) as f64).round_ties_even() as usize).max(1);
    // One frame of the padding stays on each side.
    let padding = |frames: i32| (frames.max(1) - 1) as usize * per_frame;
    let lead = if keep_start { 0 } else { padding(first) };
    let trail = padding(last);
    let range = if lead + trail + per_frame < len { lead..len - trail } else { 0..len };

    make_playable(&mut samples[range.clone()]);
    range
}

/// The part of `samples` to play if only 0.15 s of the silence at the start, or at the end, is wanted. Kokoro is silent
/// for up to 2 s around what it says, at low speed: a good pause between sentences, but too long within one.
pub(crate) fn shorten_silence(samples: &[f32], [at_start, at_end]: [bool; 2]) -> Range<usize> {
    const KEPT: usize = SAMPLE_RATE * 15 / 100;
    let is_heard = |x: &f32| x.abs() > 0.003; // -50 dB
    let (Some(first), Some(last)) = (samples.iter().position(is_heard), samples.iter().rposition(is_heard)) else {
        return 0..samples.len();
    };
    let start = if at_start { first.saturating_sub(KEPT) } else { 0 };
    start..if at_end { samples.len().min(last + 1 + KEPT) } else { samples.len() }
}

/// Clips to [-1, 1] and fades both ends. NaN becomes silence.
pub(crate) fn make_playable(speech: &mut [f32]) {
    speech.iter_mut().for_each(|x| *x = if x.is_nan() { 0.0 } else { x.clamp(-1.0, 1.0) });
    fade(speech);
}

/// Linear ramps from and to silence.
fn fade(speech: &mut [f32]) {
    let len = MAX_FADE.min(speech.len() / 8);
    let end = speech.len() - len;
    for i in 0..len {
        // A ramp of one step is just its start, as in `np.linspace`.
        let position = if len > 1 { i as f64 / (len - 1) as f64 } else { 0.0 };
        speech[i] *= position as f32;
        speech[end + i] *= (1.0 - position) as f32;
    }
}

/// The contents of a WAV file with these samples: mono, 16 bits.
///
/// The format counts bytes in 32 bits, enough for 24 hours. After that the header states the most it can.
pub fn wav(samples: &[f32]) -> Vec<u8> {
    const BYTES_PER_SAMPLE: u32 = 2;
    let data_len = samples.len().saturating_mul(BYTES_PER_SAMPLE as usize);
    let data_len = u32::try_from(data_len).unwrap_or(u32::MAX).min(u32::MAX - 36);
    let mut file = Vec::with_capacity(44 + data_len as usize);
    file.extend(b"RIFF");
    file.extend((36 + data_len).to_le_bytes());
    file.extend(b"WAVEfmt ");
    file.extend(16u32.to_le_bytes());
    file.extend(1u16.to_le_bytes()); // PCM
    file.extend(1u16.to_le_bytes()); // channels
    file.extend((SAMPLE_RATE as u32).to_le_bytes());
    file.extend((SAMPLE_RATE as u32 * BYTES_PER_SAMPLE).to_le_bytes());
    file.extend((BYTES_PER_SAMPLE as u16).to_le_bytes());
    file.extend(16u16.to_le_bytes()); // bits per sample
    file.extend(b"data");
    file.extend(data_len.to_le_bytes());
    file.extend(samples.iter().flat_map(|x| ((x * 32767.0).round() as i16).to_le_bytes()));
    file
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trims_padding_and_fades() {
        let mut samples = vec![2.0; 600 * 10];
        let range = postprocess(&mut samples, &[3, 5, 2], false);
        assert_eq!(range, 1200..5400);
        let speech = &samples[range];
        assert_eq!((speech[0], speech[500], *speech.last().unwrap()), (0.0, 1.0, 0.0));
    }

    #[test]
    fn invalid_samples_become_playable() {
        let mut samples = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5];
        postprocess(&mut samples, &[1], true);
        assert_eq!(samples, [0.0, 1.0, -1.0, 0.5]);
    }

    #[test]
    fn keeps_short_or_empty_audio_whole() {
        assert_eq!(postprocess(&mut [0.5; 600], &[1], false), 0..600);
        assert_eq!(postprocess(&mut [], &[1, 1], false), 0..0);
        assert_eq!(postprocess(&mut [0.5; 10], &[], false), 0..0);
    }

    #[test]
    fn silence_is_shortened_only_where_wanted() {
        let mut samples = vec![0.001; 30_000];
        samples[10_000..20_000].fill(-0.5);
        assert_eq!(shorten_silence(&samples, [false, false]), 0..30_000);
        assert_eq!(shorten_silence(&samples, [true, false]), 6_400..30_000);
        assert_eq!(shorten_silence(&samples, [false, true]), 0..23_600);
        assert_eq!(shorten_silence(&samples[8_000..22_000], [true, true]), 0..14_000);
        assert_eq!(shorten_silence(&[0.0; 5], [true, true]), 0..5);
    }
}
