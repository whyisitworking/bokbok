//! From the network's samples to something to play.
use std::ops::Range;

/// Samples per second.
pub const SAMPLE_RATE: usize = 24_000;

/// Longest fade at each end, in samples: 5 ms.
const MAX_FADE: usize = 120;

/// Trims the silent padding tokens, clips to [-1, 1] and fades both ends, in place. Returns the part of `samples`
/// to play.
///
/// `keep_start` leaves the leading silence, as wanted for the first chunk of a text. Identical to what the
/// KittenTTS Python package does to each chunk.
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

    let speech = &mut samples[range.clone()];
    speech.iter_mut().for_each(|x| *x = x.clamp(-1.0, 1.0));
    fade(speech);
    range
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
    fn keeps_short_or_empty_audio_whole() {
        assert_eq!(postprocess(&mut [0.5; 600], &[1], false), 0..600);
        assert_eq!(postprocess(&mut [], &[1, 1], false), 0..0);
        assert_eq!(postprocess(&mut [0.5; 10], &[], false), 0..0);
    }
}
