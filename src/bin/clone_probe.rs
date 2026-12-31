//! Makes a voice from a recording, to compare it with the original's `reference/chatterbox/clone.py`.
use bokbok::ChatterboxCloner;
use std::error::Error;
use std::time::Instant;

const USAGE: &str = "usage: clone_probe WEIGHTS RECORDING.wav NAME OUT.cbv
WEIGHTS is a file like models/chatterbox_nano_clone.ktw. The recording is a WAV file with samples of 16 bits or floats. On a
Mac, afconvert -f WAVE -d LEI16 makes one from other formats. Only clone your own voice, or one whose speaker agreed.";

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [weights, recording, name, out] = &arguments[..] else { return Err(USAGE.into()) };
    let (samples, rate) = read_wav(&std::fs::read(recording)?).ok_or("not a WAV file with 16 bits or floats")?;
    let begin = Instant::now();
    let mut cloner = ChatterboxCloner::open(weights)?;
    cloner.make_voice(&samples, rate, name, out)?;
    let seconds = samples.len() as f64 / f64::from(rate);
    println!("{out}: from {seconds:.1} s of sound, in {:.2} s", begin.elapsed().as_secs_f64());
    Ok(())
}

/// The mean of all channels, and the sample rate.
fn read_wav(file: &[u8]) -> Option<(Vec<f32>, u32)> {
    let mut rest = file.strip_prefix(b"RIFF")?.get(4..)?.strip_prefix(b"WAVE")?;
    let mut format = None;
    loop {
        let (id, len) = (rest.get(..4)?, u32::from_le_bytes(rest.get(4..8)?.try_into().ok()?) as usize);
        let body = &rest[8..rest.len().min(8 + len)];
        let u16_at = |at: usize| Some(u16::from_le_bytes(body.get(at..at + 2)?.try_into().ok()?));
        if id == b"fmt " {
            let rate = u32::from_le_bytes(body.get(4..8)?.try_into().ok()?);
            // An extensible format says what it is later.
            let kind = if u16_at(0)? == 0xfffe { u16_at(24)? } else { u16_at(0)? };
            format = Some((kind, usize::from(u16_at(2)?).max(1), rate, u16_at(14)?));
        } else if id == b"data" {
            let (kind, channels, rate, bits) = format?;
            let samples: Vec<f32> = match (kind, bits) {
                (1, 16) => body.as_chunks().0.iter().map(|x| f32::from(i16::from_le_bytes(*x)) / 32768.0).collect(),
                (3, 32) => body.as_chunks().0.iter().map(|x| f32::from_le_bytes(*x)).collect(),
                _ => return None,
            };
            let mean = |all: &[f32]| all.iter().sum::<f32>() / channels as f32;
            return Some((samples.chunks_exact(channels).map(mean).collect(), rate));
        }
        rest = rest.get(8 + len.next_multiple_of(2)..)?;
    }
}
