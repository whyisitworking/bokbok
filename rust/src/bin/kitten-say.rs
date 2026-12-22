//! Speaks English text into a 16-bit WAV file.
use kitten_tts::audio::{postprocess, SAMPLE_RATE};
use kitten_tts::fe::Frontend;
use kitten_tts::{Chunk, Model, Precision, Synthesizer, Voices};
use std::error::Error;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

const USAGE: &str = "usage: kitten-say MODEL.ktw VOICES.ktv FRONTEND.ktf TEXT OUT.wav \
[--voice NAME] [--speed S] [--threads N] [--precision fp32|fp16|fast] [--seed N]";

/// Silence between chunks, as in the KittenTTS Python package.
const GAP_SECONDS: f64 = 0.15;

struct Options {
    files: [String; 3],
    text: String,
    output: String,
    voice: Option<String>,
    speed: f32,
    threads: usize,
    precision: Precision,
    seed: u64,
}

impl Options {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, Box<dyn Error>> {
        let mut positional = Vec::new();
        let (mut voice, mut speed, mut threads, mut precision, mut seed) = (None, 1.0, 4, Precision::Exact, 0);
        while let Some(arg) = args.next() {
            let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
            match arg.as_str() {
                "--voice" => voice = Some(value()?),
                "--speed" => speed = value()?.parse()?,
                "--threads" => threads = value()?.parse()?,
                "--seed" => seed = value()?.parse()?,
                "--precision" => precision = value()?.parse()?,
                option if option.starts_with("--") => return Err(format!("unknown option {option}").into()),
                _ => positional.push(arg),
            }
        }
        let [model, voices, frontend, text, output] = positional.try_into().map_err(|_| USAGE)?;
        Ok(Self { files: [model, voices, frontend], text, output, voice, speed, threads, precision, seed })
    }
}

fn run(options: &Options) -> Result<(), Box<dyn Error>> {
    let start = Instant::now();
    let [model, voices, frontend] = &options.files;
    let mut synthesizer = Synthesizer::new(Arc::new(Model::load(model)?), options.threads)?;
    synthesizer.set_precision(options.precision);
    synthesizer.set_seed(options.seed);
    let voices = Voices::load(voices)?;
    let mut frontend = Frontend::load(frontend)?;
    let voice = options.voice.as_deref().or_else(|| voices.names().next()).ok_or("the voices file is empty")?;
    let loaded = start.elapsed();

    let start = Instant::now();
    let speech = frontend.run(options.text.as_bytes())?;
    let phonemized = start.elapsed();
    let chunks = speech.tokens.iter().map(|tokens| Ok(Chunk { tokens, style: voices.style(voice, tokens.len())? }));
    let chunks = chunks.collect::<kitten_tts::error::Result<Vec<_>>>()?;

    let mut samples: Vec<f32> = Vec::new();
    let mut first_audio = None;
    synthesizer.synthesize_batch(&chunks, options.speed, |i, mut audio| {
        first_audio.get_or_insert_with(|| start.elapsed());
        if i > 0 {
            samples.resize(samples.len() + (GAP_SECONDS * SAMPLE_RATE as f64) as usize, 0.0);
        }
        let playable = postprocess(&mut audio.samples, &audio.durations, i == 0);
        samples.extend_from_slice(&audio.samples[playable]);
        true
    })?;
    let total = start.elapsed();
    std::fs::write(&options.output, wav(&samples))?;

    speech.chunks.iter().for_each(|phonemes| eprintln!("{phonemes}"));
    let seconds = samples.len() as f64 / SAMPLE_RATE as f64;
    println!(
        "voice {voice}, {seconds:.2} s of audio | load {loaded:.0?}, front end {phonemized:.1?}, total {total:.0?} \
         ({:.3} x real time), first audio after {:.0?}",
        total.as_secs_f64() / seconds,
        first_audio.unwrap_or(total),
    );
    Ok(())
}

/// A mono 16-bit PCM file.
fn wav(samples: &[f32]) -> Vec<u8> {
    const BYTES_PER_SAMPLE: u32 = 2;
    let data_len = samples.len() as u32 * BYTES_PER_SAMPLE;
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

fn main() -> ExitCode {
    match Options::parse(std::env::args().skip(1)).and_then(|options| run(&options)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
