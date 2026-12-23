//! Speaks English text into a 16-bit WAV file.
use kitten_oxide::{audio, Builder, KittenTts, Utterance, SAMPLE_RATE};
use std::error::Error;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "usage: kitten-say MODEL TEXT OUT.wav \
[--voice NAME] [--speed S] [--threads N] [--precision fp32|fp16|fast] \
[--accelerator cpu|gpu] [--seed N] [--words]
MODEL is a path like models/nano, for models/nano.ktw and the files next to it.
--words lists when each word is heard, in seconds, with the text it was written as";

struct Options {
    model: String,
    text: String,
    utterance: Utterance,
    output: String,
    builder: Builder,
    lists_words: bool,
}

impl Options {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, Box<dyn Error>> {
        let mut positional = Vec::new();
        let (mut voice, mut speed, mut builder) = (None, 1.0, KittenTts::builder().threads(4));
        let mut lists_words = false;
        while let Some(arg) = args.next() {
            let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
            match arg.as_str() {
                "--words" => lists_words = true,
                "--voice" => voice = Some(value()?),
                "--speed" => speed = value()?.parse()?,
                "--threads" => builder = builder.threads(value()?.parse()?),
                "--seed" => builder = builder.seed(value()?.parse()?),
                "--accelerator" => builder = builder.accelerator(value()?.parse()?),
                "--precision" => builder = builder.precision(value()?.parse()?),
                option if option.starts_with("--") => return Err(format!("unknown option {option}").into()),
                _ => positional.push(arg),
            }
        }
        let [model, text, output] = positional.try_into().map_err(|_| USAGE)?;
        let mut utterance = Utterance::new(&text).speed(speed);
        if let Some(voice) = voice {
            utterance = utterance.voice(voice);
        }
        Ok(Self { model, text, utterance, output, builder, lists_words })
    }
}

fn run(options: Options) -> Result<(), Box<dyn Error>> {
    let start = Instant::now();
    let Options { model, text, utterance, output, builder, lists_words } = options;
    let mut tts = builder.open(model)?;
    let loaded = start.elapsed();

    let start = Instant::now();
    let mut first_sound = None;
    let (mut samples, mut words) = (Vec::new(), Vec::new());
    for speech in tts.stream(utterance)? {
        let speech = speech?;
        words.extend_from_slice(speech.words());
        samples.extend(speech.into_samples());
        first_sound.get_or_insert_with(|| start.elapsed());
    }
    let total = start.elapsed();
    std::fs::write(output, audio::wav(&samples))?;

    for word in words.iter().filter(|_| lists_words) {
        let (start, end) = (word.start().as_secs_f64(), word.end().as_secs_f64());
        println!("{start:7.3} {end:7.3}  {}\t{}", word.text(), &text[word.source()]);
    }
    let seconds = samples.len() as f64 / SAMPLE_RATE as f64;
    println!(
        "{seconds:.2} s of speech in {total:.0?} ({:.3} x real time), first sound after {:.0?}, loaded in {loaded:.0?}, {:?}",
        total.as_secs_f64() / seconds,
        first_sound.unwrap_or(total),
        tts.accelerator(),
    );
    Ok(())
}

fn main() -> ExitCode {
    match Options::parse(std::env::args().skip(1)).and_then(run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
