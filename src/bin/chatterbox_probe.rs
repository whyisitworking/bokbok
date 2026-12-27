//! Speaks with Chatterbox Nano into a WAV file, for the comparisons in `reference/chatterbox`.
use bokbok::{audio, Accelerator, ChatterboxMethod, ChatterboxTts, SAMPLE_RATE};
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::Write;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "usage: chatterbox_probe MODEL TEXT OUT.wav [--voice NAME] [--method fast|original] [--seed N] \
[--threads N] [--gpu] [--allow-cpu] [--words] [--profile] [--dump FILE] [--noise N]
MODEL is a path like models/chatterbox_nano, for its files .ktw and .cbv.
With --gpu it is an error if the CPU makes the sound of any piece, unless --allow-cpu is given.
--noise has the CPU's vocoder use other noise.
--dump writes, as JSON, what the model said for every piece, when its words are heard and what made the sound";

#[derive(Default)]
struct Options {
    positional: Vec<String>,
    voice: Option<String>,
    original: bool,
    seed: u64,
    threads: Option<usize>,
    gpu: bool,
    allow_cpu: bool,
    words: bool,
    profile: bool,
    dump: Option<String>,
    noise: Option<u64>,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Options, Box<dyn Error>> {
    let mut options = Options::default();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--voice" => options.voice = Some(value()?),
            "--method" => {
                options.original = match value()?.as_str() {
                    "fast" => false,
                    "original" => true,
                    other => return Err(format!("unknown method {other}").into()),
                }
            }
            "--seed" => options.seed = value()?.parse()?,
            "--threads" => options.threads = Some(value()?.parse()?),
            "--gpu" => options.gpu = true,
            "--allow-cpu" => options.allow_cpu = true,
            "--words" => options.words = true,
            "--profile" => options.profile = true,
            "--dump" => options.dump = Some(value()?),
            "--noise" => options.noise = Some(value()?.parse()?),
            option if option.starts_with("--") => return Err(format!("unknown option {option}").into()),
            _ => options.positional.push(arg),
        }
    }
    Ok(options)
}

fn run(options: Options) -> Result<(), Box<dyn Error>> {
    let [model, text, output] = &options.positional[..] else { return Err(USAGE.into()) };
    let begin = Instant::now();
    let method = if options.original { ChatterboxMethod::Original } else { ChatterboxMethod::Fast };
    let mut tts = ChatterboxTts::open(model)?.method(method);
    if let Some(threads) = options.threads {
        tts = tts.threads(threads)?;
    }
    if options.gpu {
        tts = tts.accelerator(Accelerator::Gpu);
    }
    tts.seed(options.seed);
    if let Some(noise) = options.noise {
        tts.set_noise(noise);
    }
    let voice = options.voice.unwrap_or_else(|| tts.voices()[0].clone());
    let opened = begin.elapsed();
    tts.prepare(&voice)?;
    let prepared = begin.elapsed() - opened;
    tts.set_profiling(options.profile);

    let begin = Instant::now();
    let (mut first, mut samples, mut dump) = (None, Vec::new(), Vec::new());
    let mut by_cpu = 0;
    let mut stream = tts.stream(text, Some(&voice))?;
    while let Some(piece) = stream.next_piece() {
        let piece = piece?;
        by_cpu += usize::from(piece.accelerator == Accelerator::Cpu);
        first.get_or_insert_with(|| begin.elapsed());
        let mut words = Vec::new();
        for word in piece.speech.words() {
            let (start, end) = (word.start().as_secs_f64(), word.end().as_secs_f64());
            if options.words {
                println!("{start:7.3} {end:7.3}  {}", word.text());
            }
            words.push(format!("[{},{},{start:.4},{end:.4}]", word.source().start, word.source().end));
        }
        if options.dump.is_some() {
            let shares: Vec<_> = piece.shares.iter().map(|share| format!("{share:.6}")).collect();
            let mut line = String::new();
            write!(line, "{{\"start\":{:.4},", piece.speech.start().as_secs_f64())?;
            write!(line, "\"seconds\":{:.4},", piece.speech.duration().as_secs_f64())?;
            write!(line, "\"endless\":{},\"tokens\":{:?},", piece.endless, piece.tokens)?;
            write!(line, "\"accelerator\":\"{:?}\",", piece.accelerator)?;
            write!(line, "\"words\":[{}],\"shares\":[{}]}}", words.join(","), shares.join(","))?;
            dump.push(line);
        }
        samples.extend(piece.speech.into_samples());
    }
    drop(stream);
    let total = begin.elapsed();
    std::fs::write(output, audio::wav(&samples))?;
    if let Some(path) = options.dump {
        std::fs::write(path, format!("[{}]\n", dump.join(",\n")))?;
    }

    let mut stages = BTreeMap::new();
    tts.stage_times().into_iter().for_each(|(stage, time)| *stages.entry(stage).or_insert(0.0) += time);
    stages.iter().for_each(|(stage, time)| println!("{time:9.1} ms  {stage}"));
    let seconds = samples.len() as f64 / SAMPLE_RATE as f64;
    println!(
        "{seconds:.2} s of speech in {total:.0?} ({:.1} x real time), first sound after {:.0?}, opened in {opened:.0?}, \
         voice in {prepared:.0?}, {} MB of working memory",
        seconds / total.as_secs_f64(),
        first.unwrap_or(total),
        tts.peak_bytes() >> 20,
    );
    if options.gpu {
        let failure = tts.accelerator_failure().unwrap_or("no failure");
        println!("{:?} in use, {by_cpu} pieces by the CPU: {failure}", tts.accelerator_in_use());
        if (by_cpu > 0 || tts.accelerator_in_use() == Accelerator::Cpu) && !options.allow_cpu {
            return Err("the GPU did not do all of its work".into());
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match parse(std::env::args().skip(1)).and_then(run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
