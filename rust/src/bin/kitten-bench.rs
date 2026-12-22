//! Times synthesis of the inputs in a `.ktin` file, and can save the audio for grading.
//!
//! Such files hold tokens, styles and noise of known results; `engine/tools/run_engine.py` makes them, and turns
//! the `.ktout` files written here into something to grade.
//!
//! ```text
//! .ktin:  "KTIN" u32 cases, then for each: u32 length, name, u32 tokens, i32 token.., f32 style[256], f32 speed,
//!         u64 noise values, f32 noise..
//! .ktout: "KTOU" u32 cases, then for each: u32 tokens, i32 duration.., u64 samples, f32 sample..
//! ```
use kitten_oxide::audio::SAMPLE_RATE;
use kitten_oxide::{Accelerator, Audio, Chunk, Model, Precision, Synthesizer, STYLE_LEN};
use std::error::Error;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

const USAGE: &str = "usage: kitten-bench MODEL.ktw CASES.ktin [--threads N] [--reps R] [--pin CPU,CPU..] \
[--precision fp32|fp16|fast] [--accelerator cpu|gpu] [--out FILE.ktout] [--profile] [--batch]";

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Case {
    name: String,
    tokens: Vec<i32>,
    style: [f32; STYLE_LEN],
    speed: f32,
    noise: Vec<f32>,
}

impl Case {
    fn chunk(&self) -> Chunk<'_> {
        Chunk { tokens: &self.tokens, style: &self.style }
    }
}

/// Takes little-endian values off the front of a file.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, count: usize) -> Result<&'a [u8]> {
        let (bytes, rest) = self.0.split_at_checked(count).ok_or("truncated .ktin file")?;
        self.0 = rest;
        Ok(bytes)
    }

    fn words<T>(&mut self, count: usize, from_bytes: fn([u8; 4]) -> T) -> Result<Vec<T>> {
        let bytes = self.bytes(count.checked_mul(4).ok_or("bad count")?)?;
        Ok(bytes.as_chunks().0.iter().map(|&word| from_bytes(word)).collect())
    }

    fn size(&mut self) -> Result<usize> {
        Ok(self.words(1, u32::from_le_bytes)?[0] as usize)
    }

    fn long_size(&mut self) -> Result<usize> {
        let bytes = self.bytes(8)?.try_into()?;
        Ok(usize::try_from(u64::from_le_bytes(bytes))?)
    }

    fn case(&mut self) -> Result<Case> {
        let name = self.size()?;
        let name = String::from_utf8_lossy(self.bytes(name)?).into_owned();
        let tokens = self.size()?;
        let tokens = self.words(tokens, i32::from_le_bytes)?;
        let style = self.words(STYLE_LEN, f32::from_le_bytes)?.try_into().map_err(|_| "bad style")?;
        let speed = self.words(1, f32::from_le_bytes)?[0];
        let noise = self.long_size()?;
        Ok(Case { name, tokens, style, speed, noise: self.words(noise, f32::from_le_bytes)? })
    }
}

fn read_cases(path: &str) -> Result<Vec<Case>> {
    let file = std::fs::read(path)?;
    let mut reader = Reader(&file);
    if reader.bytes(4)? != b"KTIN" {
        return Err("not a .ktin file".into());
    }
    (0..reader.size()?).map(|_| reader.case()).collect()
}

fn write_results(path: &str, results: &[Audio]) -> std::io::Result<()> {
    let mut file = b"KTOU".to_vec();
    file.extend((results.len() as u32).to_le_bytes());
    for Audio { samples, durations } in results {
        file.extend((durations.len() as u32).to_le_bytes());
        file.extend(durations.iter().flat_map(|n| n.to_le_bytes()));
        file.extend((samples.len() as u64).to_le_bytes());
        file.extend(samples.iter().flat_map(|x| x.to_le_bytes()));
    }
    std::fs::write(path, file)
}

fn seconds(audio: &Audio) -> f64 {
    audio.samples.len() as f64 / SAMPLE_RATE as f64
}

fn median(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// Runs `f` once to warm up and then `reps` times; returns the last result and the median time in seconds.
fn time<T>(reps: usize, mut f: impl FnMut() -> Result<T>) -> Result<(T, f64)> {
    let mut last = f()?;
    let mut times = Vec::new();
    for _ in 0..reps.max(1) {
        let start = Instant::now();
        last = f()?;
        times.push(start.elapsed().as_secs_f64());
    }
    Ok((last, median(times)))
}

/// Every case by itself.
fn bench_cases(synthesizer: &mut Synthesizer, cases: &[Case], reps: usize) -> Result<Vec<Audio>> {
    println!("{:16} {:>6} {:>8} {:>9} {:>8} {:>8}", "case", "tokens", "audio s", "median ms", "x real", "peak MB");
    let (mut results, mut stages) = (Vec::new(), Vec::<(&str, f64)>::new());
    let (mut total_audio, mut total_time) = (0.0, 0.0);
    for case in cases {
        let (audio, time) = time(reps, || {
            if !case.noise.is_empty() {
                synthesizer.set_test_noise(case.noise.clone());
            }
            Ok(synthesizer.synthesize(case.chunk(), case.speed)?)
        })?;
        let (length, peak) = (seconds(&audio), synthesizer.peak_bytes() as f64 / 1e6);
        println!(
            "{:16} {:6} {length:8.2} {:9.1} {:8.4} {peak:8.1}",
            case.name,
            case.tokens.len(),
            time * 1e3,
            time / length
        );
        for &(stage, ms) in synthesizer.stage_times() {
            match stages.iter_mut().find(|(name, _)| *name == stage) {
                Some((_, total)) => *total += ms,
                None => stages.push((stage, ms)),
            }
        }
        total_audio += length;
        total_time += time;
        results.push(audio);
    }
    println!("total: {:.4} x real time over {total_audio:.1} s of audio", total_time / total_audio);
    let all: f64 = stages.iter().map(|(_, ms)| ms).sum();
    for (stage, ms) in stages {
        println!("  {stage:18} {ms:8.1} ms {:5.1}%", 100.0 * ms / all);
    }
    Ok(results)
}

/// All cases as one text: chunk by chunk, against the overlapped batch.
fn bench_batch(synthesizer: &mut Synthesizer, cases: &[Case], reps: usize) -> Result<()> {
    let chunks: Vec<_> = cases.iter().map(Case::chunk).collect();
    let (one_by_one, sequential) = time(reps, || {
        synthesizer.set_seed(7);
        Ok(chunks
            .iter()
            .map(|&chunk| synthesizer.synthesize(chunk, 1.0))
            .collect::<std::result::Result<Vec<_>, _>>()?)
    })?;
    let (batch, batched) = time(reps, || {
        synthesizer.set_seed(7);
        let mut results = Vec::new();
        synthesizer.synthesize_batch(&chunks, 1.0, |_, audio| {
            results.push(audio);
            true
        })?;
        Ok(results)
    })?;
    if batch != one_by_one {
        return Err("batched audio differs".into());
    }
    let audio: f64 = batch.iter().map(seconds).sum();
    println!(
        "{} chunks, {audio:.1} s: one by one {:.4}, batch {:.4} x real time, {:.2} times faster, same audio",
        chunks.len(),
        sequential / audio,
        batched / audio,
        sequential / batched
    );
    Ok(())
}

fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let (mut positional, mut threads, mut reps, mut output, mut batch) = (Vec::new(), 4, 3, None, false);
    let (mut cpus, mut precision, mut profile) = (Vec::new(), Precision::Exact, false);
    let mut accelerator = Accelerator::Cpu;
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--threads" => threads = value()?.parse()?,
            "--reps" => reps = value()?.parse()?,
            "--pin" => cpus = value()?.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?,
            "--out" => output = Some(value()?),
            "--batch" => batch = true,
            "--profile" => profile = true,
            "--precision" => precision = value()?.parse()?,
            "--accelerator" => accelerator = value()?.parse()?,
            option if option.starts_with("--") => return Err(format!("unknown option {option}").into()),
            _ => positional.push(arg),
        }
    }
    let [model, cases] = <[String; 2]>::try_from(positional).map_err(|_| USAGE)?;
    let cases = read_cases(&cases)?;
    let mut synthesizer = Synthesizer::new(Arc::new(Model::load(&model)?), threads)?;
    synthesizer.pin(&cpus)?;
    synthesizer.set_precision(precision);
    synthesizer.set_profiling(profile);
    let start = Instant::now();
    synthesizer.set_accelerator(accelerator)?;
    let ready = start.elapsed().as_secs_f64() * 1e3;
    println!("{threads} threads, {:?}, {accelerator:?} ready in {ready:.0} ms", synthesizer.precision());
    let results = if batch {
        bench_batch(&mut synthesizer, &cases, reps)?;
        Vec::new()
    } else {
        bench_cases(&mut synthesizer, &cases, reps)?
    };
    if synthesizer.accelerator() != accelerator {
        return Err(format!("{accelerator:?} failed on the way").into());
    }
    if let Some(path) = output.filter(|_| !batch) {
        write_results(&path, &results)?;
    }
    if let Some(peak) = std::fs::read_to_string("/proc/self/status").ok().as_deref().and_then(peak_memory) {
        println!("peak resident memory {peak}");
    }
    Ok(())
}

fn peak_memory(status: &str) -> Option<&str> {
    status.lines().find_map(|line| line.strip_prefix("VmHWM:")).map(str::trim)
}

fn main() -> ExitCode {
    match run(std::env::args().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
