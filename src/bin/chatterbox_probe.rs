//! Speaks with Chatterbox into a WAV file, for the comparisons in `reference/chatterbox`.
use bokbok::{allocated_bytes, audio, Accelerator, ChatterboxMethod, ChatterboxSampling, ChatterboxTts, SAMPLE_RATE};
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::Write;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const USAGE: &str =
    "usage: chatterbox_probe MODEL TEXT OUT.wav [--voice NAME] [--voices FILE.cbv] [--method fast|balanced|original] [--seed N] \
[--temperature X] [--threads N] [--together N] [--gpu] [--allow-cpu] [--words] [--profile] [--dump FILE] [--noise N] \
[--cache FOLDER] [--repeat N] [--tokens FILE] [--cpus LIST] [--memory] [--pitch HZ] [--watermark]
MODEL is a path like models/chatterbox_nano or models/chatterbox_turbo, for its files .ktw and .cbv. --voices has other voices than those of the .cbv.
With --gpu it is an error if the CPU makes the sound of any piece, unless --allow-cpu is given.
--together has the language model speak so many pieces side by side, 1 to 8.
--noise has the CPU's vocoder use other noise.
--dump writes, as JSON, what the model said for every piece, when its words are heard and what made the sound.
--tokens speaks what a file says instead of choosing: a line for every piece, text tokens, a bar and speech tokens, all
separated by spaces. TEXT is ignored then. --dump writes both kinds of tokens.
--cpus 7,6,4,5 fixes the language model's threads to the first half of the CPUs and the sound part's to the second.
--watermark marks the speech, which this program does not do by itself, to compare it with the original.
--pitch gives the GPU's sound this pitch, to measure what that takes.
--memory prints the most memory that was in use at once, and when. Only on Linux and Android.";

#[derive(Default)]
struct Options {
    positional: Vec<String>,
    voice: Option<String>,
    voices: Option<String>,
    method: ChatterboxMethod,
    seed: u64,
    temperature: Option<f32>,
    threads: Option<usize>,
    together: Option<usize>,
    gpu: bool,
    allow_cpu: bool,
    words: bool,
    profile: bool,
    dump: Option<String>,
    noise: Option<u64>,
    cache: Option<String>,
    repeat: Option<usize>,
    tokens: Option<String>,
    cpus: Vec<usize>,
    memory: bool,
    pitch: Option<f32>,
    watermark: bool,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Options, Box<dyn Error>> {
    let mut options = Options::default();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--voice" => options.voice = Some(value()?),
            "--voices" => options.voices = Some(value()?),
            "--method" => {
                options.method = match value()?.as_str() {
                    "fast" => ChatterboxMethod::Fast,
                    "balanced" => ChatterboxMethod::Balanced,
                    "original" => ChatterboxMethod::Original,
                    other => return Err(format!("unknown method {other}").into()),
                }
            }
            "--seed" => options.seed = value()?.parse()?,
            "--temperature" => options.temperature = Some(value()?.parse()?),
            "--threads" => options.threads = Some(value()?.parse()?),
            "--together" => options.together = Some(value()?.parse()?),
            "--gpu" => options.gpu = true,
            "--allow-cpu" => options.allow_cpu = true,
            "--words" => options.words = true,
            "--profile" => options.profile = true,
            "--dump" => options.dump = Some(value()?),
            "--noise" => options.noise = Some(value()?.parse()?),
            "--cache" => options.cache = Some(value()?),
            "--repeat" => options.repeat = Some(value()?.parse()?),
            "--tokens" => options.tokens = Some(value()?),
            "--cpus" => options.cpus = value()?.split(',').map(str::parse).collect::<Result<_, _>>()?,
            "--memory" => options.memory = true,
            "--watermark" => options.watermark = true,
            "--pitch" => options.pitch = Some(value()?.parse()?),
            option if option.starts_with("--") => return Err(format!("unknown option {option}").into()),
            _ => options.positional.push(arg),
        }
    }
    Ok(options)
}

type Script = Vec<(Vec<u32>, Vec<u32>)>;

fn script(path: &str) -> Result<Script, Box<dyn Error>> {
    let ids = |part: &str| part.split_whitespace().map(str::parse).collect::<Result<Vec<u32>, _>>();
    let text = std::fs::read_to_string(path)?;
    text.lines()
        .map(|line| {
            let (text, said) = line.split_once('|').ok_or("a line without a bar")?;
            Ok((ids(text)?, ids(said)?))
        })
        .collect()
}

/// Memory of the process, and what it is doing.
#[derive(Default)]
struct Watch {
    doing: Mutex<String>,
    stop: AtomicBool,
}

impl Watch {
    fn note(&self, doing: impl Into<String>) {
        *self.doing.lock().unwrap() = doing.into();
    }

    /// The memory of this process, in bytes, also what was swapped out. Without the mapped model, which the system can
    /// drop at any time. None where the system does not tell.
    fn own_bytes() -> Option<usize> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let own = status.lines().filter(|line| line.starts_with("RssAnon:") || line.starts_with("VmSwap:"));
        own.map(|line| line.split_whitespace().nth(1)?.parse::<usize>().ok()).sum::<Option<usize>>().map(|kb| kb << 10)
    }

    /// Looks every 20 ms. Returns the most of both kinds together, their parts, and what was going on.
    fn run(&self) -> (usize, usize, String) {
        let mut most = (0, 0, "not known on this system".to_owned());
        while !self.stop.load(Ordering::Relaxed) {
            let gpu = allocated_bytes();
            if let Some(own) = Self::own_bytes().filter(|own| own + gpu > most.0 + most.1) {
                most = (own, gpu, self.doing.lock().unwrap().clone());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        most
    }
}

fn run(options: Options) -> Result<(), Box<dyn Error>> {
    let watch = Watch::default();
    if !options.memory {
        return speak(options, &watch);
    }
    std::thread::scope(|scope| {
        let watching = scope.spawn(|| watch.run());
        let result = speak(options, &watch);
        watch.stop.store(true, Ordering::Relaxed);
        let (own, gpu, doing) = watching.join().map_err(|_| "watching the memory failed")?;
        println!(
            "highest memory {} MB: {} MB of its own and {} MB for the GPU, {doing}",
            (own + gpu) >> 20,
            own >> 20,
            gpu >> 20
        );
        result
    })
}

fn speak(options: Options, watch: &Watch) -> Result<(), Box<dyn Error>> {
    let [model, text, output] = &options.positional[..] else { return Err(USAGE.into()) };
    watch.note("opening");
    let begin = Instant::now();
    let tts = match &options.voices {
        Some(voices) => ChatterboxTts::open_files(format!("{model}.ktw"), voices)?,
        None => ChatterboxTts::open(model)?,
    };
    let mut tts = tts.method(options.method).watermark(options.watermark);
    if let Some(threads) = options.threads {
        tts = tts.threads(threads)?;
    }
    if let Some(pieces) = options.together {
        if !(1..=8).contains(&pieces) {
            return Err("--together takes 1 to 8".into());
        }
        tts.set_side_by_side(pieces);
    }
    if options.gpu {
        tts = tts.cpu_fallback(options.allow_cpu).accelerator(Accelerator::Gpu)?;
    }
    if let Some(hz) = options.pitch {
        tts.set_pitch(hz);
    }
    if let Some(folder) = &options.cache {
        tts = tts.cache_folder(folder);
    }
    if !options.cpus.is_empty() {
        let (language, sound) = options.cpus.split_at(options.cpus.len() / 2);
        if !tts.pin(language.to_vec(), sound.to_vec()) {
            return Err("the system does not let threads be fixed to CPUs".into());
        }
    }
    tts.seed(options.seed);
    if let Some(temperature) = options.temperature {
        let mut sampling = ChatterboxSampling::default();
        sampling.temperature = temperature;
        tts.set_sampling(sampling)?;
    }
    if let Some(noise) = options.noise {
        tts.set_noise(noise);
    }
    let voice = options.voice.unwrap_or_else(|| tts.voices()[0].clone());
    let opened = begin.elapsed();
    watch.note("preparing the voice");
    tts.prepare(&voice)?;
    let prepared = begin.elapsed() - opened;
    tts.set_profiling(options.profile);

    let script = options.tokens.as_deref().map(script).transpose()?;
    println!("opened in {opened:.0?}, voice in {prepared:.0?}");
    let (mut dump, mut by_cpu) = (Vec::new(), 0);
    for round in 0..options.repeat.unwrap_or(1) {
        dump.clear();
        let begin = Instant::now();
        let mut samples = Vec::new();
        // When each piece was ready, and how long it is.
        let mut pieces: Vec<(f64, f64)> = Vec::new();
        watch.note("speaking piece 0");
        let mut stream = match &script {
            Some(script) => tts.stream_tokens(script.clone())?,
            None => tts.stream(text, Some(&voice))?,
        };
        while let Some(piece) = stream.next_piece() {
            let piece = piece?;
            by_cpu += usize::from(piece.accelerator == Accelerator::Cpu);
            pieces.push((begin.elapsed().as_secs_f64(), piece.speech.duration().as_secs_f64()));
            watch.note(format!("speaking piece {}", pieces.len()));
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
                write!(line, "\"text_tokens\":{:?},", piece.text_tokens)?;
                write!(line, "\"accelerator\":\"{:?}\",", piece.accelerator)?;
                write!(line, "\"words\":[{}],\"shares\":[{}]}}", words.join(","), shares.join(","))?;
                dump.push(line);
            }
            samples.extend(piece.speech.into_samples());
        }
        drop(stream);
        let total = begin.elapsed().as_secs_f64();
        if round == 0 {
            std::fs::write(output, audio::wav(&samples))?;
        }
        let mut stages = BTreeMap::new();
        tts.stage_times().into_iter().for_each(|(stage, time)| *stages.entry(stage).or_insert(0.0) += time);
        stages.iter().for_each(|(stage, time)| println!("{time:9.1} ms  {stage}"));
        // If the speech is heard as soon as there is some: how long it has to pause, because a piece is late.
        let (mut heard, mut pauses) = (0.0, 0.0);
        for (i, &(ready, seconds)) in pieces.iter().enumerate() {
            if i > 0 && ready > heard {
                pauses += ready - heard;
            }
            heard = f64::max(heard, ready) + seconds;
        }
        let seconds = samples.len() as f64 / SAMPLE_RATE as f64;
        println!(
        "round {round}: {seconds:.2} s of speech in {total:.3} s = {:.2} x real time, {} pieces, first sound after {:.3} s, \
         pauses {pauses:.3} s, {} MB of working memory",
        seconds / total,
        pieces.len(),
        pieces.first().map_or(total, |piece| piece.0),
        tts.peak_bytes() >> 20,
    );
        if options.memory {
            let list: Vec<_> = pieces.iter().map(|(ready, seconds)| format!("{ready:.2}+{seconds:.1}")).collect();
            println!("  ready at and length: {}", list.join(" "));
        }
    }
    if let Some(path) = options.dump {
        std::fs::write(path, format!("[{}]\n", dump.join(",\n")))?;
    }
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
