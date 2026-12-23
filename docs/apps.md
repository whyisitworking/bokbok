# Using the library in an app

An app ships the library and three data files. The [quick start](../README.md#quick-start) downloads
those of nano to `engine/models`; for pico, use `pico` in place of `nano` in its command. mini and Kokoro you
[convert yourself](#convert-the-models-yourself).

| File | nano | pico | mini | kokoro |
|---|---|---|---|---|
| Network weights, `<model>.ktw` | 65.4 MB | 28.4 MB | 324.6 MB | 324.6 MB |
| Voices, `<model>_en.ktv` | 5.2 MB | 2.1 MB | 5.7 MB | 14.7 MB |
| Text processing data, `en_frontend.ktf` | 24.7 MB | the same file | the same file | the same file |

Keep the three next to each other. `kt_tts_open("engine/models/nano", 2)` then finds them all.

- Text can be any length. It comes back in pieces that usually last up to 20 seconds, longer at low speed or with many pauses, but at most 76: play them one after another.
- Every step computes, so call the library from a thread of its own, not from the one that plays the sound.
- Use as many threads as the phone has fast cores. The default is 2.
- Speed goes from 0.5 to 4, and voice names ignore case.
- Ship [`THIRD_PARTY_NOTICES.md`](../engine/THIRD_PARTY_NOTICES.md) and the texts in
  [`engine/licenses`](../engine/licenses) with the app.

Rust apps use the crate directly, as in the [project README](../README.md#use-it-in-an-app).

## Captions

Every piece of speech lists its words, whichever the model. Each has the text as it is spoken, its place in the text you
gave, and when it is heard, counted from the start of the whole text:

```rust
let text = "It cost $5.";
for word in tts.synthesize(text)?.words() {
    println!("{:?} {:?} {} {}", word.start(), word.end(), word.text(), &text[word.source()]);
}
```

"$5" is spoken as two words, "five" and "dollars", and both point to it. So highlight `source()` to follow the text as
it was written, and show `text()` to caption what is said. Where a stretch of several numbers or symbols is spelled out, all
of its words point to the whole stretch.

In C, call `kt_tts_words` after `kt_tts_next`. In Kotlin, the demo's `Piece` has `words`.

The times come from the lengths that the network plans for its sounds, by the rule that Kokoro's own package uses. No
audio is analysed, so they cost next to nothing. After pauses, sounds began within about 0.05 s of them in most
of the measurements; between words that run together, there is no such check.

## Precision

| Mode | What it does |
|---|---|
| `fp32` | The standard mode, closest to the original |
| `fp16` | Computes the sound in half precision. The length of every sound stays the same |
| `fast` | Also runs the text model in int8, which can shift the length of a sound by one frame (25 ms) |

`fast` leaves out whatever the CPU has no instructions for. On Apple devices every mode runs as `fp32`, which is
quickest there. [Measurements](../engine/README.md#later-speed-work)

## GPU

On Android, the library can move the heaviest part of the work to the GPU through Vulkan. It is off by default. To use
it, [build the library](../rust/README.md#with-the-gpu) with `--features vulkan`, which adds about 0.24 MB and one dependency,
and turn it on:

```rust
use kitten_oxide::{Accelerator, KittenTts};

let mut tts = KittenTts::builder().accelerator(Accelerator::Gpu).open("engine/models/nano")?;
```

```c
kt_tts_set_accelerator(tts, KT_ACCELERATOR_GPU); /* returns the one in use from now on */
```

- **It is safe to ask for.** Where there is no suitable GPU, or if it fails in the middle of a text, the CPU does the work.
- **Do it early.** Preparing the GPU takes about 0.3 s, or up to 0.5 s in `fast` mode. Opening Kokoro
  took 1 s on a warm phone.
- **`fast` mode gains most.** There, the text model of longer pieces runs on the GPU too.
- **Try it on your phones.** It was about [twice as fast](results.md#gpu) on a Snapdragon 8 Elite, the only phone tested.
  Battery use has not been measured. iPhones and Macs stay on the CPU.

## C

Seven functions are all that most apps need. [`kitten_tts.h`](../engine/include/kitten_tts.h) describes them, and the
parts behind them for more control.

```c
#include <stdio.h>
#include "kitten_tts.h"

int main(void) {
    kt_tts *tts = kt_tts_open("engine/models/nano", 2);
    if (!tts || kt_tts_start(tts, "Hello from C.", "eleanor", 1.0f) < 0)
        return fprintf(stderr, "%s\n", kt_last_error()), 1;

    const float *samples;
    int64_t count;
    int more;
    while ((more = kt_tts_next(tts, &samples, &count)) > 0)
        fwrite(samples, sizeof *samples, count, stdout); /* 24 kHz mono */
    if (more < 0) fprintf(stderr, "%s\n", kt_last_error());
    kt_tts_free(tts);
    return more < 0;
}
```

Saved as `say.c` in the root of the repository:

```bash
cc say.c -Iengine/include -Lrust/target/release -lkitten_oxide -o say
./say > hello.f32
```

## Kotlin

The [Android demo](../examples/android) is a complete app. Its Gradle build also builds the library and puts the model
files into the app. Copy
[`KittenTts.kt`](../examples/android/app/src/main/java/com/example/kittendemo/KittenTts.kt) and
[`kitten_jni.c`](../examples/android/app/src/main/cpp/kitten_jni.c) into yours, and speaking is then, in a coroutine:

```kotlin
val tts = KittenTts.open(File(modelFolder, "nano"))
tts.speak("Hello from Kotlin.", voice = "eleanor", speed = 1f).collect { piece ->
    play(piece.samples) // 24 kHz mono
}
tts.close()
```

`speak` computes on a thread of its own, at most two pieces ahead. The library opens files by path, so copy the model
files out of the APK's assets first, as the demo does.

## Swift

The [iOS demo](../examples/ios) is a complete app. Its [module map](../examples/ios/CKittenTTS/module.modulemap) makes
the C API importable, and speaking is then:

```swift
import CKittenTTS

guard let tts = kt_tts_open("engine/models/nano", 2),
      kt_tts_start(tts, "Hello from Swift.", "eleanor", 1) == 0
else { fatalError(String(cString: kt_last_error())) }

var samples: UnsafePointer<Float>?
var count: Int64 = 0
while kt_tts_next(tts, &samples, &count) > 0 {
    let piece = Array(UnsafeBufferPointer(start: samples, count: Int(count))) // 24 kHz mono
    print(piece.count, "samples")
}
kt_tts_free(tts)
```

In an app, pass the full path of the model in the bundle, without the `.ktw`.

## Convert the models yourself

The [files on Hugging Face](https://huggingface.co/gareeeb/kitten-oxide) are KittenML's, converted by these commands.
Run them in the root of the repository to make your own. They need
[uv](https://docs.astral.sh/uv/getting-started/installation/) and about 1.2 GB of disk space.

```bash
uv venv -p 3.11 phase0/.venv
uv pip install -p phase0/.venv/bin/python -r phase0/requirements.txt
phase0/.venv/bin/python phase0/scripts/fetch_models.py --families nano
phase0/.venv/bin/python engine/tools/convert_weights.py nano
phase0/.venv/bin/python engine/tools/convert_frontend.py
```

For another model, use `pico`, `mini` or `kokoro` in place of `nano`. `convert_frontend.py` needs one of KittenML's, so for
Kokoro alone, fetch `nano` too.

## Limits

- It speaks English only. Kokoro's eight British voices are included, but read American pronunciations.
- The files on Hugging Face are only nano and pico.
- The emotion tags in KittenML's demos, such as `[joyful]`, belong to their 1.7B model and do not work with nano or pico.
- Speech arrives in pieces that usually last up to 20 seconds (76 at most), and memory grows by about
  4 MB for each second in a piece, or 12 MB with mini and Kokoro.
- There are no ready-made Android or iOS packages yet.

## Related projects

- [KittenTTS](https://github.com/KittenML/KittenTTS): the original, in Python, with more models and languages.
- [kittentts-rs](https://github.com/eugenehp/kittentts-rs) and
  [kitten_tts_rs](https://github.com/second-state/kitten_tts_rs): Rust, on ONNX Runtime. The first also covers phones
  and Windows, the second has an API server.
- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx): C++ on ONNX Runtime, with KittenTTS, Kokoro and many other models for
  phones and computers.
- [SC Kokoro](https://github.com/speech-central/sc-voices-android): an Android voice that runs Kokoro on the GPU through
  OpenCL.
- [quickwah](https://github.com/emerconn/quickwah): a Home Assistant voice assistant with its own pure-Rust engine for
  nano and pico, including x86-64 kernels.

None of these has been compared with this project on the same machine, except the original for accuracy.
