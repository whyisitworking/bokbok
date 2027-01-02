# Using the library in an app

There is a package for Swift and one for Kotlin. They speak a text aloud, save it as a WAV file or return its samples,
and download the voice model if you ask them to. The speech is made on the device, in English only.

[Swift](#swift) · [Kotlin](#kotlin) · [Speaking](#speaking) · [Models](#models) · [Chatterbox Nano](#chatterbox-nano) ·
[Long texts](#long-texts) ·
[Captions](#captions) · [GPU](#gpu) · [Precision](#precision) · [C](#c) · [Convert the models
yourself](#convert-the-models-yourself) · [Pronunciation](#pronunciation-hints) · [Limits](#limits) · [Related
projects](#related-projects)

## Swift

For iOS 16.4 or macOS 13.3 and later, on Arm, with Xcode 16 or later. In Xcode, choose File > Add Package Dependencies
and enter `https://github.com/whyisitworking/bokbok`, with the rule Up to Next Minor Version. In a `Package.swift`, add
both lines:

```swift
.package(url: "https://github.com/whyisitworking/bokbok", .upToNextMinor(from: "0.2.0")) // for the package
.product(name: "Bokbok", package: "bokbok") // for the target
```

Then, in an async function:

```swift
import Bokbok

// Downloads 95 MB the first time: ask the user before.
let files = try await BokbokModel.nano.download { print($0.fraction) }
let tts = try await BokbokTTS(files)
try await tts.speak("Hello from Swift.")
```

**If the linker misses symbols such as `_bb_last_error`,** the project also builds for Intel, as release builds for the
simulator or the Mac do. The library has no Intel code, so set Excluded Architectures (`EXCLUDED_ARCHS`) of the app's
target to `x86_64`.

The [iOS demo](../examples/ios) is a complete app.

## Kotlin

For Android 8 (API 26) and later, on 64-bit Arm. It is made for Kotlin: most calls are suspending functions, which Java
cannot call directly. The packages are on Maven Central:

```kotlin
dependencies {
    implementation("io.github.whyisitworking:bokbok:0.2.0")
    implementation("io.github.whyisitworking:bokbok-download:0.2.0") // adds the INTERNET permission
}
```

The second one only downloads models. Leave it out if the [app contains the model](#a-model-inside-the-app), and
otherwise use the same version of both. Then, in a coroutine:

```kotlin
import io.github.whyisitworking.bokbok.BokbokModel
import io.github.whyisitworking.bokbok.BokbokTts
import io.github.whyisitworking.bokbok.download.download

if (BokbokTts.isSupported) { // not on 32-bit phones
    // Downloads 95 MB the first time: ask the user before.
    val files = BokbokModel.NANO.download(context) { println(it.fraction) }
    BokbokTts.open(context, files).use { tts -> tts.speak("Hello from Kotlin.") }
}
```

**Other processors:** an app whose only native code is this library does not install on 32-bit phones. If other
libraries bring code for them, as Jetpack Compose does, it installs, and `BokbokTts.isSupported` is false there. Do not
offer the download then, because `open` throws `UnsupportedDevice`. For an emulator, take an `arm64-v8a` image.

The [Android demo](../examples/android) is a complete app.

## Speaking

Keep the engine open as long as you need it. Every call can be made from the main thread; the work happens on another.

| | Swift | Kotlin |
|---|---|---|
| Voice, or a [mix](#voices), and speed (0.7 to 4) | `try await tts.speak("Hi.", voice: "otis", speed: 1.2)` | `tts.speak("Hi.", voice = "otis", speed = 1.2f)` |
| Names of the [voices](#voices) | `tts.voices` | `tts.voices` |
| End it | `tts.stop()` | `tts.stop()` |
| Each word as it is heard, for [captions](#captions) | `try await tts.speak("Hi.") { word in }` | `tts.speak("Hi.") { word -> }` |
| Samples instead of sound, 24 kHz mono | `for try await piece in tts.stream("Hi.") { piece.samples }` | `tts.stream("Hi.").collect { piece -> piece.samples }` |
| A WAV file instead of sound | `try await tts.save("Hi.", to: url)` | `tts.save("Hi.", file)` |
| Free the memory | `tts.close()`, or let go of it | `tts.close()`, always |
| Licences, which the app has to show | `BokbokTTS.licences` | `BokbokTts.licences(context)` |

- `speak` returns when the last sound has been heard, or after `stop`. During a pause it waits. Text can be any length.
- An engine says one text at a time. A new one ends the current one, whose `speak`, `stream` or `save` throws `replaced`
  (Kotlin: `Replaced`). To queue texts, wait for each call.
- `save` writes 24 kHz mono with 16 bits, 173 MB for an hour, and takes no more memory for a long text. The file appears
  only when it is complete, and replaces the one that was there. After an error, or if you cancel it, what was there
  before is unchanged. After `stop` too, so `save` then throws the cancellation error of the language. If the file
  cannot be written, it throws `storage` (Kotlin: `Storage`).
- On a phone, an incoming call or unplugged headphones end `speak` with `interrupted` (Kotlin: `Interrupted`), or [pause
  it](#pause-and-resume) if you choose that. Other apps' music gets quieter while it speaks. If your app plays or
  records sound itself, open the engine with `managesAudioSession: false` (Kotlin: `managesAudioFocus = false`) and
  manage this yourself.
- All errors are a `BokbokError` (Kotlin: `BokbokException`), apart from cancellation. Minor versions may add errors,
  models, options, speech states, ways to treat interruptions, genders and accents: give a `switch` an `@unknown
  default`, and a `when` an `else`. Only the Swift 6 language mode insists on it; in Swift 5 mode there is a warning,
  and none from compilers before 6.2.3.

### Pause and resume

| | Swift | Kotlin |
|---|---|---|
| Pause | `tts.pause()` | `tts.pause()` |
| Go on | `await tts.resume()` | `tts.resume()`, which suspends |
| What it is doing: idle, speaking or paused | `tts.state` | `tts.state.value` |
| Each change, for the button | `for await state in tts.states { }` | `tts.state.collect { state -> }` |
| Pause instead of ending when the system stops the sound | `try await BokbokTTS(files, interruptions: .pause)` | `BokbokTts.open(context, files, interruptions = InterruptionBehavior.PAUSE)` |

- **What can be paused:** `speak`. With `stream` and `save`, your app decides when it takes the next piece.
- **`resume` goes on where the voice stopped,** and repeats up to a fifth of a second. The calls for the
  [words](#captions) go on too, each word once.
- **It returns false** if it does not speak again: nothing was paused, or the system allows no sound now, as it can be
  during a call. In that case the speech stays paused, and you can try again. If the sound cannot be started at all,
  or stops again at once, `speak` throws `audioOutput` (Kotlin: `AudioOutput`).
- **The library never resumes by itself.** With the option in the last row, a call or unplugged headphones pause the
  speech. Watch the state to change your button, and call `resume` when the user presses it.
- **During a pause,** other apps' music gets louder again. `stop`, `close`, a cancellation or a newer text end a paused
  speech too. The newer text is not paused.
- **If your app manages the sound itself** (`managesAudioSession: false`, in Kotlin `managesAudioFocus = false`), the
  library does not react to unplugged headphones. Call `pause` or `stop` then, as in the examples
  [below](#headphones-taken-out-of-the-ears).

## Models

| File | nano, 10 voices | pico, 4 voices | mini, 11 voices | Kokoro, 28 voices |
|---|---|---|---|---|
| Network weights, `<model>.ktw` | 65.4 MB | 28.4 MB | 324.6 MB | 324.6 MB |
| Voices, `<model>_en.ktv` | 5.2 MB | 2.1 MB | 5.7 MB | 14.7 MB |
| Text processing data, `en_frontend.ktf` | 24.7 MB | the same file | the same file | the same file |
| Together | 95 MB | 55 MB | 355 MB | 364 MB |

nano sounds better than pico, which is smaller and [about twice as fast](results.md#speed). mini and Kokoro need
[about eight times the computing](results.md#android) of nano. On Android, open them with the [GPU](#gpu), which is
not chosen by itself: the CPU could barely keep up there. On an iPhone 14 Pro, the CPU made both 7 to 9 times faster
than real time. Older iPhones have not been measured.

### Voices

`BokbokModel.nano.voices` (Kotlin: `BokbokModel.NANO.voices`) lists the voices of a model without a download, for
example to let the user choose one. Each has a `name`, and a `gender` and an `accent` if the authors of the model state
them. The first voice of each model is the default.

| Model | Female | Male |
|---|---|---|
| nano | `eleanor`, `martha`, `serena`, `iris`, `grace`, `edith` | `otis`, `vincent`, `max`, `danny` |
| pico | `eleanor`, `edith` | `otis`, `frank` |
| mini | `eleanor`, `martha`, `serena`, `iris`, `grace`, `edith`, `diana` | `otis`, `vincent`, `max`, `danny` |
| Kokoro, American | `af_heart`, `af_alloy`, `af_aoede`, `af_bella`, `af_jessica`, `af_kore`, `af_nicole`, `af_nova`, `af_river`, `af_sarah`, `af_sky` | `am_adam`, `am_echo`, `am_eric`, `am_fenrir`, `am_liam`, `am_michael`, `am_onyx`, `am_puck`, `am_santa` |
| Kokoro, British | `bf_alice`, `bf_emma`, `bf_isabella`, `bf_lily` | `bm_daniel`, `bm_fable`, `bm_george`, `bm_lewis` |

This is what KittenML states for [nano](https://huggingface.co/KittenML/kitten-tts-2-nano),
[pico](https://huggingface.co/KittenML/kitten-tts-2-pico) and [mini](https://huggingface.co/KittenML/kitten-tts-2-mini),
and hexgrad for [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md). KittenML names no accents, so
`accent` is empty for its models. The British voices [read American pronunciations](#limits).

**Mixing voices:** wherever a voice is asked for, you can also mix voices of the same model into a new one:

| `voice` | |
|---|---|
| `"af_heart+am_adam"` | Equal parts |
| `"af_heart:70+am_adam:30"` | 70 to 30. Each voice needs a number from 0.001 to 1000; only their ratio counts |

More than two work too. Equal parts give what Kokoro's Python package makes of `af_heart,am_adam`. KittenTTS has no such
option, but its voices mix in the same way. Listen to a mix before you use it: nobody has checked them all. A mistake in
it throws the same error as an unknown voice.

### Downloading

| | Swift | Kotlin |
|---|---|---|
| Is it there? | `BokbokModel.nano.isDownloaded()` | `BokbokModel.NANO.isDownloaded(context)` |
| Size in bytes | `BokbokModel.nano.downloadSize` | `BokbokModel.NANO.downloadSize` |
| Download it, or find it | `try await BokbokModel.nano.download()` | `BokbokModel.NANO.download(context)` |
| Delete it | `try await BokbokModel.nano.deleteDownload()` | `BokbokModel.NANO.deleteDownload(context)` |

In Kotlin, import each of these from `io.github.whyisitworking.bokbok.download`. The last two suspend.

- **Ask the user first,** and show the size. Nothing is downloaded until you call `download`.
- **When the app starts** and `isDownloaded` is true, call `download` without asking: it returns at once and needs no
  network. Do not store the path, which changes with updates.
- **After an update of your app,** `isDownloaded` can be false. Ask again; only the files that have changed are fetched.
- **After an error or a cancellation,** the next call goes on where the last one stopped.
- **In the background,** a download stops while iOS suspends the app, and ends with the app's process on Android. There,
  [a worker of
  WorkManager](https://developer.android.com/develop/background-work/background-tasks/persistent/how-to/long-running)
  can call it and keep the process alive.
- **If opening or speaking throws `modelDamaged`** (Kotlin: `ModelDamaged`), close the engine, call `deleteDownload` and
  offer the download again. Otherwise `download` finds the same files and returns them. If the damaged file is the one
  that all models share, the others need a short download too: opening them then throws `modelMissing` (`ModelMissing`).
  After any other error, keep the files.

**Privacy and your own server:** the files come from [Hugging Face](https://huggingface.co/gareeeb/bokbok), which
sees the user's IP address. To avoid that, put the files of
[this revision](https://huggingface.co/gareeeb/bokbok/tree/8cb18b33b15fb17d4943ba6b1e1ab46e2100ef07/tts) into a
folder on your server and name it. Other versions of the files are refused.

```swift
let files = try await BokbokModel.nano.download(from: URL(string: "https://example.com/bokbok")!)
```

```kotlin
val files = BokbokModel.NANO.download(context, "https://example.com/bokbok")
```

### A model inside the app

The library then never uses the network, and the app is larger by the size of the model. Get the three files as in the
[quick start](../README.md#quick-start); for another model, use `pico`, `mini` or `kokoro` in place of `nano` in its
command.

**Swift:** add the files to the app's target, so that they are at the top of its resources.

```swift
let files = try BokbokModel.nano.bundled()
```

**Kotlin:** put the files into `src/main/assets/bokbok`. The first call after each installation or update copies them,
because the library cannot open assets, so the model takes up its space twice.

```kotlin
import io.github.whyisitworking.bokbok.fromAssets

val files = BokbokModel.NANO.fromAssets(context)
```

## Chatterbox Nano

A second engine. It speaks with more expression than the models above, and with [your own voice](#your-own-voice). It needs
more of everything: a download of 494 MB, more memory, and on Android in practice the GPU. It is by [Resemble
AI](https://huggingface.co/ResembleAI/chatterbox-nano). There is also [Chatterbox Turbo](#chatterbox-turbo), a larger
model. What this section measures was measured with Nano.

```kotlin
import io.github.whyisitworking.bokbok.Accelerator
import io.github.whyisitworking.bokbok.ChatterboxModel
import io.github.whyisitworking.bokbok.ChatterboxTts
import io.github.whyisitworking.bokbok.download.download

if (ChatterboxTts.isSupported) { // not on older processors
    // Downloads 494 MB the first time: ask the user before.
    val files = ChatterboxModel.NANO.download(context) { println(it.fraction) }
    ChatterboxTts.open(context, files, Accelerator.GPU).use { tts -> tts.speak("Hello from Chatterbox.") }
}
```

```swift
import Bokbok

if ChatterboxTTS.isSupported { // iPhones with an A13 or later, and Macs
    let files = try await ChatterboxModel.nano.download { print($0.fraction) }
    let tts = try await ChatterboxTTS(files)
    try await tts.speak("Hello from Chatterbox.")
}
```

Speaking, pausing, streaming, saving, [captions](#captions), errors, [downloading](#downloading) and [models inside the
app](#a-model-inside-the-app) work as this page describes them for `BokbokTts` and `BokbokModel`. Its two files are
`chatterbox_nano.ktw` and `chatterbox_nano.cbv`. This is different:

| Option of `ChatterboxTts.open` | |
|---|---|
| `method = null` | The default: `BALANCED` for the model's own voice, `ORIGINAL` for [added ones](#your-own-voice) |
| `method = ChatterboxMethod.BALANCED` | Shapes the sound in two steps |
| `method = ChatterboxMethod.FAST` | In one step. Quicker, but now and then a sound comes out rough: about every 5 minutes in our test, against every 12 with `BALANCED` |
| `method = ChatterboxMethod.ORIGINAL` | As the original program computes it. The slowest |
| `accelerator` | Android only, and always for you to choose: `Accelerator.GPU` or `Accelerator.CPU` |
| `cpuFallback = false` | The default. With `true`, the CPU speaks if the GPU cannot, see [below](#gpu) |
| `watermark = true` | The default, see [below](#the-watermark) |

- **Phones:** 64-bit Arm with ARMv8.2, half precision and dot products. `ChatterboxTts.isSupported` tells. It has only
  been tried on a OnePlus 13, whose Snapdragon 8 Elite is fast.
- **Memory:** up to 571 MB on that phone with the GPU and `BALANCED`, and about 60 MB less with `FAST`. That does not
  count the model file, which is mapped: up to 370 MB of it was in memory too, and the system can drop that at any time.
- **Heat slows it down.** At 35 °C a text of two minutes was spoken at 12 to 13 times real time, at 49 °C at 6.4 times. A
  sentence of 6 seconds took 0.9 s, and 1.8 s at 49 °C.
- **A game that never lets the GPU rest loses frames.** Nano gives way to everything that draws, so that scrolling stays
  smooth. If it gets no turn within a second, it goes on with normal priority until you open it again. In our test, a
  text of two minutes was then spoken without gaps at 6.5 times real time, and the load drew 15 to 20 frames a second
  instead of 27 to 34. While a list scrolled after that, a fifth of its frames came late. Opening beside the load took 8 s
  instead of 2. If the load begins while Nano speaks, the change needs about 300 MB more for a while.
- **Open it early and once.** Opening also prepares the voice. Part of that is kept in the app's files for the next
  time. `deleteDownload` of Nano or Turbo deletes what was kept for both, and it is computed again when needed.
- **One voice of its own,** besides those that you add. One speed, no mixes, and English only.
- **On iPhones and Macs** it uses the CPU unless you [ask for the GPU](#on-iphones-and-macs). The figures above are for
  Android.
- **Word times are estimates,** taken from where the model looks in the text while it speaks. Compared with a speech
  recogniser's alignment, the word shown was the one heard 88.5% of the time. Half of the words began within 41 ms of the
  time given, and nine in ten within 163 ms.
- **It can misspeak,** as the original does: now and then it repeats, drops or changes a word.

### Chatterbox Turbo

The larger model, by [Resemble AI](https://huggingface.co/ResembleAI/chatterbox-turbo): a download of 769 MB. It differs
from Nano only in its language part, which has 3.4 times the work, so it is slower: on a OnePlus
13, 3.4 times faster than real time for one sentence and 7.0 to 8.5 times for a text of two and a half minutes, with the
GPU. [The measurements](results.md#chatterbox-turbo-on-android)

Ask for `ChatterboxModel.TURBO`, in Swift `ChatterboxModel.turbo`, in place of Nano. Its two files are
`chatterbox_turbo.ktw` and `chatterbox_turbo.cbv`. The engine, the options, the voice of its own and your voice files
are the same, and each of the two models is downloaded and deleted on its own.

### Your own voice

Nano and Turbo can speak with a voice that they have heard for a few seconds. **Only clone your own voice, or one whose
speaker agreed,** and let your app say so where people record.

```kotlin
import io.github.whyisitworking.bokbok.download.ChatterboxCloning
import io.github.whyisitworking.bokbok.makeVoice

val file = File(context.noBackupFilesDir, "me.cbv")
// Downloads 268 MB the first time. Only making a voice needs it, not speaking.
ChatterboxCloning.download(context).makeVoice(samples, sampleRate = 48_000, name = "me", file)

tts.addVoice(file)
tts.speak("This is me.", voice = "me")
```

In Swift the same is `try await ChatterboxCloning.download().makeVoice(samples: samples, sampleRate: 48_000, name: "me", to:
url)` and `try await tts.addVoice(url)`.

- **The recording:** samples from -1 to 1 of one channel, at 8,000 to 192,000 a second. It has to be longer than 5 seconds;
  10 to 15 are best, read in the way that the voice is to speak. One person, no music, no echo, and no silence at the
  start: how the voice speaks comes from the first 15 seconds. If no voice can be made of it, the error is
  `BokbokException.Recording`, in Swift `BokbokError.recording`, and says why.
- **Voices belong to the engine that they were added to.** Add them again after each opening. Added again under the same
  name, a voice is replaced. `removeVoice` forgets one, and deletes what was computed from it, by both models; delete
  its file yourself. Do both in this order: without the voice, what was computed from it stays until a model is deleted.
- **Voice files are personal data.** Whoever has one can speak with that voice. Keep them where only your app can read
  them, and out of backups.
- **The method:** added voices use `ORIGINAL` unless `open` names another one. It is slower than `BALANCED`, and closer to
  the person: in a test with one voice, by the measure of the model's own voice encoder, 0.828 against 0.813, where 1 would
  be the same.

### Other readings of a text

The same text, voice and seed give the same speech on the same device. `seed` gives another reading, and
`ChatterboxSampling` changes how freely the model chooses. All defaults are the original's, and what was tested; far from
them it stumbles more often.

```kotlin
tts.speak("Really?", seed = 3, sampling = ChatterboxSampling(temperature = 0.6f))
```

### The watermark

The speech carries [Perth](https://github.com/resemble-ai/perth), a mark by Resemble AI that is hard to hear. Their
detector finds it, so software can tell that no person spoke. To leave it out:

```kotlin
val tts = ChatterboxTts.open(context, files, Accelerator.GPU, watermark = false)
```

Some markets have rules on marking speech that a computer made. Following them is up to the maker of the app. The other
models of this library add no mark.

## Long texts

An app that reads articles or books aloud should go on in the background, and stop when the user takes out the
headphones.

### In the background

**iOS:** add the capability Background Modes and select "Audio, AirPlay, and Picture in Picture", as [Apple
describes](https://developer.apple.com/documentation/avfoundation/configuring-your-app-for-media-playback). Without it,
iOS suspends the app, and when it returns, `speak` goes on, throws `interrupted` or is paused, depending on the option
[above](#pause-and-resume).

**Android:** run a [foreground service of the type
`mediaPlayback`](https://developer.android.com/develop/background-work/services/fgs/service-types#media), and start it
while the app is visible. Without one, an app that targets Android 15 or later [gets no audio
focus](https://developer.android.com/about/versions/15/behavior-changes-15#audio-focus) in the background, so `speak`
throws `Interrupted` or pauses. Android 17 [silences such
apps](https://developer.android.com/about/versions/17/changes/bg-audio), whatever they target.

On an iPhone 14 Pro, speech went on with the screen locked, in a test app. So it did in the demo with Kokoro on the
[GPU](#on-iphones-and-macs): the CPU took over without a gap, and the GPU was in use again after unlocking. The foreground service on Android has not
been tried with this library yet.

### Headphones taken out of the ears

Unplugged or disconnected headphones stop the speech, or [pause it](#pause-and-resume) if you choose that. If your app
manages the sound itself, the library ignores them. Wireless ones that stay connected change nothing, unless the app
listens for the pause command.

**iOS** sends that command only to the Now Playing app, which needs
[a handler for it and a session that does not mix](https://developer.apple.com/videos/play/wwdc2022/110338/) with other
sound. Other apps' music then stops instead of getting quieter. Because the app has a session of its own, it also has to
[watch for unplugged headphones](https://developer.apple.com/documentation/avfaudio/responding-to-audio-route-changes):

```swift
import AVFoundation
import Bokbok
import MediaPlayer

/// Make one for the whole app.
actor Reader {
    private let tts: BokbokTTS
    private var running = 0

    init(_ files: BokbokModelFiles) async throws {
        let tts = try await BokbokTTS(files, managesAudioSession: false, interruptions: .pause)
        self.tts = tts
        let commands = MPRemoteCommandCenter.shared()
        commands.pauseCommand.addTarget { @Sendable _ in
            tts.pause()
            return .success
        }
        commands.playCommand.addTarget { @Sendable _ in
            Task { await self.resume() }
            return .success
        }
        NotificationCenter.default.addObserver(
            forName: AVAudioSession.routeChangeNotification, object: nil, queue: nil
        ) { @Sendable change in
            let reason = change.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt
            if reason == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue { tts.pause() }
        }
    }

    func read(_ text: String) async throws {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playback, mode: .spokenAudio) // without options, it does not mix
        try session.setActive(true)
        running += 1
        defer {
            running -= 1
            // Not if a newer text has taken over.
            if running == 0 { try? session.setActive(false, options: .notifyOthersOnDeactivation) }
        }
        try await tts.speak(text)
    }

    /// Also for a button of the app.
    @discardableResult
    func resume() async -> Bool {
        guard tts.state == .paused else { return false }
        let session = AVAudioSession.sharedInstance()
        // A call, for example, has ended the session.
        guard (try? session.setActive(true)) != nil else { return false }
        if await tts.resume() { return true }
        if running == 0 { try? session.setActive(false, options: .notifyOthersOnDeactivation) }
        return false
    }
}
```

This code has been compiled, but not tried on an iPhone yet.

**Android** sends the buttons of headphones to [the last app that played sound and has an active
`MediaSession`](https://developer.android.com/media/legacy/media-buttons). Some headphones press pause when they are
taken out. Other apps' music still only gets quieter:

```kotlin
import android.content.Context
import android.media.session.MediaSession
import android.media.session.PlaybackState
import io.github.whyisitworking.bokbok.BokbokTts
import io.github.whyisitworking.bokbok.SpeechState
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch

/** Call this on the main thread. */
suspend fun BokbokTts.read(context: Context, text: String) = coroutineScope {
    val tts = this@read
    val session = MediaSession(context, "Reader")
    session.setCallback(object : MediaSession.Callback() {
        override fun onPlay() { launch { tts.resume() } }
        override fun onPause() = tts.pause()
        override fun onStop() = tts.stop()
    })
    val watching = launch {
        tts.state.collect { state ->
            val isPaused = state == SpeechState.PAUSED
            // Without the actions, the callbacks are not called.
            val actions = PlaybackState.ACTION_PLAY_PAUSE or PlaybackState.ACTION_STOP or
                if (isPaused) PlaybackState.ACTION_PLAY else PlaybackState.ACTION_PAUSE
            session.setPlaybackState(
                PlaybackState.Builder().setActions(actions).setState(
                    if (isPaused) PlaybackState.STATE_PAUSED else PlaybackState.STATE_PLAYING,
                    PlaybackState.PLAYBACK_POSITION_UNKNOWN, if (isPaused) 0f else 1f,
                ).build()
            )
        }
    }
    session.isActive = true
    try {
        tts.speak(text)
    } finally {
        watching.cancel()
        session.release()
    }
}
```

It has only been tried on a OnePlus phone, with one pair of Bluetooth earphones. If you open the engine with
`managesAudioFocus = false`, also pause it on
[`ACTION_AUDIO_BECOMING_NOISY`](https://developer.android.com/media/platform/output#becoming-noisy).

An app that has a media session already, for example because it plays music, should use that one.

## Captions

`speak` can tell your app each word at the moment it is heard, with any of the models. To highlight it in the text, in a
class on the main actor or in a coroutine on the main thread:

```swift
let id = UUID()
current = id // var current: UUID?
defer { if current == id { (current, highlighted) = (nil, nil) } }
try await tts.speak(text) { word in // text[word.source] is the word
    // A word can get here after `speak` has returned, or when a newer text has taken over.
    Task { @MainActor in if self.current == id { self.highlighted = word.source } }
}
```

```kotlin
try {
    tts.speak(text) { word -> highlighted = word.source } // text.substring(word.source) is the word
} finally {
    highlighted = null
}
```

- **Do not block** in it. In Swift it runs on one of Swift's shared threads, in Kotlin where your coroutine runs.
- **Checked by eye and ear** on one phone: in the Android demo, the words light up in time with the voice.

Every word has the text as it is spoken, its place in the text you gave, and when it is heard, counted from the start of
the whole text. The pieces from `stream` list their words too. In Rust:

```rust
let text = "It cost $5.";
for word in tts.synthesize(text)?.words() {
    println!("{:?} {:?} {} {}", word.start(), word.end(), word.text(), &text[word.source()]);
}
```

"$5" is spoken as two words, "five" and "dollars", and both point to it. Kokoro reports it as one word, "$5". So
highlight `source` to follow the text as it was written, and show `text` to caption what is said. Signs that make no
sound, like a dash or an emoji after a word, can be part of its `source`. Where a stretch of several numbers or symbols
is spelled out, all of its words point to the whole stretch.

In C, call `bb_tts_words` after `bb_tts_next`.

The times come from the lengths that the network plans for its sounds, by the rule that Kokoro's own package uses. No
audio is analysed, so they cost next to nothing. After pauses, sounds began within about 0.05 s of them in most
of the measurements; between words that run together, there is no such check.

## GPU

On Android, the library can move the heaviest part of the work to the GPU through Vulkan. It is off by default:

```kotlin
import io.github.whyisitworking.bokbok.Accelerator
import io.github.whyisitworking.bokbok.BokbokTts
import io.github.whyisitworking.bokbok.Precision

val tts = BokbokTts.open(context, files, precision = Precision.FAST, accelerator = Accelerator.GPU)
```

- **You decide what happens without it.** Where there is no suitable GPU, `open` throws
  `BokbokException.AcceleratorFailed`, and so does speaking if the GPU fails in the middle of a text. You can then open the
  engine again with `Accelerator.CPU`, or tell the user.
- **Chatterbox can also refuse a single sentence** without `cpuFallback`: when memory is short, or when the sentence
  is too long for the GPU. That is more than 28 s, the voice's own recording of up to 10 s included. The error is the
  same, its message says which, and the engine can still speak other texts.
- **Or let the CPU take over,** with `cpuFallback = true`: the speech goes on, but can be several times slower.
  `tts.accelerator` says which one is in use, and `tts.acceleratorProblem` why the GPU could not be opened.
- **Open the engine early.** Preparing the GPU takes about 0.3 s, or up to 0.5 s in `fast` mode. Opening Kokoro took 1 s
  on a warm phone.
- **`fast` mode gains most.** There, the text model of longer pieces runs on the GPU too.
- **Try it on your phones.** On a Snapdragon 8 Elite, the only phone tested, it was [twice as fast](results.md#gpu) as
  the CPU with nano, and 5 times with Kokoro. Short texts gain little or nothing, it takes more memory, and battery use
  has not been measured.
- **Emulators** usually have no real GPU, so use the CPU there. Try the GPU on a phone.

### On iPhones and Macs

In Swift, `BokbokTTS` and `ChatterboxTTS` can use the GPU through Metal. It too is off by default:

```swift
let tts = try await BokbokTTS(files, accelerator: .gpu, cpuFallback: true)
```

It needs iOS 26 or macOS 26, and a chip from the A14 or M1 on. Elsewhere, and in the simulator, opening throws
`BokbokError.acceleratorFailed`, or the CPU takes over if you allow it.

Times faster than real time, in standard mode with 2 threads:

| | iPhone 14 Pro, CPU | iPhone 14 Pro, GPU | Mac with an M5, CPU | Mac with an M5, GPU |
|---|---|---|---|---|
| Kokoro | 9.4× | 18.1× | 14× | 67× |
| mini | 9.3× | 17.7× | 14× | 62× |
| pico | 88× | 120× | 149× | 250× |
| nano | 47× | 49× | 73× | 127× |
| Chatterbox Nano | 3.5 to 4.2× | 6.7 to 7.9× | 7.4× | 26× |
| Chatterbox Turbo | 2.4 to 2.8× | 4.2 to 4.8× | 4.8× | 9.1× |

- **Use it for Kokoro, mini and Chatterbox.** On the iPhone, nano gains next to nothing.
- **It takes more memory:** 828 MB at the peak with Kokoro on the iPhone, instead of 544 MB. Chatterbox
  Nano took 607 MB instead of 412, and Turbo 717 MB instead of 530.
- **Chatterbox's language part stays on the CPU,** which is why Turbo gains less. [Measurements](results.md#chatterbox-on-apple-devices)
- **Chatterbox refuses a piece of more than 28 s** there too, the voice's recording included, unless the CPU may take over.
- **`.fast` is the fastest mode there,** most of all on the Mac: the text model then runs on the GPU too.
  [Measurements](results.md#iphone)
- **Open the engine early.** Preparing the GPU took up to 1.4 s on the iPhone the first time, and up to 0.5 s from then on.
  Opening Chatterbox with it took 1.3 to 1.5 s with Nano, and 1.7 to 3 s with Turbo.
- **Not in the background of an iPhone.** As soon as the app is there, also behind the locked screen, iOS refuses the work
  with an error. If your app speaks there, allow `cpuFallback`: the GPU can stop before your app hears that it is in the
  background. The speech then goes on with the CPU, and stays there until you ask for the GPU again. The
  [demo](../examples/ios/BokbokDemo/SpeechModel.swift) does it like this, from `scenePhase`:

  ```swift
  case .background: try await tts.use(.cpu)
  case .active: try await tts.use(.gpu)
  ```

  `use` can be called at any time. It waits for the piece that is being computed, and the speech goes on.
- **Scrolling stays smooth:** while Kokoro spoke on the iPhone's GPU, 1 of 2481 frames of a list came late, and with
  Chatterbox Nano none of 2469.
- **Not tested:** the locked screen while Chatterbox speaks. Kokoro was tried.
- **Not measured:** battery use, other iPhones, and Macs other than an M5.

In C and Rust, the library has to be [built for the GPU](development.md#with-the-gpu): with `--features vulkan` for
Android, or `--features metal` for Apple devices.

## Precision

`precision` is an option for opening the engine. So is `threads`, which is 2 unless you name another number. As many as
the phone has fast cores is best.

| Swift, Kotlin | Rust | [Results](results.md) | What it does |
|---|---|---|---|
| `.exact`, `EXACT` | `Exact` | `fp32`, standard | The default, closest to the original |
| `.halfPrecision`, `HALF_PRECISION` | `HalfVocoder` | `fp16` | Computes the sound in half precision. The length of every sound stays the same |
| `.fast`, `FAST` | `Fastest` | `fast` | Also runs the text model in int8, which can shift the length of a sound by one frame (25 ms) |

`fast` leaves out whatever the CPU has no instructions for. On the CPU of Apple devices every mode runs as the exact
one, which is quickest there; on their [GPU](#on-iphones-and-macs), `fast` is quicker. [Measurements](results.md)

## C

For other languages, [build the library](development.md#build) and download nano as in the
[quick start](../README.md#quick-start). Seven functions are all that most apps need.
[`bokbok.h`](../include/bokbok.h) describes them. For phoneme tokens of your own there is [`bokbok_lowlevel.h`](../include/bokbok_lowlevel.h).

```c
#include <stdio.h>
#include "bokbok.h"

int main(void) {
    bb_tts *tts = bb_tts_open("models/nano", 2);
    if (!tts || bb_tts_start(tts, "Hello from C.", "eleanor", 1.0f) < 0)
        return fprintf(stderr, "%s\n", bb_last_error()), 1;

    const float *samples;
    int64_t count;
    int more;
    while ((more = bb_tts_next(tts, &samples, &count)) > 0)
        fwrite(samples, sizeof *samples, count, stdout); /* 24 kHz mono */
    if (more < 0) fprintf(stderr, "%s\n", bb_last_error());
    bb_tts_free(tts);
    return more < 0;
}
```

Saved as `say.c` in the root of the repository:

```bash
cc say.c -Iinclude -Ltarget/release -lbokbok -o say
./say > hello.f32
```

- `bb_last_error_kind()` tells a damaged file or an unknown voice from other errors. Do not search the message for that.
- Keep the three files of a model next to each other: `bb_tts_open` finds them all from the one path.
- [`bokbok_chatterbox.h`](../include/bokbok_chatterbox.h) is for [Chatterbox](#chatterbox-nano). It needs a library
  built with `--features chatterbox`, and `vulkan` besides for the GPU.
- Each call of `bb_tts_next` computes a piece. Use a thread of its own for this, not the one that plays the sound.
- Ship [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) and the texts in
  [`licenses`](../licenses) with the app.

## Convert the models yourself

The [files on Hugging Face](https://huggingface.co/gareeeb/bokbok) are KittenML's and hexgrad's, converted by these
commands. Run them in the root of the repository to make your own. They need
[uv](https://docs.astral.sh/uv/getting-started/installation/) and about 1.2 GB of disk space.

```bash
uv venv -p 3.11 reference/.venv
uv pip install -p reference/.venv/bin/python -r reference/requirements.txt
reference/.venv/bin/python reference/fetch_sources.py
reference/.venv/bin/python reference/fetch_weights.py --families nano
reference/.venv/bin/python reference/convert_weights.py nano
reference/.venv/bin/python reference/convert_frontend.py
```

For another model, use `pico`, `mini` or `kokoro` in place of `nano`. `convert_frontend.py` needs one of KittenML's, so
for Kokoro alone, fetch `nano` too.

## Pronunciation hints

Kokoro follows the hints of its own package, written like links. `[Kokoro](/kˈOkəɹO/)` gives the sounds of a word in
[misaki's phonemes](https://github.com/hexgrad/misaki/blob/main/EN_PHONES.md), and `[or](-1)` or `[or](+2)` lowers or
raises its stress. The other models do not know them: there, spell a name the way it sounds, if it is read wrongly.

## Limits

- It speaks English only. Kokoro's eight British voices are included, but read American pronunciations.
- It runs on 64-bit Arm only.
- Kokoro reads text like its own Python package, and the other models like KittenTTS, so the same text can be read
  differently. KittenTTS' models read "12/24/2026" as a date, Kokoro as three numbers.
- Kokoro leaves out some negative numbers, as its own package does: "It is -5 degrees" loses the number. Write "minus
  5".
- Words that are in no dictionary are guessed in KittenTTS' way, also for Kokoro, whose own package uses espeak. There
  is no list in which an app could correct words for good; Kokoro takes [hints](#pronunciation-hints) in the text.
- pico, nano and mini read a few things wrongly, as KittenTTS itself does: "$5 million" becomes "five dollars million",
  and "½" is not read as "half". Write them out if you can.
- Kokoro is quieter than the others: by about 6 dB on average over all voices, with one text. Its voices also differ
  among themselves, by up to 9 dB.
- Fast speech needs more than a word. From about three times the speed, nano hardly says a single short word such as
  "No.", as in KittenML's own code. At four times, very short texts can lose some of their sound with mini too.
- [Chatterbox](#chatterbox-nano) has limits of its own.
- The emotion tags in KittenML's demos, such as `[joyful]`, belong to their 1.7B model and do not work with these
  models.
- Speech is computed in pieces that usually last up to 20 seconds, and at most 31, or 41 with Chatterbox. On the CPU,
  memory grows by about 4 MB for each second in a piece, or 12 MB with mini and Kokoro. That was not measured with
  Chatterbox.

## Related projects

- [KittenTTS](https://github.com/KittenML/KittenTTS): the original, in Python, with more models and languages.
- [kittentts-rs](https://github.com/eugenehp/kittentts-rs) and
  [kitten_tts_rs](https://github.com/second-state/kitten_tts_rs): Rust, on ONNX Runtime. The first also covers phones
  and Windows, the second has an API server.
- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx): C++ on ONNX Runtime, with KittenTTS, Kokoro and many other
  models for phones and computers.
- [SC Kokoro](https://github.com/speech-central/sc-voices-android): an Android voice that runs Kokoro on the GPU through
  OpenCL.
- [quickwah](https://github.com/emerconn/quickwah): a Home Assistant voice assistant with its own pure-Rust engine for
  nano and pico, including x86-64 kernels.

None of these has been compared with this project on the same machine, except the original for accuracy.
