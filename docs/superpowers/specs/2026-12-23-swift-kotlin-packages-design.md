# Swift and Kotlin packages: design

Status: approved by the owner on 2026-12-23. Items marked **(call)** were settled by Claude, not by the project owner.

## Intent

Anyone building an iPhone, Mac or Android app should get on-device speech from kitten-oxide by adding one dependency,
without Rust, the NDK or C. Swift users install it with Swift Package Manager (SPM), Kotlin users from Maven Central.

**It works if** a developer with an empty app adds the dependency, writes about three lines, and hears speech; and it
still speaks in airplane mode once the model is on the device.

**It fails if** a wrapper blocks the main thread, crashes on an unsupported phone, adds network access to an app that did
not ask for it, or sounds different from the Rust library.

## Goals

- One Swift package and two Maven packages, over the existing `kt_tts_*` C API.
- `speak` plays the audio; `stream` returns raw samples.
- An optional model downloader: progress, resume, checksum.
- Models shipped inside the app work without the network.
- A sample app for each platform that uses the package as a customer would.

## Non-goals for this version

- x86-64, 32-bit Arm, Windows, watchOS, tvOS, visionOS, Mac Catalyst; Kotlin Multiplatform; CocoaPods.
- Downloads that continue while the app is suspended. Apps can call the Kotlin downloader from WorkManager.
- Pause and resume, word timing, lock-screen controls, a replacement for the system speech engine.
- Speech recognition. It must not be advertised, but the names leave room for it.
- CI for every push. GitHub Actions makes releases only, as in the owner's llama-bro (decided by the owner).

## Constraints

- The Rust crate gets no new dependencies and no network code. Its only one is `ash`, for the optional `vulkan` feature. Its public API and C header stay as they are, unless
  a wrapper proves impossible without a change.
- One `kt_tts` serves one thread at a time, holds one current text, and every `kt_tts_next` computes. A call cannot be
  interrupted midway. `kt_last_error` is per thread, so it must be read on the thread of the failed call.
- The library opens files by path and memory-maps them. They must not change while an engine is open.
- iOS 16.4 and macOS 13.3 are the minimum, for Accelerate's current matrix interface. Android 8 (API 26), arm64-v8a.
- Apps must ship `engine/THIRD_PARTY_NOTICES.md` and `engine/licenses`.
- `examples/ios/KittenDemo.xcodeproj` has uncommitted signing settings of the owner. Keep them, and never commit them.
- Commit, push and publish only when the owner says so.

## Approaches

| Approach | Trade-off |
|---|---|
| **Hand-written wrappers in this repository (picked by the owner)** | Native-feeling APIs and no new Rust dependencies. Two small wrappers to keep in step |
| Bindings generated with UniFFI | One definition, but adds Rust dependencies and JNA for about seven functions; playback and downloads are hand-written anyway |
| Hand-written, in separate repositories | Smaller clones for Swift users, but each release spans several repositories. This one's history is only about 7 MB |

Decided by the owner: include playback; hand-written wrappers here; publish through SPM and Maven.

## Packages

| Package | Contents |
|---|---|
| Swift `KittenOxide` | Engine, playback and downloader. Prebuilt static library as an XCFramework: iOS device, arm64 simulator, arm64 macOS |
| Maven `<group>:kitten-oxide` | Engine and playback, `arm64-v8a` library built with the `vulkan` feature. Requests no permissions |
| Maven `<group>:kitten-oxide-download` | Downloader. Depends on the first and adds the `INTERNET` permission |

The downloader is separate on Android because a library's permissions are merged into the app that uses it. No package
contains model files. `<group>` is proposed as `io.github.whyisitworking`, after the project's
GitHub account, and the Kotlin package as `io.github.whyisitworking.kittenoxide`. The owner has to confirm it: changing it
after the first release breaks every user.

```
Package.swift                 at the root, as SPM requires
swift/Sources, swift/Tests
android/kitten-oxide          engine, playback, JNI file
android/kitten-oxide-download
examples/ios, examples/android
scripts/                      build the XCFramework and the Android library, prepare a release
```

## API

The names and behaviour match on both platforms. Exact signatures are the builder's.

```swift
let files = try await KittenModel.nano.download { print($0.fraction) }
// or: try KittenModel.nano.bundled(in: .main)
// or: KittenModelFiles(path: "/some/folder/nano")
let tts = try await KittenTTS(files)           // options: threads (2), precision (.exact)
tts.voices                                     // ["eleanor", ...]; the first is the default
try await tts.speak("Hello.", voice: "otis", speed: 1.2)   // returns when playback ends, with timing
for try await samples in tts.stream("Hello.") { }          // [Float], 24 kHz mono
tts.stop()
```

```kotlin
val files = KittenModel.NANO.download(context) { println(it.fraction) }   // from kitten-oxide-download
// or: KittenModel.NANO.fromAssets(context)
// or: KittenModelFiles(path)
val tts = KittenTts.open(context, files)       // suspends; options: threads, precision, accelerator (CPU)
tts.speak("Hello.", voice = "otis", speed = 1.2f)
tts.stream("Hello.").collect { samples -> }    // Flow<FloatArray>
tts.stop()
tts.close()
```

### Behaviour

- **Threads.** All native calls of an engine run on one background thread of its own. Nothing computes on the main
  thread or on the shared pools of Swift concurrency and coroutines.
- **One text at a time (call).** The newest request wins: a new `speak` or `stream` ends the current one, which throws
  `replaced`. That is an error of its own, so that an app can tell its own newer text from a phone call. This cannot
  deadlock on a stream that nobody finishes reading. Apps that want a queue await each call.
- **On demand.** `stream` computes a piece only when asked for it. `speak` stays at most two pieces ahead of the sound,
  so a long book does not fill the memory.
- **Stopping.** Cancelling the task or coroutine, or calling `stop`, silences playback at once. The piece being computed
  finishes in the background and is discarded. Cancelling throws the platform's cancellation error; `stop` makes `speak`
  return normally and ends a stream **(call)**.
- **Closing.** `close` silences the engine, marks it closed and returns at once. The engine's own thread frees the
  memory after the running native call, which cannot be interrupted. Swift also closes on `deinit`. Use after closing
  throws, never crashes.
- **GPU, Android only.** Off by default **(call)**: it is about twice as fast on the one phone tested, but other GPUs and
  battery use are untested, and nano takes 183 MB at the peak in fast mode instead of 150 MB. An app turns it on with
  `accelerator = Accelerator.GPU` when opening, which adds about 0.3 s, or up to 0.5 s with the fast precision. If the GPU is missing or fails, the CPU takes
  over and speech goes on. The engine tells which one is in use and, after a fallback at opening, why. Swift has no such
  option, because Apple devices stay on the CPU; one can be added later without breaking apps.
- **Timing (call).** `speak` returns a small result: length of the audio, computing time, and time to the first audio; on
  Android also whether the GPU did all of it.
  The samples show it, and apps can log it.
- **Text.** Any length, passed as UTF-8 bytes, with NUL characters removed. Empty text is silent success.
- **Errors.** One error type per platform: unsupported device, missing or damaged model, unknown voice, speed out of
  range, interrupted by the system, replaced by a newer text, audio output failed, download failed, files not copied or
  deleted (`storage`), engine error with the library's message. No error of the file system gets out as it is. A model
  counts as damaged only if the library names a file and the system did open it: apps delete damaged models.
- **Unsupported devices.** `KittenTts.isSupported` on Android is false where the arm64 library cannot load; opening then
  throws an ordinary exception.
- **Licences.** `engine/THIRD_PARTY_NOTICES.md` first gains the Rust crates that the `vulkan` feature links in (`ash` and
  what it depends on); they are missing there today. The packages contain the notices and licence texts, and return them as one string for an app's licence
  screen.

### Playback

- **Swift:** `AVAudioEngine`, starting from the demo's `AudioPlayer`. On iOS the package activates a spoken-audio session
  that ducks other audio, and releases it at the end.
- **Kotlin:** `AudioTrack` in streaming mode with float samples; speech attributes; transient audio focus with ducking.
- An incoming call, lost focus or unplugged headphones stops the speech, and `speak` throws `interrupted`. It does not
  resume by itself **(call)**. If another app only asks for ducking, the volume drops instead.
- **Headphones taken out of the ears but still connected** do not stop the speech by default (decided by the owner): iOS
  tells only a Now Playing app, with a pause command, and such an app cannot duck other audio. An app that reads long
  texts turns off `managesAudioSession`, activates a session that does not mix, and calls `stop()` on the pause command.
  The docs show how. Tried on an iPhone 14 Pro.
- **In the background (call).** `speak` goes on if the app has set up background audio itself (the audio background mode
  on iOS, a suitable foreground service on Android). The packages do not set this up; the docs show how. Without it, the
  system may suspend the app: `speak` must then continue or throw `interrupted` when the app returns, and never hang.
- An option leaves the audio session or focus to the app, for apps that also record or play music.

## Downloader

Source: `https://huggingface.co/gareeeb/kitten-oxide`, folder `tts/`. Each release pins one repository revision and has
the size and SHA-256 of every file built in. For the first release that is revision
`9672350e9a2836e80733143200a02042ee682576`:

| File | Bytes | SHA-256 |
|---|---|---|
| `en_frontend.ktf` | 24652160 | `6531494be33b3129aa4268a2ec0fe75adca10223af69df591a4562f9157ab3b6` |
| `nano.ktw` | 65449024 | `1b083d435efea26963fac5d47268d0884ccb86041087e5280be663696a21c62d` |
| `nano_en.ktv` | 5222896 | `6a6b697cc80cd8d36c0134b37e32e065cb5cf2749d2df35834a1d07704e5706d` |
| `pico.ktw` | 28379328 | `587a8f5f975e2e5ea2a5e734d626735a95a903304a3fd513187817e01ea9c006` |
| `pico_en.ktv` | 2089168 | `22fef11eda324a9ad05ffb8213c035613f8e8f03081e627f7909728a840eaeed` |

- Nano is 95 MB and pico 55 MB. They share the 25 MB `en_frontend.ktf`, which is downloaded once.
- Files go to a folder named after the revision, in Application Support (excluded from backup) or `noBackupFilesDir`. Mac
  apps without a sandbox share Application Support, so on macOS the path also has the app's bundle identifier, or the name
  of the process if there is none. Otherwise apps would delete each other's models.
- Each file downloads to a partial file, resumes with an HTTP range request, is checked against its hash, and only then
  gets its final name. A server that ignores the range restarts the file. A wrong hash deletes it and throws.
- If the model is already there, `download` returns without using the network. Later launches check names and sizes, not
  hashes, to stay fast **(call)**.
- Cancelling keeps the partial file. Two calls at once in one process do not download a file twice.
- Free space is checked first.
- **App updates (call).** When a release pins a new revision, files whose hash is unchanged are reused without the
  network. Changed files need a download, so an offline user must go online once: a library is not promised to read older
  models. To keep this rare, model files never change in a patch release. A model's older files are deleted only once
  that same model is complete at the new revision, so updating nano never deletes pico.
- Apps can read the download size, ask whether a model is present, delete it, and name another base address for a mirror.
  The hashes still apply.
- Nothing starts by itself: the app decides when, and whether to use mobile data. No tokens, identifiers or analytics are
  sent. The docs say that Hugging Face sees the user's IP address, and suggest hosting a mirror.

Bundled models: Swift opens them straight from the app bundle. Android cannot open assets by path, so `fromAssets` copies
them out once, through the same partial-file step. The docs say that this stores them twice.

## Sample apps

- **iOS:** the existing demo moves to the package, as a local dependency, and loses its own wrapper, module map and Rust
  build step. It keeps its look and its timing display.
- **Android:** `examples/android`, a Compose app that another session is writing at this moment. Its `KittenTts.kt`,
  `AudioPlayer.kt` and `kitten_jni.c` are the starting point of the Kotlin package and move there. The app then uses the
  package and keeps its look, its fast mode and its comparison of CPU and Vulkan. Start only once that work is committed.
- Both download nano on first launch, with a progress bar **(call)**.

## Testing

- **Same sound:** for a fixed text, a fresh engine's samples on the CPU equal those of the Rust library on the same
  device. On the GPU they pass the same accuracy tier as the Rust library.
- **GPU:** on the OnePlus inside the sample app, including memory; and the fallback, where there is no suitable GPU.
- **Behaviour:** newest wins, cancel, stop, close during synthesis, empty text, emoji, NUL, unknown voice, bad speed.
- **Downloader:** against a local HTTP server: resume, ignored range, wrong hash, lost connection, cancel, full disk,
  mirror, and an update that changes one file of a model. One manual run against Hugging Face.
- **Where:** Swift on the Mac, in the iOS simulator and on the iPhone 14 Pro. Kotlin on the OnePlus phone; the minified
  (R8) build of the sample app too, since shrinking can break JNI. An arm64 emulator covers API 26 if an image runs.
- **As a customer:** a new empty project for each platform, using the release files from local folders and not the source
  tree, speaks, and then speaks in airplane mode. Repeated after publication with the real addresses, which cannot be
  tested before.
- **By ear:** the owner listens for gaps between pieces, and tries a phone call and unplugged headphones.

## Releases

- The crate, the Swift package and the Maven packages share one version, starting at 0.1.0, and one Git tag.
- **Swift:** the XCFramework is stripped of debug information, zipped, and attached to a GitHub release. `Package.swift`
  names its address and checksum, so the script builds first, writes the checksum, and only then is the tag made. For
  development, `Package.swift` uses a locally built XCFramework if there is one at a fixed, ignored path, so that Xcode
  finds it without shell variables; the script builds it, and the iOS demo's README says to run it first.
- **GitHub Actions:** the owner starts the workflow `Release` by hand with the version. It checks the version, notices and
  tests, compares the draft release's zip with the checksum in `Package.swift`, uploads the signed Maven files, and
  last publishes the draft, which makes the tag. The zip itself comes from the script on the Mac, because its checksum
  must be committed before the tag exists. Started by hand and not by a tag **(call)**: a tag without its file would
  break Swift users who update at that moment.
- **Maven:** signed, with sources and documentation, through the Central Portal, where an upload waits until the owner
  presses Publish. Native libraries are stripped and
  aligned for 16 KB pages.
- The repository is already public at `github.com/whyisitworking/kitten-oxide`, so releases can be attached there.

The owner's part: the Central token and signing key as secrets of this repository (the account and namespace exist, from
llama-bro), and the final go-ahead for each publication. All else is built and tested locally before that.

## Documentation

The README and `docs/apps.md` start with the package for each platform. The C and "build it yourself" routes stay, below.
Written down plainly: the Arm-only limits, including the setting an Xcode project needs when it also builds for Intel;
model sizes; and that this is an independent port, not a KittenML release.

## Order of work

1. Kotlin engine, playback and JNI, taken from the finished Android sample, which then uses the package.
2. Kotlin downloader.
3. Swift package with its downloader, and the iOS demo moved onto it.
4. Release scripts, customer tests, documentation.
5. Publication, with the owner.

## Left to the builder

File structure, exact signatures, plugin and tool versions, how the JNI library links to the Rust one, and test tooling.
