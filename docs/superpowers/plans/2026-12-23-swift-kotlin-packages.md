# Swift and Kotlin Packages Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An app developer adds one dependency from SPM or Maven and gets on-device speech, with playback and an optional model download.

**Architecture:** Two hand-written wrappers over the `kt_tts_*` functions in `engine/include/kitten_tts.h`. Each has three layers: an engine that owns one native thread, a player behind a small interface that tests can replace, and a model store that downloads or unpacks files. Release scripts build the prebuilt libraries.

**Tech Stack:** Rust 1.90+, Swift 6 tools (Xcode 16+), AVFoundation, URLSession; Kotlin, coroutines, AGP, CMake with NDK r29, AudioTrack, HttpURLConnection.

**Spec:** `docs/superpowers/specs/2026-12-23-swift-kotlin-packages-design.md`

## Global Constraints

- iOS 16.4, macOS 13.3, Android API 26. arm64 only. English only.
- The Rust crate's public API and the C header do not change. No new Rust dependencies.
- `kitten-oxide` (Android) requests no permissions. Only `kitten-oxide-download` adds `INTERNET`.
- No package contains model files. Nothing downloads unless the app asks.
- Group `io.github.whyisitworking`, Kotlin package `io.github.whyisitworking.kittenoxide`, version `0.1.0` everywhere.
- The GPU is off by default, and exists in the Kotlin API only.
- Never commit the owner's signing settings (`DEVELOPMENT_TEAM`, `com.suhel.KittenDemo`) in `examples/ios`.
- Never claim speech recognition, or that this is the first or only Rust port.
- Prose and comments follow the repository's style: short, plain, British spelling (`licences`).
- Work in a worktree on branch `packages`, with local commits. **Never push, tag, release or upload without the owner's word.**
- Models are git-ignored, so a worktree lacks them. Tests read the folder from `KT_MODELS` (default `engine/models`) and **fail**, not skip, when it is missing.

## Order

Swift (tasks 2 to 5) comes before Android (6 to 9), the reverse of the spec: Android starts from `examples/android`, which another session has not committed yet. **Gate for task 6:** `git log main -- examples/android` shows a commit; merge `main` into `packages` first. If the gate opens early, the two parts can swap.

## Review Focus

1. A Wi-Fi login page answers a download with HTML and status 200: `download` throws, and no such file is ever opened as a model. (Tasks 4, 8)
2. The app is killed halfway through a download or an asset copy: the next launch finishes the job and does not take half a model for a whole one. (Tasks 4, 8)
3. The sound moves to Bluetooth in the middle of a text: `speak` goes on or throws `interrupted`, and never hangs. (Tasks 3, 7)
4. Text with nothing to say, such as `"🙂"`, `"..."` or `" \n"`: `speak` returns without an error and without hanging. (Tasks 2, 6)
5. Two engines speak at once, or one is opened right after another is closed: neither crashes nor disturbs the other. (Tasks 2, 6)

## Files

| Path | Responsibility |
|---|---|
| `scripts/make-licences.sh` | One text of all notices, copied into both packages |
| `scripts/build-xcframework.sh` | Rust to `swift/Artifacts/CKittenOxide.xcframework` (ignored) |
| `scripts/release.sh` | Local release files, and the checksum in `Package.swift` |
| `Package.swift`, `swift/CKittenOxide/module.modulemap` | Manifest; makes the C header importable |
| `swift/Sources/KittenOxide/` | `KittenTTS.swift` (public class), `Engine.swift` (native thread), `Player.swift`, `KittenModel.swift`, `ModelStore.swift`, `KittenError.swift`, `Resources/` |
| `swift/Tests/KittenOxideTests/` | `EngineTests`, `SpeakTests`, `ModelStoreTests`, `TestServer` |
| `android/kitten-oxide/` | `KittenTts.kt`, `Engine.kt`, `Player.kt`, `KittenModel.kt`, `KittenException.kt`, `kitten_jni.c` |
| `android/kitten-oxide-download/` | `Download.kt`, `ModelStore.kt` |
| `tests/customer/swift`, `tests/customer/android` | Minimal apps that use only release files |

## Behaviour cases

Both platforms implement these, under these names, in their own style. `text` is `"One more sentence about the kitten and the moon. "` repeated 40 times, which gives at least 4 pieces. The model is pico.

| Name | Assertion |
|---|---|
| `sameSamplesAsTheCApi` | `stream("Hello there.")` on a fresh engine equals, sample for sample, a direct `kt_tts_open/start/next` loop with 2 threads |
| `voicesStartWithTheDefault` | `voices` has 4 names, and speaking without a voice equals speaking with `voices[0]` |
| `computesOnlyOnDemand` | after taking 1 piece of `text` and waiting 1 s, at most 2 pieces have been computed |
| `newestWins` | with one stream of `text` open after 1 piece, a second one completes, and the first then throws `interrupted` |
| `abandonedStreamDoesNotBlock` | taking 1 piece and dropping the stream; the next request completes |
| `cancelEndsWithCancellation` | a cancelled request throws the platform's cancellation error; the engine then speaks again |
| `closeReturnsAtOnce` | `close()` while a piece is being computed returns within 50 ms; later calls throw `closed`; closing twice is fine |
| `oddTexts` | `""`, `" \n"`, `"..."`, `"🙂"`, `"a\u0000b"` all finish without an error; `""` gives no samples |
| `badInput` | voice `"nobody"` throws `unknownVoice`; speeds `0.49`, `4.01` and NaN throw `speedOutOfRange`; voice `"ELEANOR"` works |
| `missingAndDamagedModels` | no `pico_en.ktv` throws `modelMissing` naming it; a `pico.ktw` of 100 zero bytes throws `modelDamaged` |
| `twoEngines` | two engines stream at the same time, each equal to its result alone; closing one leaves the other working, and a third opened right after works too |

---

### Task 1: One licence text for both packages

**Files:** Modify `engine/THIRD_PARTY_NOTICES.md`; create `engine/licenses/ISC-libloading.txt`, `MIT-ash.txt`, `MIT-cfg-if.txt`, `scripts/make-licences.sh`; generated and committed: `swift/Sources/KittenOxide/Resources/licences.txt`, `android/kitten-oxide/src/main/res/raw/kitten_oxide_licences.txt`

**Interfaces:** Produces `scripts/make-licences.sh [--check]`; `--check` exits 1 if a copy is out of date.

- [ ] **Step 1:** Add `ash` 0.38.0, `libloading` 0.8.9 (ISC) and `cfg-if` 1.0.5 to the notices, as "linked in by the `vulkan` feature, so in the Android package". Take the licence texts from `~/.cargo/registry/src/*/<crate>/`.
- [ ] **Step 2:** Write the script: the project's `LICENSE`, the notices, then every file in `engine/licenses`, each under a line with its name, to both targets.
- [ ] **Step 3:** Run `scripts/make-licences.sh && scripts/make-licences.sh --check && grep -c libloading swift/Sources/KittenOxide/Resources/licences.txt`. Expected: exit 0 and a count above 0. Append a line to one copy; `--check` must exit 1; regenerate.
- [ ] **Step 4:** Commit: `Collect the licence texts for the packages`

### Task 2: Swift engine

**Files:** Create `scripts/build-xcframework.sh`, `Package.swift`, `swift/CKittenOxide/module.modulemap`, `KittenTTS.swift`, `Engine.swift`, `KittenModel.swift`, `KittenError.swift`, `Resources/PrivacyInfo.xcprivacy`, `EngineTests.swift`; modify `.gitignore` (`/swift/Artifacts/`, `/.build/`, `/.swiftpm/`)

**Interfaces:** Produces:

```swift
public enum KittenError: LocalizedError, Equatable {
    case modelMissing(file: String), modelDamaged(String), unknownVoice(String), speedOutOfRange(Float)
    case interrupted, closed, audioOutput(String), download(String), engine(String)
}
public enum KittenModel: String, CaseIterable, Sendable { case nano, pico }
public struct KittenModelFiles: Sendable, Equatable { public let path: String; public init(path: String) } // ".../nano"
public final class KittenTTS: Sendable {
    public enum Precision: Sendable { case exact, halfPrecision, fast }
    public static let sampleRate = 24_000
    public static let licences: String
    public let voices: [String]
    public init(_ files: KittenModelFiles, threads: Int = 2, precision: Precision = .exact) async throws
    public func stream(_ text: String, voice: String? = nil, speed: Float = 1) -> SpeechStream // AsyncSequence of [Float]
    public func close()
}
// internal, for task 3
struct Piece: Sendable { let samples: [Float]; let computing: Duration }
final class Engine: Sendable {
    func begin(text: String, voice: String?, speed: Float) async throws -> Int  // request number; ends the one before
    func next(_ request: Int) async throws -> Piece?                            // nil at the end
    func end(_ request: Int)
    func close()
}
```

- [ ] **Step 1:** Write the build script: `cargo rustc --release --lib --crate-type staticlib` for `aarch64-apple-ios`, `aarch64-apple-ios-sim` and `aarch64-apple-darwin`, with `IPHONEOS_DEPLOYMENT_TARGET=16.4` and `MACOSX_DEPLOYMENT_TARGET=13.3`; `strip -S`; `xcodebuild -create-xcframework` with the header and module map (module `CKittenOxide`). Leave out the `vulkan` feature.
- [ ] **Step 2:** Run it. Expected: three slices in `Info.plist`; `nm -gU` on each lists `_kt_tts_open`.
- [ ] **Step 3:** Write `Package.swift`: tools 6.0, the platforms above, product and target `KittenOxide`, linked framework `Accelerate`, `Resources` processed. The binary target is `swift/Artifacts/CKittenOxide.xcframework` if that exists under `Context.packageDirectory`, else a `url:` and `checksum:` held in two constants at the top, which task 10 fills in.
- [ ] **Step 4:** Write all behaviour cases as `EngineTests`. Run `swift test`. Expected: they fail to compile, for lack of the types.
- [ ] **Step 5:** Implement. Use one serial `DispatchQueue` per engine, with continuations; an actor would compute on Swift's shared pool. Read `kt_last_error` inside the same queue block as the failed call. `end` and `close` set a locked flag and return; the queue frees the handle last. Check the files, voice and speed before calling C, because its errors have no codes.
- [ ] **Step 6:** Write the privacy manifest: no tracking, no collected data, and reasons for the listed APIs that `nm -u` finds in the library or that the package uses: expected are file timestamps (`stat`, C617.1), system boot time (`mach_absolute_time`, 35F9.1) and, from task 4, disk space (E174.1). Check the codes against Apple's current list.
- [ ] **Step 7:** Run `swift test`, `KT_ACCELERATE=0 swift test`, then in the simulator `TEST_RUNNER_KT_MODELS=$PWD/engine/models xcodebuild test -scheme KittenOxide -destination 'platform=iOS Simulator,name=<an installed iPhone>'`. Expected: all pass, without concurrency warnings.
- [ ] **Step 8:** Commit: `Add the Swift package: engine and streaming`

### Task 3: Swift playback

**Files:** Create `Player.swift`, `SpeakTests.swift`; modify `KittenTTS.swift`

**Interfaces:** Consumes `Engine`, `Piece`. Produces:

```swift
public struct SpeechResult: Sendable, Equatable { public let audio, computing, firstAudio: Duration }
extension KittenTTS {
    @discardableResult
    public func speak(_ text: String, voice: String? = nil, speed: Float = 1) async throws -> SpeechResult
    public func stop()
}
// KittenTTS.init gains `managesAudioSession: Bool = true` (no effect on macOS)
protocol AudioOutput: Sendable {
    func start(onInterruption: @escaping @Sendable () -> Void) throws
    func enqueue(_ samples: [Float]) async   // returns once fewer than 2 pieces are waiting
    func finish() async                      // returns once all has been heard, or after stop()
    func stop()                              // silent at once; releases every waiting call
}
```

- [ ] **Step 1:** Write `SpeakTests` with a fake `AudioOutput`:
  - `returnsAfterTheLastSample`: `speak` has not returned while `finish` is held; its `audio` equals the samples received / 24000.
  - `staysTwoPiecesAhead`: with a fake that never consumes, at most 3 pieces of `text` are computed.
  - `stopReturnsNormally`: `stop()` calls `output.stop()` within 50 ms, and `speak` returns.
  - `cancelThrowsCancellation`, `interruptionThrowsInterrupted` and `newSpeakInterruptsTheOld`, as named.
  - `nothingToSay`: `""` returns zero durations without starting the output.
  - `startFailure`: a throwing `start` surfaces as `audioOutput`.
  - `stopEndsAStream`: `stop()` ends an open `stream` without an error.
- [ ] **Step 2:** Run `swift test --filter SpeakTests`. Expected: fails to compile.
- [ ] **Step 3:** Implement `speak`, `stop` and the real player from `examples/ios/KittenDemo/AudioPlayer.swift`. The session is `.playback`, `.spokenAudio`, `.duckOthers`. These end the speech as interrupted: `interruptionNotification` (began), `routeChangeNotification` with `oldDeviceUnavailable`, `mediaServicesWereReset`. On `AVAudioEngineConfigurationChange` (Bluetooth), restart the engine and go on, or interrupt if that fails. The library already puts the pauses between pieces, so add none.
- [ ] **Step 4:** Run `swift test`. Expected: pass. Add two tests of the real player, for the Mac and the simulator: `realPlayer`: one sentence returns within 0.5 s of the audio's length plus the time to the first audio; `outputChanges`: after posting `AVAudioEngineConfigurationChange` in the middle, `speak` returns or throws `interrupted` within the same time plus 1 s.
- [ ] **Step 5:** Commit: `Play speech from the Swift package`

### Task 4: Swift model download

**Files:** Create `ModelStore.swift`, `ModelStoreTests.swift`, `TestServer.swift` (a small HTTP server on `NWListener`); modify `KittenModel.swift`

**Interfaces:** Produces:

```swift
public struct DownloadProgress: Sendable { public let received, total: Int64; public var fraction: Double }
extension KittenModel {
    public static let defaultSource: URL   // https://huggingface.co/gareeeb/kitten-oxide/resolve/<revision>/tts/
    public var downloadSize: Int64 { get }
    public func isDownloaded() -> Bool
    public func download(from source: URL = defaultSource,
                         progress: @escaping @Sendable (DownloadProgress) -> Void = { _ in }) async throws -> KittenModelFiles
    public func deleteDownload() throws
    public func bundled(in bundle: Bundle = .main) throws -> KittenModelFiles
}
struct ModelFile { let name: String; let size: Int64; let sha256: String }
struct ModelStore { init(root: URL, revision: String, files: [KittenModel: [ModelFile]]) } // tests pass small files
```

The revision, sizes and hashes are those in the spec's Downloader table. Files live in `<Application Support>/kitten-oxide/<revision>/`, partial ones as `<name>.part`, and the root is excluded from backup.

- [ ] **Step 1:** Write `ModelStoreTests` against `TestServer`, with files of a few hundred KB:
  - `downloadsAndVerifies`: names, bytes and final progress of 1.0; a second call makes 0 requests.
  - `resumes`: after the connection drops at half, the next call sends `Range: bytes=<half>-`, and the bytes match.
  - `serverIgnoresRange`: a 200 to a range request restarts the file, and the bytes match.
  - `wrongHash`: same size, other bytes: throws `download`, and neither the file nor its partial remains.
  - `loginPage`: HTML with status 200 throws `download`; `isDownloaded()` is false.
  - `httpError`: 404 and 503 throw `download` with the status in the message.
  - `killedHalfway`: with one whole file and one `.part` on disk, `isDownloaded()` is false, and `download` fetches only the rest.
  - `partialAlreadyComplete`: a `.part` of full size is checked and renamed without a request.
  - `cancelKeepsPartial`; `twoCallsOneDownload`: two calls at once make one request per file.
  - `noSpace`: with a stubbed free space of 1 KB, throws `download` before any request.
  - `sharedFile`: nano, then pico: `en_frontend.ktf` is requested once; deleting nano leaves pico complete.
  - `newRevision`: one of three hashes changes: only that file is requested; pico's old files stay until pico is updated.
  - `followsRedirects`: the range survives a 302 to another path, as on Hugging Face.
  - `bundled`: all three files present gives a path; one missing throws `modelMissing` with its name.
- [ ] **Step 2:** Run them. Expected: fails to compile.
- [ ] **Step 3:** Implement with a `URLSessionDataTask` delegate that writes blocks to the file (`URLSession.bytes` hands out single bytes and is slow), a session without cache or cookies, and CryptoKit. Hash the finished `.part`, then rename it. Reuse unchanged files from older revisions by hard link. Presence means name and size.
- [ ] **Step 4:** Run `swift test`. Expected: pass. By hand, once: download pico from Hugging Face, interrupt it, resume, and speak.
- [ ] **Step 5:** Commit: `Download models from the Swift package`

### Task 5: iOS demo on the package

**Files:** Modify `examples/ios/KittenDemo.xcodeproj/project.pbxproj`, `SpeechModel.swift`, `ContentView.swift`, `examples/ios/README.md`; delete `KittenTTS.swift`, `AudioPlayer.swift`, `CKittenTTS/`, `build-library.sh`

**Interfaces:** Consumes the public API of tasks 2 to 4 only.

- [ ] **Step 1:** Add the repository root as a local package and remove the build script phase, its search paths and `-lkitten_oxide`. First launch downloads nano with a progress bar, a Cancel and a Retry button. Timings come from `SpeechResult`. Add a licence screen with `KittenTTS.licences`. Keep the look.
- [ ] **Step 2:** Rewrite the README's steps: `scripts/build-xcframework.sh`, then open the project.
- [ ] **Step 3:** Build and run in the simulator: download, speak, stop, quit, relaunch, speak without a new download. Take a screenshot of each state.
- [ ] **Step 4:** Run `git diff main -- examples/ios | grep -E 'DEVELOPMENT_TEAM|com.suhel'`. Expected: nothing.
- [ ] **Step 5:** Commit: `Use the Swift package in the iOS demo`
- [ ] **Step 6 (owner):** On the iPhone 14 Pro: speed as before (about 40× real time), gaps between pieces, a phone call, unplugged headphones, Bluetooth, airplane mode.

### Task 6: Kotlin engine

Check the gate under **Order** first.

**Files:** Create `android/` (settings, version catalogue and wrapper from `examples/android`), `android/kitten-oxide/build.gradle.kts`, `consumer-rules.pro`, `src/main/cpp/{CMakeLists.txt,kitten_jni.c}`, `KittenTts.kt`, `Engine.kt`, `KittenModel.kt`, `KittenException.kt`, `src/androidTest/.../EngineTest.kt`

**Interfaces:** Produces:

```kotlin
sealed class KittenException(message: String, cause: Throwable? = null) : Exception(message, cause) {
    // UnsupportedDevice, ModelMissing(file), ModelDamaged, UnknownVoice(voice), SpeedOutOfRange(speed),
    // Interrupted, Closed, AudioOutput, Download, Engine
}
enum class KittenModel { NANO, PICO }
class KittenModelFiles(val path: File)                 // ".../nano"
enum class Precision { EXACT, HALF_PRECISION, FAST }
enum class Accelerator { CPU, GPU }
class KittenTts : AutoCloseable {
    val voices: List<String>
    val accelerator: Accelerator                       // in use now
    val acceleratorProblem: String?                    // why GPU was not possible at opening
    fun stream(text: String, voice: String? = null, speed: Float = 1f): Flow<FloatArray>
    override fun close()
    companion object {
        const val SAMPLE_RATE = 24_000
        val isSupported: Boolean
        fun licences(context: Context): String
        suspend fun open(context: Context, files: KittenModelFiles, threads: Int = 2,
                         precision: Precision = Precision.EXACT, accelerator: Accelerator = Accelerator.CPU): KittenTts
    }
}
internal class Piece(val samples: FloatArray, val computing: Duration, val accelerator: Accelerator)
internal class Engine { suspend fun begin(text: String, voice: String?, speed: Float): Int; suspend fun next(request: Int): Piece?; fun end(request: Int); fun close() }
```

- [ ] **Step 1:** Set up the library module: API 26, `arm64-v8a`, NDK r29, Java 17 bytecode, Kotlin language and API version 2.2 so that older projects can use it, `explicitApi()`. Move the Rust build task and JNI file over from the demo; rename the JNI functions; keep `--features vulkan` and 16 KB alignment. `consumer-rules.pro` keeps the `Native` class and its methods.
- [ ] **Step 2:** Write all behaviour cases as `EngineTest`, with pico as test-only assets taken from `KT_MODELS`, and these:
  - `cpuIsTheDefault`: `accelerator == CPU` and `acceleratorProblem == null`.
  - `gpuSpeaksOrSaysWhyNot`: after opening with GPU, either `accelerator == GPU`, or it is CPU with a non-empty problem; `text` streams to its end in both cases.
- [ ] **Step 3:** Run `cd android && ./gradlew :kitten-oxide:connectedAndroidTest` with the OnePlus connected. Expected: fails to compile.
- [ ] **Step 4:** Implement from the demo's `KittenTts.kt`: one single-thread executor per engine. Cancellation must return at once, although the native call goes on. `isSupported` is true if the device lists `arm64-v8a` and the library loads; it never throws.
- [ ] **Step 5:** Run the tests again. Expected: pass on the phone, with `accelerator == GPU` in the GPU case. Run them on an arm64 emulator too, API 26 if its image starts, else the oldest that does; record which.
- [ ] **Step 6:** Run `llvm-readelf -l` on both `.so` files of the AAR: every `LOAD` is aligned to `0x4000`. The merged manifest has no `uses-permission`.
- [ ] **Step 7:** Commit: `Add the Android library: engine and streaming`

### Task 7: Kotlin playback

**Files:** Create `Player.kt`, `src/test/.../SpeakTest.kt`, `src/androidTest/.../PlayerTest.kt`; modify `KittenTts.kt`

**Interfaces:** Consumes `Engine`, `Piece`. Produces `data class SpeechResult(val audio: Duration, val computing: Duration, val firstAudio: Duration, val usedGpu: Boolean)` (true only if the GPU did every piece), `suspend fun speak(text, voice, speed): SpeechResult`, `fun stop()`, the option `managesAudioFocus: Boolean = true` of `open`, and an internal `AudioOutput` with the same four functions as in task 3.

- [ ] **Step 1:** Write `SpeakTest` on the JVM with a fake engine and output: the cases of task 3, step 1, and `usedGpuNeedsEveryPiece`.
- [ ] **Step 2:** Run `./gradlew :kitten-oxide:testDebugUnitTest`. Expected: fails to compile.
- [ ] **Step 3:** Implement from the demo's `AudioPlayer.kt`. Loss of focus, a refused request, and `ACTION_AUDIO_BECOMING_NOISY` give `Interrupted`; `LOSS_TRANSIENT_CAN_DUCK` lowers the volume to 0.2 until focus returns. Wait for the end by the playback position, with a limit of 1 s without progress, so that a dead output cannot hang `speak`.
- [ ] **Step 4:** Write `PlayerTest` on the phone: one sentence returns within 0.5 s of the audio's length plus the time to the first audio; requesting focus from the test in the middle throws `Interrupted`.
- [ ] **Step 5:** Run both suites. Expected: pass. Commit: `Play speech from the Android library`

### Task 8: Kotlin download and assets

**Files:** Create `android/kitten-oxide-download/` (`build.gradle.kts`, manifest with `INTERNET`, `Download.kt`, `ModelStore.kt`, `src/test/.../ModelStoreTest.kt`); modify `KittenModel.kt`; create `src/androidTest/.../AssetsTest.kt`

**Interfaces:** Produces, in package `io.github.whyisitworking.kittenoxide.download`:

```kotlin
data class DownloadProgress(val received: Long, val total: Long) { val fraction: Float }
val KittenModel.downloadSize: Long
fun KittenModel.isDownloaded(context: Context): Boolean
suspend fun KittenModel.download(context: Context, source: String = DEFAULT_SOURCE, onProgress: (DownloadProgress) -> Unit = {}): KittenModelFiles
suspend fun KittenModel.deleteDownload(context: Context)
```

and in the engine package `suspend fun KittenModel.fromAssets(context: Context, folder: String = "kitten"): KittenModelFiles`.

- [ ] **Step 1:** Write `ModelStoreTest` on the JVM with the JDK's `HttpServer`: every case of task 4, step 1, except `bundled`.
- [ ] **Step 2:** Run `./gradlew :kitten-oxide-download:testDebugUnitTest`. Expected: fails to compile.
- [ ] **Step 3:** Implement with `HttpURLConnection` on `Dispatchers.IO`, in `noBackupFilesDir/kitten-oxide/<revision>/`, with the same rules, revision and hashes as task 4. Cancelling disconnects.
- [ ] **Step 4:** Implement `fromAssets`: copy to `noBackupFilesDir/kitten-oxide/assets-<lastUpdateTime>/` as `.part`, rename, then delete copies from older app versions. `AssetsTest`: a second call copies nothing; a leftover `.part` is replaced; a missing asset throws `ModelMissing` with its name.
- [ ] **Step 5:** Run both modules' tests. Expected: pass. By hand, once: download pico on the phone, turn Wi-Fi off halfway, resume, speak.
- [ ] **Step 6:** Commit: `Download models from the Android library`

### Task 9: Android sample on the package

**Files:** Modify `examples/android/settings.gradle.kts`, `app/build.gradle.kts`, `SpeechModel.kt`, `SpeechScreen.kt`, its README if there is one; delete its `KittenTts.kt`, `AudioPlayer.kt` and `cpp/`

- [ ] **Step 1:** Depend on both Maven coordinates, replaced by `includeBuild("../../android")`. First launch downloads nano, as in task 5. Keep fast mode and the CPU and Vulkan table: precision and accelerator are options of `open`, so changing one closes the engine and opens another.
- [ ] **Step 2:** Turn on R8 (`isMinifyEnabled`, `isShrinkResources`) for release, install that build on the OnePlus, and go through: download, speak on CPU and GPU, stop, relaunch in airplane mode. Take screenshots.
- [ ] **Step 3:** Record in `docs/results.md`: speed on CPU and GPU inside the app, and memory from `dumpsys meminfo` while speaking. State the conditions.
- [ ] **Step 4:** Commit: `Use the Android library in the sample`
- [ ] **Step 5 (owner):** Listen for gaps; try a call, unplugged headphones and Bluetooth.

### Task 10: Release files and customer tests

**Files:** Create `scripts/release.sh`, `tests/customer/swift/`, `tests/customer/android/`; modify both `build.gradle.kts` files (the `com.vanniktech.maven.publish` plugin, POM with name, description, Apache-2.0, developer and repository), `Package.swift`

**Interfaces:** Produces `scripts/release.sh 0.1.0`, which writes `dist/` (ignored) and publishes nothing.

- [ ] **Step 1:** Write the script. It stops on a dirty tree, on versions that differ between `rust/Cargo.toml`, the Android build and its argument, or if `make-licences.sh --check` fails. It runs the tests that need no phone; builds and zips the XCFramework (`ditto -c -k --keepParent`); writes `swift package compute-checksum` and the address `https://github.com/whyisitworking/kitten-oxide/releases/download/<version>/CKittenOxide.xcframework.zip` into `Package.swift`; and publishes the Maven files, with sources and documentation, to `dist/maven`.
- [ ] **Step 2:** Run it. Check that `CKittenOxide.xcframework.zip`, two AARs, two POMs and their sources and documentation exist, and that `libkitten_oxide.so` is under 2 MB.
- [ ] **Step 3:** Write the customer apps. The Swift one uses a copy of the manifest and sources in a temporary folder, with the zip's contents at `swift/Artifacts`. The Android one uses `dist/maven` as its only source for the group, without `includeBuild`. Each downloads pico, speaks a sentence and prints the result.
- [ ] **Step 4:** Run each, then again offline. Expected: a result with audio longer than 1 s, both times. Commit: `Add the release script and customer tests`

- [ ] **Step 5:** Write `.github/workflows/release.yml`, started by hand (`workflow_dispatch`) with the version, after llama-bro's. Default permission `contents: read`; actions pinned to commits; secrets only in the step that needs them; the version reaches shell code through the environment. Jobs:
  - `check`: refuses a version other than the sources', a run not on `main`, and an existing tag; runs `make-licences.sh --check`, the Rust tests and `testDebugUnitTest` with the Rust version that the notices name; downloads the zip of the draft release and compares its checksum with `Package.swift`.
  - `maven`: `publishToMavenCentral` with `automaticRelease = false`, from the secrets `MAVEN_CENTRAL_USERNAME`, `MAVEN_CENTRAL_PASSWORD`, `SIGNING_KEY`, `SIGNING_KEY_PASSWORD`; stops with a clear message if one is missing.
  - `release` (`contents: write`): publishes the draft on the checked commit, which makes the tag.
  - A choice `dry run`, on by default, uploads and publishes nothing and keeps the Maven files as a workflow artifact.
- [ ] **Step 6:** Check it with `actionlint` if installed, and run each job's commands locally. It first runs on GitHub in task 12, after a push the owner has agreed to. Commit: `Add the release workflow`

### Task 11: Documentation

**Files:** Modify `README.md`, `docs/apps.md`, `rust/README.md`, `examples/ios/README.md`; create `docs/releasing.md`

- [ ] **Step 1:** Put the package route first for each platform: the dependency line and the three-line example, copied from code that compiles in the customer apps. Keep C and "build it yourself" below. Remove the hand-written JNI example and "There are no ready-made packages yet".
- [ ] **Step 2:** Cover: model sizes; bundling, and that Android then stores the files twice; `EXCLUDED_ARCHS` for projects that also build for Intel; 32-bit phones and `isSupported`; the GPU option with its limits; background audio on both platforms; the Now Playing setup for apps that read long texts, so that headphones taken out of the ears stop the speech (iOS: `managesAudioSession: false`, a session that does not mix, `pauseCommand` calling `stop()`, in code that compiles; Android: what the official documentation says about media sessions, tried or marked as untried); that Hugging Face sees the user's IP address, and how to use a mirror.
- [ ] **Step 3:** Write `docs/releasing.md`: the owner's one-time setup (the four secrets in this repository's settings, never in a file), then the order: run the script; commit `Package.swift`; push; draft a GitHub release on that commit with the zip of that same run attached (a rebuilt one has another checksum); run the workflow `Release`, first dry, then for real; press Publish in the Central Portal; repeat the customer tests with the real addresses.
- [ ] **Step 4:** Follow every link and run every command once. Commit: `Document the Swift and Kotlin packages`

### Task 12: Publication (owner)

- [ ] **Step 1:** Show the owner `dist/`, the test results and what remains untested. Ask separately before each of: push, GitHub release, Maven Central. A version on Central can never be changed or removed.
- [ ] **Step 2:** Repeat the customer tests with the real addresses, and report.
