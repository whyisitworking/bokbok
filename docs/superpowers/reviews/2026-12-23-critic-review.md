# Critic's review before 0.1.0

2026-12-23, of commit 2f66361, by a session that did not build the project. Fixes are on the branch
`claude/critic-review-fe6328`. Each finding is marked **fixed**, **proposed** or **needs the owner**.

## Verdict

**Not yet fit to release. It will be once three things are done.** One high-severity bug was found, and is fixed on the
branch.

1. **Take over fix F6 (C0).** Without it, ordinary pasted text such as SQL can freeze speech for a minute.
2. ~~Decide the API points A1 to A4.~~ Done on 2026-12-24: the owner chose to make all four, and they are on the branch.
3. **Run `scripts/release.sh` again, on the commit that will be released (R1).** `Package.swift` names a library built
   from the sources of 2f66361. Fixes F3 and F6 change `rust/`, and so do the two Metal commits on local main. The
   release workflow would stop at `library-sources.sh --check`.

Everything else can follow in a patch version.

## Decide before 0.1.0: the public API

### A1. Swift: new enum cases will break apps, and the advice against it gives a warning. Fixed

- **Where:** `KittenModel` (`KittenModel.swift:6`), `KittenError` (`KittenError.swift:6`), `Precision`;
  `docs/apps.md:89`.
- **Evidence:** the documentation says that minor versions may add cases, and asks for a `default`. With Swift 6.4, a
  `switch` that names all cases and has a `default` gives the warning "default will never be executed" (tried in a small
  package). People will remove it, and the next case stops their build.
- **Consequence:** Kokoro would add a model, and so break every exhaustive `switch`.
- **Fix:** put `@nonexhaustive` on the three enums, within `#if hasAttribute(nonexhaustive)`, since the attribute came
  with Swift 6.2.3 and the package supports older ones. Tried: a client then needs `@unknown default`, and gets no
  warning for it. Adding the attribute later is itself a breaking change
  ([SE-0487](https://github.com/swiftlang/swift-evolution/blob/main/proposals/0487-extensible-enums.md)). Change the
  advice to `@unknown default`.
- **Done** as proposed. `tests/customer/swift/run.sh` fails if the attribute gets lost.

### A2. Kotlin: `SpeechResult.usedGpu` does not fit `Accelerator`. Fixed

- **Where:** `KittenTts.kt:221`, next to the enum at line 31.
- **Consequence:** `Accelerator` is made to grow (an NPU is planned), but the result can only say GPU or not.
- **Fix:** `accelerator: Accelerator`, with the present rule: the CPU unless every piece ran on the accelerator.
- **Done** as proposed.

### A3. C: errors have no kind, so both wrappers read the English message. Fixed

- **Where:** `openingError` in `KittenModel.swift:39` and `KittenModel.kt:49`. They look for `nano.ktw: ` and
  `(os error `.
- **Consequence:** rewording a message in Rust changes the error type in Swift and Kotlin. An app told "damaged" deletes
  and downloads 95 MB again. Tests on both sides cover today's wording, so this is a trap, not a bug. Every user of the
  C API has to do the same.
- **Fix:** add `int kt_last_error_kind(void)` (file system, damaged file, unknown voice, speed, other) and use it in
  both wrappers. It is an addition, so it can also come later; the wrappers' API does not change.
- **Done**, with a kind for speech that is too long as well. The C++ engine lacks the function, and the header says so.

### A4. C: names and results that differ without a reason. Fixed

- `kt_tts_set_precision` returns the mode in effect. `kt_ctx_set_precision` returns 0, and refuses
  `KT_PRECISION_FP16_VOCODER` without the hardware where the other falls back (`capi.rs:211` and `:406`). Both
  `set_accelerator` functions return the one in use. A caller who writes `if (set_precision(...))` is right for one and
  wrong for the other.
- The default is 2 threads for `kt_tts` and 4 for `kt_ctx`.
- `kt_synthesize`, `kt_wav`, `kt_durations`, `kt_set_seed` and `kt_profile` work on a `kt_ctx` but lack its prefix.
- `kt_set_noise` and `kt_set_dump` are hooks for tests in the public header.
- **Fix:** make `kt_ctx_set_precision` behave like its namesake. Move the two hooks to a second header that is not
  shipped. Leave the other names: renaming them touches the Python tools for little gain.
- **Done**, in the C++ engine too. The hooks are declared in `engine/src/kitten_tts_test.h`. The library for Swift no
  longer shows them; other builds of the Rust library still do, for the Python tools.

### A5. Smaller ones

| What | Recommendation |
|---|---|
| **Kotlin, binary compatibility:** adding a parameter with a default to `open`, `speak`, `stream` or `download` breaks libraries that were compiled against the old one, and so does a new property of a `data class` ([Kotlin's guidelines](https://kotlinlang.org/docs/api-guidelines-backward-compatibility.html)) | Say in `docs/apps.md` that minor versions before 1.0 may need a recompile. `SpeechResult` and `DownloadProgress` could be plain classes |
| **Swift:** `KittenModelFiles(path: String)`, where Swift APIs use `URL` and Kotlin has a `File` | **Done** on 2026-12-24: `KittenModelFiles(url:)` |
| **Swift:** `KittenError.download(String)` cannot tell "no network" from "disk full". Kotlin keeps a `cause`, but it is no better for a full disk | An additional case or type later; with A1 this is not a breaking change |
| **Swift:** `deleteDownload()` blocks and throws; in Kotlin it suspends | **Done** on 2026-12-24 |
| **Spelling:** `licences` in both APIs, where the platforms write "licenses" | Keep, or change now |
| **Rust:** `Precision::HalfVocoder` and `Fastest` are `halfPrecision` and `fast` in Swift | Use one set of names. The crate is not published, so this can wait |

Speaking during a phone call may give different errors. Kotlin throws `Interrupted`, because Android refuses the audio
focus ([Android](https://developer.android.com/media/optimize/audio-focus)). In Swift a refused session becomes
`audioOutput` (`KittenTTS.swift:182`). Apple says that activation fails only if neither session allows mixing
([Apple](https://developer.apple.com/documentation/avfaudio/avaudiosession/setactive(_:options:))), and ducking allows
it, so it may not fail at all. **Try it on an iPhone** before deciding.

## Release and supply chain

### R1. The Swift library must be built again. Needs the owner. Must happen before 0.1.0

See the verdict. The check that guards this works as intended.

### R2. The release does not test the GPU code that it ships. Medium, proposed

- **Where:** `release.yml:149`, `scripts/release.sh:62`: `cargo test` without `--features vulkan`, while
  `kitten-oxide/build.gradle.kts` builds with it.
- **Consequence:** the GPU tests, and even the shader layout tests that need no GPU, never run in a release. With the
  feature on but no driver, the tests still say "ok".
- **Fix:** in `release.sh`, on the Mac, run the tests with `--features vulkan` and `KT_REQUIRE_GPU=1`. On GitHub, run
  them without the variable for the layout tests.

### R3. Nothing checks that the compiled shaders match their sources. Medium, proposed

All 15 `.spv` files were rebuilt with the NDK r29 compiler and are identical today. Somebody who changes a shader and
forgets `build.sh` would be noticed only by the GPU tests, see R2. Let the release run `build.sh` into another folder
and compare.

### R4. Gradle's own download was not checked. Low, fixed (F2)

### R5. `fetch_models.py` does not use the pinned revisions. Medium for the reference, proposed

`phase0/scripts/fetch_models.py:32` takes the newest revision and then overwrites `revisions.json`, while
`phase0/README.md` and `docs/apps.md` speak of pinned ones. The revisions agree today. After KittenML's next change,
goldens and converted models would change silently. Read `revisions.json`, and add `--update`. Not fixed, since the
Kokoro work changes this file.

### R6. The quick start downloads from `main`. Low, proposed

`README.md:96` uses `resolve/main`; the packages use a fixed revision. If the files on `main` move on, the README of
0.1.0 breaks.

## Correctness

### C0. Pasted SQL or code could freeze speech for a minute. High, fixed (F6)

- **Where:** `rust/src/fe/tts_norm.rs`. The time for a word grows with about the cube of its length, so the normalizer
  breaks runs of more than 80 characters. A later rule deletes the space before a comma, and none comes back before a
  quote: `,'a' ,'b' ,'c'` became one word again.
- **Evidence:** lines of `,'col1'` within the allowed 10,000 characters took 0.07 s for 1,000 characters, 4.9 s for
  5,000 and 53 s for 10,000, on a Mac. A phone should take longer. `stop()` returns at once, but the engine stays busy,
  so the next speech waits.
- **Now:** 9,900 characters start to speak after 0.26 s. All 15,111 reference texts still match Python at every stage.
- The C++ engine has the same rules in the same order, and was not changed.

### C1. A damaged model speaks silence and reports success. Medium, proposed

- **Where:** `audio.rs:28`, reached from `tts.rs:389`. `postprocess` turns NaN into silence.
- **Evidence:** pico with its second half zeroed opens, and "Hello there." gives 1.05 s of zeros with exit code 0.
- **Who is affected:** apps that bring or copy the model themselves. The downloaders compare SHA-256 first.
- **Fix:** return an error if no sample of a piece is finite. Not done here: nano also gives NaN in very long pauses, so
  first make sure that no real text gives a piece of nothing else. The file is one that the Kokoro work touches.

### C2. A small voices file could fill the memory. Medium, fixed (F3)

Voices could share their data in the file, but each was copied: 256 KB took 1.4 GB.

### C3. Android: an impossible port escaped as another exception. Medium, fixed (F1)

`download("http://localhost:99999/…")` threw `IllegalArgumentException`, not the documented `KittenException.Download`.
An app that reads its server's address from a setting would crash.

### C4. GPU, low, proposed

- `vulkan/device.rs:425`: a failed `queue_submit` does not set `failed`, against the comment at line 49. The next
  synthesis fails too and falls back, so speech is safe, but `accelerator()` says GPU until then.
- One piece that fails for its own reasons, such as memory, turns the GPU off for the engine's life. `Backend::fits`
  promises "this text only".
- `Gpu::submit(&self)` and `Gpu::texels` are safe functions with rules that only comments state. Nobody breaks them.
- `vulkan/mod.rs:570`: `unwrap_or_default` would hide a missing kernel. Not reachable today.
- `vulkan/mod.rs:9`: "about 90 steps" is 122.

### C5. Memory-mapped files behind a safe function. Low, proposed

`Model::load` and `KittenTts::open` are safe although changing the file meanwhile is undefined behaviour. The
documentation of `Model::load` says so; `KittenTts::open` should too.

### C6. Preparing a long text cannot be interrupted. Medium, proposed

`Frontend::run` has no check for cancelling. The slowest texts of 10,000 characters that remain, such as `a.b.a.b.` or
nothing but digits, take up to 1 s on a Mac. Check between sentences, or give it smaller sections. Smaller ones would
also bring the first sound sooner, but can change where the pieces end.

### C7. Small ones in the front end. Low

- 10,000 spaces take 0.3 s to say nothing: `\s+([.,!?;])` tries from each of them. Proposed.
- `fe/mod.rs:37` exports the `probe` module without the `probes` feature, which also hides unused functions from the
  lint. Proposed.
- `test_frontend.py` split its input at characters other than a line feed, and stopped on texts with U+0085. Fixed (F7).

## Tests

- **T1. Tests that pass without testing. Medium, proposed.** Without models, most Rust tests return and count as passed.
  `tts.rs`, `synthesis.rs`, `memory.rs`, `frontend.rs` and those in `capi.rs` also ignore `KT_MODELS`. The release
  downloads the models first, so releases are safe. Add `KT_REQUIRE_MODELS=1`, like `KT_REQUIRE_GPU`, set it in both
  release scripts, and have one function find the folder. `frontend.rs:282` also returns silently if the data file is
  there but does not load.
- **T2. `every_precision_works…` tests one precision on a Mac** unless `KT_ACCELERATE=0`. The release runs both. Low.
- **T3. No tests run on a push.** That is the owner's decision. The cost: a mistake is found only by the next release.
- The Swift and Kotlin tests are good: they check order, timing and cancellation at three moments, with fakes and the
  real output. Some require an answer within 50 ms, and could fail on a loaded machine.

## Structure and cleanup

### S1. `engine/` is two things, and says so wrongly. Medium, proposed

The Rust library needs its header, licences and converters. About 13,700 lines of C++ have no user outside `engine/`.
Its README says "the same C API", but the C++ lacks all nine `kt_tts_*` functions and two for the accelerator. It also
says that the port "is checked against" it, but the tests compare Rust with the Python results. **Recommendation:**
correct the two sentences once Kokoro is merged. After 0.1.0, tag the C++ engine and delete it, and move the header next
to `rust/`. Not before: the move changes the hash of R1.

### S2. Internal plans are public. Needs the owner

`docs/superpowers/` has instructions for agents, the owner's working rules and the bundle identifier
`com.suhel.KittenDemo`. Nothing links to it, and nothing in it is secret. Move it out of the repository, with this
report. It stays in the history.

### S3. `engine/gpu/` is a finished experiment. Low, proposed

14 files with no build instructions. `conv2.spv` and `conv2_f16.spv` are used nowhere. Delete it with S1.

### S4. Logic that exists twice

The rules for requests, playback and downloads are written once in Swift and once in Kotlin. That follows from the
decision to have no network code in Rust, and the two agree closely. The limits (speed 0.5 to 4, 64 threads) are copied
by hand into both, and the numbers of the C enums into Kotlin; Swift uses the constants of the header. Low.

## Documentation and licences

- **D1. Many figures in `engine/README.md` have no raw data in the repository.** Medium, proposed. This holds for all
  accuracy results, both GPU tables and the 2.65 GHz table. Every speed and memory figure in `README.md` and
  `docs/results.md` that has raw data was recomputed, and matches. Archive the graders' output, or label the rest "not
  archived".
- **D2. The phone results cannot be made again with the repository's tools.** Low, proposed. `kitten-bench` does not
  write the fields of the baseline files, and the iPhone app that measured is not there.
- **D3. int8 speed-up "1.43–1.53×"** (`engine/README.md:222`) leaves out the first of three rounds, which gave 0.97×.
  Low, proposed: say so.
- **D4. Python's documentation was in the test texts without a notice.** Low, fixed (F4). About 1,900 of 15,111 texts.
- **D5. `README.md` does not state the licence of the models** (Apache-2.0). Low, proposed.
- `phase0/README.md` still lists a native front end as not done. Low, proposed.

## Fixed on this branch

| | Commit | Test |
|---|---|---|
| F1 | Report an address with an impossible port as a failed download | `addressesThatCannotWork`, failed before |
| F2 | Have Gradle check the archive that it downloads for itself | Tried: the right sum passes, a wrong one is refused |
| F3 | Refuse voice files whose voices share their data | `rejects_voices_that_share_their_styles`, failed before |
| F4 | Name the source and licence of the test texts | |
| F5 | Correct a comment about kernels that exist by now | |
| F6 | Keep words short after the rules for punctuation, too | `long_runs_are_broken…`, failed before with SQL |
| F7 | Let the front end's comparison take texts with other line breaks | |

## Checked and found good

- **Hostile input:** about 3,100 damaged model files gave no crash, hang or invalid sound, but for C1
  and C2.
- **Text front end:** 3,756 new random texts match Python at every stage, and 61,000 random inputs gave no panic.
- **Threads and memory:** the thread pool, tensors and SIMD reads were read; AddressSanitizer passes on their unit
  tests. Results are the same with 1 to 16 threads.
- **Vulkan:** 43 tests with the Khronos validation layer and synchronisation checks gave no message, on a Mac.
- **Wrappers:** request, cancel, close and interruption logic in both languages; the JNI code; both downloaders, but for
  C3.
- **Release:** actions are pinned by hash, secrets reach only the steps that need them, permissions are minimal. The
  five pinned model files are on Hugging Face with the expected sizes and checksums.
- **Licences:** `make-licences.sh --check` passes. No key, token or home path was found in the tracked files or history.
- **Lints:** Clippy (all features), `cargo fmt` and actionlint are clean. shellcheck has style remarks only, Android
  lint six harmless warnings.

## Not checked

- **The Metal code** (07551ed, 885076b) and the Kokoro work, both outside this review.
- **Any phone.** Phone calls, headphones, Bluetooth, battery, other GPUs than the Mac's, Cortex-A cores without half
  precision.
- **Agreement of the sound with PyTorch.** The golden files of the network are not in this checkout.
- The release workflow itself, Maven Central, signing, and `tests/customer/`.
- Legal questions. The remarks on licences are a reader's, not a lawyer's.
