# Speed and accuracy

## Speed

Time to make 10 seconds of speech with nano on a Snapdragon 8 Elite. Shorter is better.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-dark.svg">
  <img src="images/speed-light.svg" width="100%" alt="kitten-oxide against ONNX Runtime. 1 thread: 1,269 and 1,522 ms. 2 threads: 652 and 912 ms. 8 threads: 368 and 794 ms.">
</picture>

A short "Hello there." takes 61 ms on two threads, against 226 ms with ONNX Runtime. Peak memory is 189 MB against
358 MB.

How this was measured:

- **Android:** a OnePlus phone with a Snapdragon 8 Elite, 2026-12-22, fast cores held at 3.51 GHz, mean of two
  alternating rounds. This was an earlier version of the engine; the current one has not been timed against ONNX Runtime
  yet. ONNX Runtime ran KittenML's int8 model, a 17 MB file against 65 MB here.
- **iPhone:** the [demo app](../examples/ios/README.md#status) on an iPhone 14 Pro, 2026-12-23. Each figure is a single
  reading: 39× for a text of 78 seconds, 44× for one of 3.58 seconds.
- **Heat:** phones slow down as they warm up. A later, hotter run on the Android phone took twice as long.

[All results](../engine/README.md#results) · [Raw data](../engine/baselines)

## Accuracy

The library is compared with KittenTTS' own Python and PyTorch code. Results of 2026-12-23:

| | Phone, nano | Mac, nano and pico |
|---|---|---|
| Text processing, every step identical | 15,111 of 15,111 texts | 15,111 of 15,111 texts |
| Audio, `exact` tier | 12 of 12 chunks | 12 of 12 chunks, each model |
| Audio in `fast` mode, `reduced` tier | 12 of 12 chunks | runs as standard mode |

A chunk is a stretch of up to 350 phonemes. Among other checks, `exact` requires every sound to have the same length and
the waveform to match at 25 dB or better; the phone reached 37 to 73 dB. `reduced` allows 25 ms of difference per
sound. [How the tiers work](../phase0/README.md#acceptance-tiers) ·
[Run the tests](../rust/README.md#test)
