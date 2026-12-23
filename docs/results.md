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

## GPU

The optional [GPU mode](apps.md#gpu) against the CPU, on the same phone in the same session. Times faster than real time,
for about 70 seconds of speech; higher is better.

| | CPU | GPU | GPU, overlapping pieces |
|---|---|---|---|
| nano | 15 to 17× | 33× | 37× |
| pico | 31 to 32× | 60 to 61× | 66× |

One word takes 32 ms with nano instead of 67, and 20 ms with pico instead of 37.

- **How this was measured:** a phone with a Snapdragon 8 Elite (Adreno 830), 2026-12-23, `fast` mode, two threads, plugged
  in, from the command line. The phone held its fast cores to 1.69 GHz, so do not compare these with the figures above.
  On a cool phone the CPU is quicker and the gain smaller.
- **Accuracy:** on the GPU in standard mode, nano passes the `exact` tier for 12 of 12 chunks. pico passes `reduced` for 12
  of 12 and `exact` for 4 of 12.
- **Overlapping pieces:** the CPU prepares the next piece while the GPU works. This is `kt_synthesize_batch` in the C API.
- **Not tested:** other phones and GPUs, use inside an app, and battery use.

In `fast` mode the text model now runs on the GPU too, for pieces from 100 tokens, which is roughly 100 letters. Before
and after, in one later session on the same phone, two threads:

| | GPU, before | GPU, now | Overlapping pieces, before | Overlapping pieces, now |
|---|---|---|---|---|
| nano, cool phone | 44× | 54× | 52× | 68× |
| pico, cool phone | 79 to 81× | 81 to 86× | 93× | 112 to 116× |
| nano, at 1.69 GHz | 32× | 41× | 37× | 50× |
| pico, at 1.69 GHz | 59× | 70 to 71× | 66 to 67× | 82 to 83× |

Its audio passes `reduced` for 12 of 12 chunks with both models. Shorter pieces are as fast as before.

[Details](../engine/README.md#5-gpu-vocoder)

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
