# Speed and accuracy

## Speed

Time to make 10 seconds of speech with nano on a Snapdragon 8 Elite, with two threads. Shorter is better.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-dark.svg">
  <img src="images/speed-light.svg" width="100%" alt="Time to make 10 seconds of speech. ONNX Runtime, int8 model: 908 ms. kitten-oxide, standard: 578 ms, fast: 399 ms, fast on the GPU: 223 ms.">
</picture>

A short "Hello there." takes 48 ms in standard mode and 34 ms in `fast` mode, against about 204 ms with ONNX Runtime.

### Android

Times faster than real time, on a OnePlus phone with a Snapdragon 8 Elite. Higher is better.

| nano | 1 thread | 2 threads | 8 threads | Peak memory, 2 threads |
|---|---|---|---|---|
| ONNX Runtime, int8 model | 6.5× | 11× | 13× | 353 MB |
| kitten-oxide, standard | 8.9× | 17× | 29× | **141 MB** |
| kitten-oxide, `fast` | 13× | 25× | 40× | 150 MB |
| kitten-oxide, `fast` on the GPU | | 45× | | 183 MB |
| The same, overlapping pieces | | **66×** | | 194 MB |

| pico, 2 threads | Speed | Peak memory |
|---|---|---|
| Standard | 38× | 80 MB |
| `fast` | 49× | 86 MB |
| `fast` on the GPU | 77× | 128 MB |
| The same, overlapping pieces | **107×** | 140 MB |

### iPhone

Times faster than real time, on an iPhone 14 Pro in standard mode, which is the quickest there.

| | 1 thread | 2 threads | Peak memory, 2 threads |
|---|---|---|---|
| nano | 39× | **45×** | 136 MB |
| pico | 69× | **86×** | 75 MB |

ONNX Runtime has not been measured on the iPhone.

### How this was measured

- **Both phones:** 2026-12-23, the same 12 pieces of text, about 70 seconds of speech, two alternating rounds. Turning
  text into sounds is not included, on either side.
- **Android:** from the command line, on battery. The nano runs began with the fast cores allowed their full 4.32 GHz,
  except two of kitten-oxide with 8 threads, which began at 3.51. In most, the phone lowered that to 2.44 GHz on the way.
  The pico runs began at 3.51 GHz.
- **ONNX Runtime:** version 1.32.0 with KittenML's int8 model, a 17 MB file against 65 MB here. Its sound passes the same
  `reduced` accuracy tier as `fast` mode; standard mode passes the stricter `exact` tier.
- **iPhone:** inside an app. Apple's memory figure leaves out the model file (65 MB for nano), and Android's counts it, so
  do not compare the two.
- **Overlapping pieces:** the CPU prepares the next piece while the GPU works. This is `kt_synthesize_batch` in the C API,
  and needs a text long enough for several pieces.
- **Heat:** phones slow down as they warm up, so expect less in long use.

[More results](../engine/README.md#results) · [Raw data](../engine/baselines)

## GPU

With nano, the optional [GPU mode](apps.md#gpu) was 1.8 times as fast as the CPU in `fast` mode above, and 2.7 times with
overlapping pieces. With pico it was 1.6 and 2.2 times.

- **Short texts gain little or nothing.** "Hello there." took 25 and 47 ms on the GPU, against 34 on the CPU. The text model
  only moves to the GPU from 100 tokens, which is roughly 100 letters.
- **Accuracy:** in `fast` mode both models pass `reduced` for 12 of 12 chunks. In standard mode nano passes `exact` for 12
  of 12, and pico for 4 of 12.
- **Not tested:** other phones and GPUs, and battery use.

[Details](../engine/README.md#5-gpu-vocoder)

## Accuracy

The library is compared with KittenTTS' own Python and PyTorch code. Results of 2026-12-23:

| | Android phone | iPhone | Mac |
|---|---|---|---|
| Text processing, every step identical | 15,111 of 15,111 texts | not run | 15,111 of 15,111 texts |
| Audio, `exact` tier, nano | 12 of 12 chunks | 12 of 12 chunks | 12 of 12 chunks |
| Audio, `exact` tier, pico | 12 of 12 chunks | 12 of 12 chunks | 12 of 12 chunks |
| Audio in `fast` mode, `reduced` tier, nano and pico | 12 of 12 chunks each | runs as standard mode | runs as standard mode |

A chunk is a stretch of up to 350 phonemes. Among other checks, `exact` requires every sound to have the same length and
the waveform to match at 25 dB or better; the phones reached 37 to 72 dB. `reduced` allows 25 ms of difference per
sound. [How the tiers work](../phase0/README.md#acceptance-tiers) ·
[Run the tests](../rust/README.md#test)
