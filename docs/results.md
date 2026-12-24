# Speed and accuracy

## Speed

Time to make 10 seconds of speech with nano on a Snapdragon 8 Elite, with two threads. Shorter is better.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-dark.svg">
  <img src="images/speed-light.svg" width="100%" alt="Time to make 10 seconds of speech. ONNX Runtime, int8 model: 908 ms. Bokbok, standard: 578 ms, fast: 399 ms, fast on the GPU: 223 ms.">
</picture>

A short "Hello there." takes 48 ms in standard mode and 34 ms in `fast` mode, against about 204 ms with ONNX Runtime.

### Android

Times faster than real time, on a OnePlus phone with a Snapdragon 8 Elite. Higher is better.

| nano | 1 thread | 2 threads | 8 threads | Peak memory, 2 threads |
|---|---|---|---|---|
| ONNX Runtime, int8 model | 6.5× | 11× | 13× | 353 MB |
| Bokbok, standard | 8.9× | 17× | 29× | **141 MB** |
| Bokbok, `fast` | 13× | 25× | 40× | 150 MB |
| Bokbok, `fast` on the GPU | | 45× | | 183 MB |
| The same, overlapping pieces | | **66×** | | 194 MB |

| pico, 2 threads | Speed | Peak memory |
|---|---|---|
| Standard | 38× | 80 MB |
| `fast` | 49× | 86 MB |
| `fast` on the GPU | 77× | 128 MB |
| The same, overlapping pieces | **107×** | 140 MB |

### iPhone

Times faster than real time, on an iPhone 14 Pro in standard mode, which is the quickest there.

| | 1 thread | 2 threads | "Hello there.", 2 threads | Peak memory, 2 threads |
|---|---|---|---|---|
| pico | 71× | **88 to 89×** | 18 ms | 87 MB |
| nano | 39× | **47×** | 40 ms | 140 MB |
| Kokoro | 8.4× | **9.1 to 9.4×** | 156 ms | 544 MB |
| mini | 6.7× | **7.4×** | 128 ms | 531 MB |

Through the Swift package, with text processing and in a warmer phone, a text of 51 to 59 seconds ran at 6.0 to 8.2 times
with Kokoro, 7.3 to 8.3 with mini, 31 to 35 with nano, and 79 to 86 with pico. The first piece of that text took Kokoro
2.1 to 2.7 seconds, and nano half a second.

ONNX Runtime has not been measured on the iPhone. [Raw data](../engine/baselines/iphone-14-pro_2026-12-24.txt)

### How this was measured

- **Both phones:** the same 12 pieces of text, about 70 seconds of speech, in two rounds. Turning text into sounds is not
  included, on either side. The Android phone was measured on 2026-12-23, and the iPhone on 2026-12-24.
- **Android:** from the command line, on battery. The nano runs began with the fast cores allowed their full 4.32 GHz,
  except two of Bokbok with 8 threads, which began at 3.51. In most, the phone lowered that to 2.44 GHz on the way.
  The pico runs began at 3.51 GHz.
- **ONNX Runtime:** version 1.32.0 with KittenML's int8 model, a 17 MB file against 65 MB here. Its sound passes the same
  `reduced` accuracy tier as `fast` mode; standard mode passes the stricter `exact` tier.
- **iPhone:** inside an app, with one round for a single thread. Apple's memory figure leaves out the model file (65 MB for nano), and Android's counts it, so
  do not compare the two.
- **Overlapping pieces:** the CPU prepares the next piece while the GPU works. This is `bb_synthesize_batch` in the C API,
  and needs a text long enough for several pieces.
- **Heat:** phones slow down as they warm up, so expect less in long use.

[More results](../engine/README.md#results) · [Raw data](../engine/baselines), which calls the library by its first name, kitten-oxide

### mini and Kokoro

Times faster than real time on the Snapdragon 8 Elite, with two threads, for the same 12 pieces of text as above. The phone held
its fast cores at 1.69 GHz of their 4.32 throughout, so nano is here for comparison: its CPU speed was about half of that
in the table above. 2026-12-23, two rounds:

| At 1.69 GHz | Kokoro | mini | nano |
|---|---|---|---|
| CPU, standard | 1.1 to 1.2× | | 8.9 to 9.5× |
| CPU, `fast` | 1.5 to 1.8× | | |
| `fast` on the GPU | **7.3×** | 6.7 to 7.2× | 35 to 38× |
| The same, overlapping pieces, one run | 8.0× | | |

- **The CPU alone is too slow** for Kokoro on a phone in this state. A third run in standard mode took 1.4 times as long as the
  speech lasts.
- **First sound:** a short "Hello there." took 0.25 s on the GPU, and a piece of 19 s took 2.4 s.
- **Memory:** 496 MB at the peak on the GPU, with the model file.
- **Accuracy:** Kokoro passed `exact` on the phone for 12 of 12 chunks, on the CPU and, in standard mode, on the GPU.

[Raw data](../engine/baselines/kokoro_phone_2026-12-23.txt)

Since 2026-12-24 the decoder runs on the GPU too. Before and after on the same phone, in `fast` mode with two threads. The long
text is two pieces, 31 s of speech, and not the 12 of the table above, so compare only within this one:

| Kokoro, `fast` on the GPU | Before | After |
|---|---|---|
| Long text, fast cores at 4.32 GHz | 11.9× | **17.7×** |
| Long text, at 1.69 GHz | 8.6× | **13.7×** |
| "Hello there.", at 1.96 GHz | 0.20 s | 0.14 s |
| Opening the model, at 1.69 GHz | 0.8 s | 1.0 s |
| Memory at the peak | 470 MB | 531 MB |

With mini, "Hello there." went from 0.17 to 0.12 s. Nano changed little. The sound is the same as before to 47 dB or better.
The accuracy tiers were checked again on a Mac only.

[Raw data](../engine/baselines/kokoro_phone_gpu_decoder_2026-12-24.txt)

On a Mac with an M5, for two pieces of text, 7 s of speech from mini and 11 s from Kokoro. 2026-12-23:

| On the M5 | mini | Kokoro |
|---|---|---|
| CPU, 1 thread, standard (Apple's matrix unit) | 8× | 13× |
| CPU, 4 threads, standard (Apple's matrix unit) | 13× | 14× |
| CPU, 1 thread, with the kernels that Android uses, standard | 2.0× | 2.2× |
| The same in `fast` mode | 2.8× | 2.8× |
| The same with 4 threads | 9.1× | 9.7× |
| `fast` on the GPU, through MoltenVK | 26× | 28× |

ONNX Runtime with KittenML's int8 mini reached 2.0× with one thread and 5.0× with four on the same Mac, in an earlier
run. Kokoro has not been compared with ONNX Runtime. A piece of 19 seconds took 228 MB of working memory with Kokoro on
the CPU, and 283 MB on the GPU, besides the model file.

Through Metal, with 2 threads, over the 12 test texts (70 s of speech from mini, 78 s from Kokoro). On the CPU, the same
texts took both models to 14×. 2026-12-24:

| On the M5's GPU, through Metal | mini | Kokoro |
|---|---|---|
| Standard | 62× | 67× |
| `fast` | 79× | 81× |
| `fast`, overlapping pieces | 98× | 100× |

There, a piece of 19 seconds took 415 MB of working memory with Kokoro. All 12 texts of both models passed the `exact`
tier in standard mode and the `reduced` tier in `fast` mode. [Raw data](../engine/baselines/mac_m5_metal_2026-12-24.txt)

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

The library is compared with KittenTTS' own Python and PyTorch code. Results of 2026-12-23, and for the iPhone of 2026-12-24:

| | Android phone | iPhone | Mac |
|---|---|---|---|
| Text processing, every step identical | 15,111 of 15,111 texts | not run | 15,111 of 15,111 texts |
| Text processing for Kokoro, phonemes and tokens | not run | not run | 15,123 of 15,124 texts |
| Audio, `exact` tier, nano | 12 of 12 chunks | 12 of 12 chunks | 12 of 12 chunks |
| Audio, `exact` tier, pico | 12 of 12 chunks | 12 of 12 chunks | 12 of 12 chunks |
| Audio, `exact` tier, mini and Kokoro | [see above](#mini-and-kokoro) | 12 of 12 chunks each | 12 of 12 chunks each |
| Audio in `fast` mode, `reduced` tier, nano and pico | 12 of 12 chunks each | runs as standard mode | runs as standard mode |

Kokoro's text processing is compared with that of its own Python package, given KittenTTS' way to say unknown words in
place of espeak. The text that differs has a web address so long that the package leaves out its end.
When it speaks, the library differs in two ways that this comparison leaves out: chunks have up to 350 phonemes and not
510, and "10km" is "ten km", which KittenTTS' way would spell "one zero km". 2026-12-24.

A chunk is a stretch of up to 350 phonemes. Among other checks, `exact` requires every sound to have the same length and
the waveform to match at 25 dB or better; the phones reached 37 to 72 dB. `reduced` allows 25 ms of difference per
sound.

On the Mac, mini and Kokoro also pass `reduced` in `fp16` and on the GPU. Kokoro is held to
20 dB instead of 25, and reached 21 to 46: its waveform is so sensitive to rounding that PyTorch's own fp32 output is only 22 to
42 dB from its float64 output. Its reference is hexgrad's published network, with the text processing of KittenTTS.
[How the tiers work](../phase0/README.md#acceptance-tiers) ·
[Run the tests](../rust/README.md#test)
