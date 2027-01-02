# Speed and accuracy

## Speed

Time to make 10 seconds of speech with nano on a Snapdragon 8 Elite, with two threads. Shorter is better.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-dark.svg">
  <img src="images/speed-light.svg" width="100%" alt="Time to make 10 seconds of speech. ONNX Runtime, int8 model: 910 ms. Bokbok, standard: 578 ms, fast: 401 ms, fast on the GPU: 190 ms, the same with overlapping pieces: 136 ms.">
</picture>

### Android

Times faster than real time, on a OnePlus phone with a Snapdragon 8 Elite and two threads. Higher is better.

| Speed | nano | pico | mini | Kokoro |
|---|---|---|---|---|
| ONNX Runtime, int8 model | 11× | | 2.0× | |
| Standard | 17× | 39× | 2.3× | 2.1× |
| `fast` | 25× | 50× | 3.2× | 3.2× |
| `fast` on the GPU | 53× | 93× | 16× | 17× |
| The same, overlapping pieces | **74×** | **118×** | **19×** | **20×** |

| "Hello there.", until it is computed | nano | pico | mini | Kokoro |
|---|---|---|---|---|
| ONNX Runtime, int8 model | 214 ms | | 763 ms | |
| Standard | 48 ms | 21 ms | 566 ms | 797 ms |
| `fast` | 34 ms | 17 ms | 382 ms | 530 ms |
| `fast` on the GPU | 27 ms | 13 ms | 132 ms | 146 ms |

| Peak memory, with the model file | nano | pico | mini | Kokoro |
|---|---|---|---|---|
| ONNX Runtime, int8 model | 355 MB | | 1000 MB | |
| Standard | 143 MB | 84 MB | 550 MB | 559 MB |
| `fast` | 144 MB | 80 MB | 567 MB | 577 MB |
| `fast` on the GPU | 192 MB | 136 MB | 542 MB | 545 MB |
| The same, overlapping pieces | 205 MB | 148 MB | 555 MB | 558 MB |

**This is a cool phone.** Once it had warmed up and lowered its fast cores from 4.32 to 1.69 GHz, nano dropped to 12
times in standard mode, and to 57 times on the GPU with overlapping pieces. Kokoro dropped to 1.6 and 17 times.

**More threads help the CPU.** These are from an earlier run, on 2026-12-23:

| nano | 1 thread | 8 threads |
|---|---|---|
| ONNX Runtime, int8 model | 6.5× | 13× |
| Standard | 8.9× | 29× |
| `fast` | 13× | 40× |

Raw data: [2026-12-24](../benchmarks/snapdragon-8-elite_2026-12-24.jsonl),
[2026-12-23](../benchmarks/snapdragon-8-elite_2026-12-23.jsonl).

### Chatterbox Nano on Android

Measured on 2026-12-30 on a OnePlus 13 with a Snapdragon 8 Elite, on the GPU, with the watermark, and while charging.
`BALANCED` unless it says otherwise. The phone had already limited its fast cores to 1.69 GHz at 35 °C, and to 1.02 at 49.

| | 35 °C | 49 °C |
|---|---|---|
| A sentence of 6.1 seconds | 7.0 to 8.4× | 3.3 to 3.4× |
| A sentence of 7.3 seconds | 7.1 to 7.7× | |
| A text of two minutes | 12.4 to 12.9× | 6.4×, for ten minutes without a pause |
| The same with `FAST` | 14.1× | |
| First sound of that text | 0.76 to 0.91 s | 1.8 s |

The most memory in use was 571 MB, and 507 MB with `FAST`. That leaves out the mapped model file, of which up to 370 MB
were in memory too. While a list scrolled, 1 of 1571 frames came late.

Beside a load that never lets the GPU rest, at 37 °C, Nano changed to normal priority. The sentence of 6.1 seconds then ran
at 3.5×, and the text of two minutes at 6.5×, without a pause. The load drew 20 and 15 frames a second beside them, instead
of 34 and 27. After the load, still at normal priority, 52 of 263 frames came late while a list scrolled.

### Chatterbox Turbo on Android

Measured on 2027-01-02 on the same phone, on the GPU, `BALANCED`, without the watermark, and while charging, with
`chatterbox_probe`. Android reported no thermal limit. Nano beside it, in the same session.

| | Turbo | Nano |
|---|---|---|
| A sentence of 4 to 5 seconds | 3.4× | 6.7 to 7.9× |
| A text of two and a half minutes, at 30 °C | 8.5× | 15.0× |
| The same, at 33 to 36 °C | 7.0× | 14.4× |
| First sound of that text | 2.2 to 2.6 s | 0.9 to 1.1 s |
| Most memory in use, without the mapped model file | 664 MB | 548 MB |

Six times that text without a pause, 16 minutes of speech, slowed Turbo from 8.2× to 6.2×, where it stayed. On the CPU
with `FAST`, a sentence ran at 1.8 to 2.2×.

### iPhone

Times faster than real time, on the CPU of an iPhone 14 Pro in standard mode, which is the quickest there.

| | 1 thread | 2 threads | "Hello there.", 2 threads | Peak memory, 2 threads |
|---|---|---|---|---|
| pico | 71× | **88 to 89×** | 18 ms | 87 MB |
| nano | 39× | **47×** | 40 ms | 140 MB |
| Kokoro | 8.4× | **9.1 to 9.4×** | 156 ms | 544 MB |
| mini | 6.7× | **7.4×** | 128 ms | 531 MB |

Through the Swift package, with text processing and in a warmer phone, a text of 51 to 59 seconds ran at 6.0 to 8.2
times with Kokoro, 7.3 to 8.3 with mini, 31 to 35 with nano, and 79 to 86 with pico. The first piece of that text took
Kokoro 2.1 to 2.7 seconds, and nano half a second.

ONNX Runtime has not been measured on the iPhone. [Raw data](../benchmarks/iphone-14-pro_2026-12-24.txt)

Through Metal, with 2 threads, on 2027-01-02. The first figure is from a cool phone, the second from a warm one:

| | nano | pico | mini | Kokoro |
|---|---|---|---|---|
| Standard, on the CPU for comparison | 47×, 48× | 88×, 91× | 9.3×, 6.6× | 9.4×, 6.5× |
| Standard | 49×, 48× | 120×, 122× | 17.7×, 15.9× | 18.1×, 13.4× |
| `fast` | 50×, 50× | 130×, 123× | 18.6×, 18.6× | 18.8×, 14.7× |

Kokoro's peak memory was 828 MB in standard mode, against 544 MB on the CPU. In the background, iOS refused all work on the
GPU with an error, 86 times out of 86, and none came back unfinished. While a list scrolled at 120 Hz and Kokoro spoke, 1 of
2481 frames came late; without speech, 2 of 2411. [Raw data](../benchmarks/iphone-14-pro_metal_2027-01-02.txt)

### Chatterbox on Apple devices

Times faster than real time, with 2 threads, on 2027-01-02. On the iPhone 14 Pro in balanced mode, in two rounds on a phone that
was warm and then hot; on the Mac with an M5, in balanced and fast mode.

| | Nano, CPU | Nano, GPU | Turbo, CPU | Turbo, GPU |
|---|---|---|---|---|
| iPhone, a text of two minutes | 4.2×, 3.5× | 7.9×, 6.7× | 2.8×, 2.4× | 4.8×, 4.2× |
| iPhone, a sentence of about 5 seconds | 4.8×, 2.8 to 3.2× | 7.4 to 7.8× | 2.0 to 2.1× | 1.6 to 3.3× |
| Mac, a text of 22 seconds, balanced | 7.4× | 26.0× | 4.8× | 9.1× |
| Mac, the same, fast | 9.2× | 27.5× | 5.5× | 9.3× |
| Mac, a sentence of about 5 seconds, balanced | 7.1× | 18.8× | 4.4× | 6.9× |

On the Mac's GPU, the language part, which stays on the CPU, took 76 to 93% of Nano's time and 91 to 97% of Turbo's. A
cloned voice, with Nano on the hot iPhone, spoke the two minutes at 5.4× with the GPU and 2.8× without.

When the iPhone was locked while Nano spoke on the GPU, the CPU took over in the middle of a piece, and the GPU was in use
again after unlocking. Of 72 pieces none was missing, cut short or out of order.

300 clips of each model from the Mac's GPU were compared with the same clips from the CPU. All averages were within the limits:
0.06 more misheard words in 100 at most, and 0.01 dB in clearness. Some single clips differ more than the limits for single
clips allow, as on Android's GPU: with Nano in pitch, its variation, loudness, clearness and, in one clip, likeness, and with
Turbo in loudness.
Raw data: [iPhone](../benchmarks/iphone-14-pro_chatterbox_2027-01-02.txt), [Mac](../benchmarks/mac-m5_chatterbox_metal_2027-01-02.txt)

### How this was measured

- **Both phones:** the same 12 pieces of text, 68 to 78 seconds of speech depending on the model. Turning text into
  sounds is not included, on either side. Both were measured on 2026-12-24.
- **Android:** from the command line, on the two fast cores, plugged in with a full battery. Each figure is one run,
  with every piece spoken once before to warm up. Each began with the battery at 31 °C and the fast cores allowed their
  full 4.32 GHz, which the phone lowered during most runs.
- **ONNX Runtime:** version 1.32.0 with KittenML's int8 models, on the CPU. nano's file has 17 MB, against 65 MB here.
  Its sound passes the same `reduced` accuracy tier as `fast` mode; standard mode passes the stricter `exact` tier.
  Kokoro and pico have not been compared.
- **iPhone:** inside an app, in two rounds, but only one for a single thread. Apple's memory figure leaves out the model
  file (65 MB for nano), and Android's counts it, so do not compare the two.
- **Overlapping pieces:** the CPU prepares the next piece while the GPU works. This is `bb_synthesize_batch` in the C
  API, and needs a text long enough for several pieces.
- **Heat:** phones slow down as they warm up, so expect less in long use.

### mini and Kokoro

- **On Android, use the GPU.** The CPU of the Snapdragon 8 Elite reaches 2 to 3 times real time in a cool phone, but
  only just keeps up in a warm one: on 2026-12-23, Kokoro ran at 1.1 to 1.2 times there, and one run took 1.4 times as
  long as the speech lasts.
- **First sound:** the first piece of a long text can be 19 seconds long, and took Kokoro 1.0 second on the GPU, or 1.3
  in a warm phone.
- **Accuracy on the phone:** on the GPU, both models pass `exact` for 12 of 12 chunks in standard mode, and `reduced`
  for 12 of 12 in `fast` mode. On the CPU, Kokoro passed `exact` for 12 of 12.
- **Raw data:** [2026-12-23](../benchmarks/snapdragon-8-elite_kokoro_2026-12-23.txt),
  [2026-12-24](../benchmarks/snapdragon-8-elite_gpu-decoder_2026-12-24.txt).

On a Mac with an M5, for two pieces of text, 7 s of speech from mini and 11 s from Kokoro. 2026-12-23:

| On the M5 | mini | Kokoro |
|---|---|---|
| CPU, 1 thread, standard (Apple's matrix unit) | 8× | 13× |
| CPU, 4 threads, standard (Apple's matrix unit) | 13× | 14× |
| CPU, 1 thread, with the kernels that Android uses, standard | 2.0× | 2.2× |
| The same in `fast` mode | 2.8× | 2.8× |
| The same with 4 threads | 9.1× | 9.7× |
| `fast` on the GPU, through MoltenVK | 26× | 28× |

ONNX Runtime with KittenML's int8 mini reached 2.0× with one thread and 5.0× with four on the same Mac, in an [earlier
run](../benchmarks/mac-m5_onnxruntime_2026-12-22.json). Kokoro has not been compared with ONNX Runtime. A piece of 19
seconds took 228 MB of working memory with Kokoro on the CPU, and 283 MB on the GPU, besides the model file.

Through Metal, with 2 threads, over the 12 test texts (68 to 78 s of speech). 2026-12-24:

| On the M5, through Metal | nano | pico | mini | Kokoro |
|---|---|---|---|---|
| Standard, on the CPU for comparison | 73× | 149× | 14× | 14× |
| Standard | 127× | 250× | 62× | 67× |
| `fast` | 208× | 333× | 79× | 81× |
| `fast`, overlapping pieces | 256× | 385× | 98× | 100× |

There, a piece of 19 seconds took 415 MB of working memory with Kokoro. All 12 texts of mini and Kokoro passed the
`exact` tier in standard mode and the `reduced` tier in `fast` mode. [Raw
data](../benchmarks/mac-m5_metal_2026-12-24.txt)

## GPU

With nano, the optional [GPU mode](apps.md#gpu) was 2.1 times as fast as the CPU in `fast` mode above, and 2.9 times
with overlapping pieces. With pico it was 1.9 and 2.4 times, and with mini and Kokoro 5 and 6 times.

- **Long work goes to the GPU in short parts.** On this phone, 75 seconds of speech as a single job came back unfinished
  6 out of 6 times. In parts it was complete 6 out of 6 times, and 32 seconds took as long either way. If the GPU loses
  a part, the library notices: your app gets an error, or, if it allows that, the CPU speaks the text.
- **Accuracy:** in `fast` mode both models pass `reduced` for 12 of 12 chunks. In standard mode nano passes `exact` for
  12 of 12, and pico for 4 of 12.
- **Not tested:** other phones and GPUs, and battery use.

[What runs there, and why](development.md#gpu)

## Accuracy

The library is compared with KittenTTS' own Python and PyTorch code. Results of 2026-12-23, and for the iPhone of
2026-12-24:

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

On the Mac, mini and Kokoro also pass `reduced` in `fp16` and on the GPU. Kokoro is held to 20 dB instead of 25, and
reached 21 to 46: its waveform is so sensitive to rounding that PyTorch's own fp32 output is only 22 to 42 dB from its
float64 output. Its reference is hexgrad's published network, with the text processing of KittenTTS. [How the tiers
work](../reference/README.md#acceptance-tiers) · [Run the tests](development.md#test)
