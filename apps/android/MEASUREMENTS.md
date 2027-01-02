# Measurements

## Time to the first sound

OnePlus CPH2649 (Snapdragon 8 Elite), Android 17, 2027-01-01, battery 98 %, not hot. Median milliseconds from asking for speech to the first computed piece of sound. The phone's own audio output is not included. Measured with `FirstSoundBenchmark`.

| Voice | CPU | CPU, fast mode | Graphics chip | Graphics chip, fast mode |
|---|---|---|---|---|
| Kitten Pico | 150 | 121 | 73 | 64 |
| Kitten Nano | 1015 | 294 | 178 | 118 |
| Kokoro | 4303 | 1843 | 357 | 386 |
| Chatterbox | 2552 | 2295 | 516 | 511 |

The CPU numbers of the three larger voices varied a lot between runs, so take them as rough. The app uses the graphics chip by default because the first sound came sooner with it for every voice.

## Reading with the screen locked

Same phone, 2027-01-02, Kitten Pico, a text of 60,000 characters, screen locked and the phone lying still. It was on the charger, with Android told to act as if it were not (`dumpsys battery unplug`), and Android went into its deepest idle state after about four minutes.

- The text was read to its end: 51 minutes and 42 seconds of speech, nearly all of it with the screen locked.
- The speech never waited for the next piece. Each minute the time heard and the time passed agreed within 0.2 seconds.

Not measured yet: how much battery it uses, and more than 52 minutes at a stretch.
