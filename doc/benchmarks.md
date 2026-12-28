# Benchmarks

Speed of go-flac v1.6.0 at compression level 5 on one core, with the MD5 check on.
Numbers are MB of PCM audio per second; higher is better. They depend on the CPU and
the recording, so [measure on your own machine](#measure-on-your-own-machine) before
you rely on them.

## Against v1.5.0 and the C flac

`flac` is the reference implementation in C (libFLAC), version 1.5.0. It was measured
twice: as Debian and Ubuntu package it, and built from source with `gcc -O3`, which
encodes 7 to 36% faster.

### Encoding

| CPU | Recording | v1.5.0 | v1.6.0 | flac, packaged | flac, `gcc -O3` | v1.6.0 to the faster flac |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| i5-7260U | 48 kHz, 16-bit, mono | 101 | 250 | 130 | 158 | +58% |
| i5-7260U | 44.1 kHz, 16-bit, stereo | 65 | 164 | 84 | 114 | +43% |
| i5-7260U | 96 kHz, 24-bit, stereo | 83 | 213 | 109 | 137 | +56% |
| Cortex-A76 | 48 kHz, 16-bit, mono | 65 | 135 | 84 | 107 | +26% |
| Cortex-A76 | 44.1 kHz, 16-bit, stereo | 38 | 83 | 52 | 68 | +23% |
| Cortex-A76 | 96 kHz, 24-bit, stereo | 47 | 112 | 68 | 86 | +31% |
| Cortex-A53 | 48 kHz, 16-bit, mono | 10.9 | 27.8 | 24.1 | 27.0 | +3% |
| Cortex-A53 | 44.1 kHz, 16-bit, stereo | 6.2 | 16.4 | 14.0 | 16.0 | +3% |
| Cortex-A53 | 96 kHz, 24-bit, stereo | 7.8 | 22.0 | 19.0 | 20.4 | +8% |

### Decoding

| CPU | Recording | v1.5.0 | v1.6.0 | flac, packaged | flac, `gcc -O3` | v1.6.0 to the faster flac |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| i5-7260U | 48 kHz, 16-bit, mono | 109 | 261 | 163 | 184 | +42% |
| i5-7260U | 44.1 kHz, 16-bit, stereo | 98 | 245 | 148 | 169 | +45% |
| i5-7260U | 96 kHz, 24-bit, stereo | 108 | 290 | 159 | 177 | +63% |
| Cortex-A76 | 48 kHz, 16-bit, mono | 93 | 210 | 145 | 157 | +33% |
| Cortex-A76 | 44.1 kHz, 16-bit, stereo | 81 | 197 | 104 | 137 | +44% |
| Cortex-A76 | 96 kHz, 24-bit, stereo | 77 | 227 | 136 | 137 | +66% |
| Cortex-A53 | 48 kHz, 16-bit, mono | 18.2 | 47.9 | 46.7 | 43.9 | +2% |
| Cortex-A53 | 44.1 kHz, 16-bit, stereo | 15.8 | 41.5 | 37.7 | 37.1 | +10% |
| Cortex-A53 | 96 kHz, 24-bit, stereo | 14.2 | 44.5 | 37.5 | 35.3 | +19% |

v1.6.0 is about 2 to 3 times as fast as v1.5.0. It is faster than both builds of `flac`
in every case: by 23 to 66% on the i5-7260U and the Cortex-A76, and by 2 to 19% on the
Cortex-A53.

The two 16-bit recordings come out 0.1% and 0.3% larger than with `flac -5`, and the
24-bit one has the same size.

### How this was measured

- **CPUs:** Intel i5-7260U (AVX2), Raspberry Pi 5 (Cortex-A76) and Raspberry Pi 3 Model
  B+ (Cortex-A53), all with 64-bit Linux, in December 2026.
- **Runs:** whole processes that read a file and send the result to `/dev/null`: a
  small program around `pcm.Encoder` and `pcm.Decoder`, and `flac -5` and `flac -d`.
  They took turns on one core, and the best of five rounds counts (four on the
  Cortex-A53). The build of `flac` from source is a CMake release build with gcc 15.
- **Recordings:** the mono one is
  [soundscape.wav](https://github.com/tphakala/birdnet-go/blob/main/soundscape.wav) from
  BirdNET-Go, the stereo ones are subset files 55 and 28 of the
  [FLAC test corpus](https://github.com/ietf-wg-cellar/flac-test-files). Each was
  repeated to about 60 MB of PCM, or 20 MB on the Cortex-A53. All decoders read the
  same files, made with `flac -5`.

## Against other encoders

Encoding the default input of `scripts/bench-encoders.sh`, a generated 30 minute mix of
a tone and noise (48 kHz, 16-bit, mono), at level 5 on one core. The ratio is the
encoded size over the input size.

| Encoder | i7-1260P | Cortex-A76 | Ratio |
| --- | ---: | ---: | ---: |
| go-flac v1.6.0 | 332 | 120 | 0.8523 |
| flac 1.5.0, packaged | 199 | 78 | 0.8523 |
| SoX | 180 | 65 | 0.8519 |
| ffmpeg | 140 | 51 | 0.8519 |

go-flac v1.5.0 reaches 160 and 53 MB/s on this input.

## Measure on your own machine

`scripts/bench-encoders.sh` compares the encoders and reports wall time, CPU time, peak
memory, throughput and ratio. It needs GNU `time`, and skips `flac`, `sox` and `ffmpeg`
when they are not installed.

```bash
scripts/bench-encoders.sh          # generated 30 minute input
scripts/bench-encoders.sh my.wav   # your own WAV
```

`go run ./tools/quality my.flac` prints the ratio, the encoding speed and the decoding
speed at every level, next to `flac` and `ffmpeg` when they are installed. Their times
include the start of the process and the transfer through pipes, so use a long
recording.
