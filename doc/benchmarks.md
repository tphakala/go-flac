# Benchmarks

Speed of go-flac v1.6.0 at compression level 5 on one core, with the MD5 check on.
Numbers are MB of PCM audio per second; higher is better. They depend on the CPU and
the recording, so [measure on your own machine](#measure-on-your-own-machine) before
you rely on them.

## Against v1.5.0 and the C flac

`flac` is the reference implementation in C (libFLAC), version 1.5.0 as Debian and
Ubuntu package it. The last column compares go-flac v1.6.0 with it.

### Encoding

| CPU | Recording | v1.5.0 | v1.6.0 | flac 1.5.0 | v1.6.0 to flac |
| --- | --- | ---: | ---: | ---: | ---: |
| i5-7260U | 48 kHz, 16-bit, mono | 101 | 175 | 130 | +34% |
| i5-7260U | 44.1 kHz, 16-bit, stereo | 65 | 125 | 84 | +49% |
| i5-7260U | 96 kHz, 24-bit, stereo | 83 | 166 | 109 | +53% |
| Cortex-A76 | 48 kHz, 16-bit, mono | 65 | 112 | 84 | +34% |
| Cortex-A76 | 44.1 kHz, 16-bit, stereo | 38 | 73 | 52 | +40% |
| Cortex-A76 | 96 kHz, 24-bit, stereo | 47 | 98 | 68 | +45% |
| Cortex-A53 | 48 kHz, 16-bit, mono | 10.9 | 20.3 | 24.1 | -16% |
| Cortex-A53 | 44.1 kHz, 16-bit, stereo | 6.2 | 12.0 | 14.1 | -15% |
| Cortex-A53 | 96 kHz, 24-bit, stereo | 7.8 | 16.0 | 19.1 | -16% |

### Decoding

| CPU | Recording | v1.5.0 | v1.6.0 | flac 1.5.0 | v1.6.0 to flac |
| --- | --- | ---: | ---: | ---: | ---: |
| i5-7260U | 48 kHz, 16-bit, mono | 109 | 180 | 163 | +10% |
| i5-7260U | 44.1 kHz, 16-bit, stereo | 98 | 175 | 148 | +18% |
| i5-7260U | 96 kHz, 24-bit, stereo | 108 | 217 | 159 | +36% |
| Cortex-A76 | 48 kHz, 16-bit, mono | 93 | 161 | 144 | +12% |
| Cortex-A76 | 44.1 kHz, 16-bit, stereo | 81 | 158 | 104 | +52% |
| Cortex-A76 | 96 kHz, 24-bit, stereo | 77 | 187 | 136 | +38% |
| Cortex-A53 | 48 kHz, 16-bit, mono | 18.2 | 35.0 | 46.6 | -25% |
| Cortex-A53 | 44.1 kHz, 16-bit, stereo | 15.8 | 34.1 | 37.7 | -10% |
| Cortex-A53 | 96 kHz, 24-bit, stereo | 14.2 | 38.7 | 37.5 | +3% |

v1.6.0 is about 1.7 to 2.7 times as fast as v1.5.0. It is faster than the packaged
`flac` on the i5-7260U and the Cortex-A76. On the Cortex-A53 `flac` is still ahead,
except for decoding 24-bit audio.

The two 16-bit recordings come out 0.1% and 0.3% larger than with `flac -5`, and the
24-bit one has the same size.

### Against a faster build of flac

The packaged `flac` is not the fastest build. The same version built from source with
`gcc -O3` encoded 7 to 35% faster than the package on the CPUs tested. This is go-flac
v1.6.0 against that build, over the same three recordings:

| CPU | Encoding | Decoding |
| --- | ---: | ---: |
| i7-1260P | +8% to +24% | +5% to +25% |
| i5-7260U | +10% to +23% | -2% to +22% |
| Cortex-A53 | -25% to -21% | -20% to +10% |

It was not measured on the Cortex-A76.

### How this was measured

- **CPUs:** Intel i5-7260U (AVX2), Raspberry Pi 5 (Cortex-A76) and Raspberry Pi 3 Model
  B+ (Cortex-A53), all with 64-bit Linux, in December 2026.
- **Runs:** whole processes that read a file and send the result to `/dev/null`: a
  small program around `pcm.Encoder` and `pcm.Decoder`, and `flac -5` and `flac -d`.
  They took turns on one core, and the best of five rounds counts (four on the
  Cortex-A53). The faster build of `flac` is a CMake release build with gcc 15, timed
  the same way in a second session.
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
| go-flac v1.6.0 | 257 | 98 | 0.8523 |
| flac 1.5.0, packaged | 189 | 74 | 0.8523 |
| SoX | 167 | 62 | 0.8519 |
| ffmpeg | 135 | 49 | 0.8519 |

go-flac v1.5.0 reaches 157 and 51 MB/s on this input.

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
