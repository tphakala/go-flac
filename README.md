# go-flac

[![CI](https://github.com/tphakala/go-flac/actions/workflows/ci.yml/badge.svg)](https://github.com/tphakala/go-flac/actions/workflows/ci.yml)
[![Go Reference](https://pkg.go.dev/badge/github.com/tphakala/go-flac.svg)](https://pkg.go.dev/github.com/tphakala/go-flac)
[![codecov](https://codecov.io/gh/tphakala/go-flac/branch/main/graph/badge.svg)](https://codecov.io/gh/tphakala/go-flac)
[![Go Version](https://img.shields.io/github/go-mod/go-version/tphakala/go-flac)](go.mod)
[![Latest tag](https://img.shields.io/github/v/tag/tphakala/go-flac?sort=semver&label=release)](https://github.com/tphakala/go-flac/tags)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/tphakala/go-flac/badge)](https://scorecard.dev/viewer/?uri=github.com/tphakala/go-flac)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Sponsor](https://img.shields.io/github/sponsors/tphakala?logo=githubsponsors&color=ea4aaa&label=Sponsor)](https://github.com/sponsors/tphakala)

Native Go FLAC encoder and decoder. No CGO and no external binaries, with a
simple high-level PCM streaming API. The encoder hot paths are SIMD-accelerated
(AVX2 on amd64, NEON on arm64) with a pure-Go fallback, so the library still
builds and runs on every Go target; the SIMD kernels are bit-identical to the
scalar path, so encoded output is byte-for-byte the same with or without SIMD.
The integer kernels live in-tree under internal/i32; the
[github.com/tphakala/simd](https://github.com/tphakala/simd) module supplies CPU
feature detection, LPC autocorrelation, and CRC-16, and brings one transitive
dependency, golang.org/x/sys (golang.org/x/arch in go.mod is used by tests only).

It is the FLAC member of a family of pure-Go audio libraries that also covers
[WAV](https://github.com/tphakala/go-wav),
[Opus](https://github.com/tphakala/go-opus),
[AAC](https://github.com/tphakala/go-aac) and
[M4A](https://github.com/tphakala/go-m4a), and it presents the same API shape as
its siblings, so a program that already speaks one of them speaks this one too.

## Install

```bash
go get github.com/tphakala/go-flac
```

## Status

Both decoder and encoder are implemented. `pcm.NewDecoder` reads real FLAC
streams and exposes the audio as interleaved little-endian PCM through `io.Reader`
and `io.WriterTo`. It is validated bit-exactly against the IETF FLAC test corpus
(every `subset` file's decoded-audio MD5 matches its STREAMINFO signature),
byte-for-byte against the reference libFLAC `flac -d`, and fuzzed for
panic-freedom. A frame that passes its CRC checks but decodes to a sample outside
its bit depth, or carries a Rice residual outside the signed 32-bit range, is
rejected with `flac.ErrSampleOutOfRange`. libFLAC also rejects decoded output
outside the frame bit depth, and go-flac additionally checks each subframe at its
own width.
A frame whose sample rate, channel count or bit depth disagrees with STREAMINFO is
rejected with `flac.ErrStreamInfoMismatch`, as `flac -d` does, so a stream that
changes format mid-stream stops at its first such frame.
The decoder uses a 64-bit bulk-refill bit reader with no
per-byte interface dispatch and allocates only a single reusable 64 KiB read
buffer per stream, so a file can be passed without a `bufio` wrapper (which
would also hide `io.Seeker` and disable `SeekToSample`).

`pcm.NewEncoder` encodes interleaved little-endian PCM to FLAC. It supports bit
depths 4-32, constant/verbatim/fixed and LPC predictors, full four-way stereo
decorrelation (independent, left-side, right-side, mid-side), and the 0-8
compression-level API. Levels 0-2 use fixed predictors; levels 3-8 add quantized
LPC with deeper residual-partition search.
Depths up to 24 bps run an int32 path; depths 25-32 bps run a dedicated int64
path (encoder and decoder), and the int32 output for <= 24 bps is byte-identical
to before the wide-depth work. The encoder is allocation-light: a per-encoder
reusable scratch buffer keeps steady-state per-block heap allocations near zero.

`SeekToSample` is sample-accurate and requires an io.Seeker; it returns
`ErrSeekUnsupported` when the source is not seekable and `ErrInvalidSeek` on a
negative sample index. When STREAMINFO records the sample count and the audio at
the target is missing or damaged with no good frame found after it, the seek
fails with `ErrTruncatedStream`, or with the decode error of the bytes found
there. A seek also gives up when it meets too many damaged frames. Mid-stream
resync from a non-fLaC start position remains future work.

## Audio quality

FLAC is lossless, so quality is not perceptual: every encode reproduces the
input bit for bit. What varies is compression ratio, speed, and whether the
round trip stays lossless at all bit depths. go-flac is bit-exact at 16, 24,
and 32-bit and encodes faster and slightly smaller than ffmpeg's FLAC. Notably
it stays lossless at 32-bit, where ffmpeg's FLAC encoder truncates to 24-bit
and its output is no longer bit-exact.

Snapshot (2026-09-05), real 48 kHz recordings, decoded output compared to the
source:

| Depth  | go-flac                       | ffmpeg flac             |
|--------|-------------------------------|-------------------------|
| 16-bit | bit-exact, ratio 0.45, ~19 ms | bit-exact, 0.46, ~71 ms |
| 24-bit | bit-exact, ratio 0.64, ~25 ms | bit-exact, 0.64, ~61 ms |
| 32-bit | bit-exact, ratio 0.51         | not bit-exact, 0.48     |

Lossless everywhere, faster, and correct at 32-bit where ffmpeg is not. This is
a small directional sample and timings are machine-dependent; CI pins the
encoded size and bytes of a synthetic corpus at every level.

## Usage

Decode a FLAC file to raw interleaved little-endian PCM:

```go
package main

import (
	"io"
	"log"
	"os"

	"github.com/tphakala/go-flac/pcm"
)

func main() {
	f, err := os.Open("input.flac")
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()

	dec, err := pcm.NewDecoder(f)
	if err != nil {
		log.Fatal(err)
	}

	info := dec.Info()
	log.Printf("%d Hz, %d channel(s), %d-bit", info.SampleRate, info.Channels, info.BitDepth)

	// dec is an io.Reader and io.WriterTo of interleaved little-endian PCM.
	out, err := os.Create("output.pcm")
	if err != nil {
		log.Fatal(err)
	}
	defer out.Close()
	if _, err := io.Copy(out, dec); err != nil {
		log.Fatal(err)
	}
}
```

Encode interleaved little-endian PCM to a FLAC file:

```go
package main

import (
	"io"
	"log"
	"os"

	"github.com/tphakala/go-flac/pcm"
)

func main() {
	// pcmReader is any io.Reader of interleaved little-endian PCM matching the
	// Config below; here it is a raw PCM file.
	pcmReader, err := os.Open("input.pcm")
	if err != nil {
		log.Fatal(err)
	}
	defer pcmReader.Close()

	// out is an *os.File (an io.WriteSeeker) so Close can finalize the STREAMINFO
	// MD5, total-sample count, and frame sizes.
	out, err := os.Create("output.flac")
	if err != nil {
		log.Fatal(err)
	}
	defer out.Close()

	enc, err := pcm.NewEncoder(out, pcm.Config{SampleRate: 44100, BitDepth: 16, Channels: 2, CompressionLevel: 5})
	if err != nil {
		log.Fatal(err)
	}
	if _, err := io.Copy(enc, pcmReader); err != nil {
		log.Fatal(err)
	}
	if err := enc.Close(); err != nil {
		log.Fatal(err)
	}
}
```

Pass an `io.WriteSeeker` (for example an `*os.File`) as the destination so the
encoder can finalize the STREAMINFO MD5, total-sample count, and frame sizes when
`Close` is called. A non-seekable writer still produces a valid FLAC stream, but
those fields are left as "unknown".

API notes:

```go
import "github.com/tphakala/go-flac/pcm"

// Decoder: implemented.
dec, err := pcm.NewDecoder(r)
// dec implements io.Reader and io.WriterTo, yielding interleaved little-endian
// PCM. dec.Info() returns the stream's STREAMINFO properties.
// SeekToSample requires an io.Seeker: it returns ErrSeekUnsupported for
// non-seekable sources and ErrInvalidSeek on a negative index.
dec, err = pcm.NewDecoder(r, pcm.WithConvertTo(16))
// WithConvertTo shifts samples to 8, 16, 24 or 32 bits; dec.OutputBitDepth()
// reports the width Read yields, while dec.Info() still describes the stream.

// Encoder: implemented.
enc, err := pcm.NewEncoder(w, pcm.Config{SampleRate: 44100, BitDepth: 16, Channels: 2})
// enc implements io.WriteCloser; write interleaved little-endian PCM and call
// Close to flush the final frame and finalize STREAMINFO. Pass an io.WriteSeeker
// so STREAMINFO totals and MD5 can be written back after encoding.
// pcm.MaxSampleRate (655350 Hz) is the highest sample rate the encoder accepts.

// One-shot: encode a complete PCM buffer in one call. The Context form can be
// canceled; a canceled call can leave a partial stream on w, which should be discarded.
err = pcm.EncodeInterleaved(w, cfg, pcmBytes)
err = pcm.EncodeInterleavedContext(ctx, w, cfg, pcmBytes)
```

## Command-line example

`cmd/wav2flac` encodes a PCM WAV file to FLAC with the streaming encoder. It is a
runnable demo of the API and the go-flac side of the benchmark harness below:

```bash
go run ./cmd/wav2flac -level 5 input.wav output.flac
```

It accepts integer PCM WAV input (for example `pcm_s16le`, `s24`, `s32`);
IEEE-float WAV is rejected.

## Benchmarking

`scripts/bench-encoders.sh` compares go-flac against libFLAC, SoX, and ffmpeg on
the same input (encode, level 5, single-threaded), reporting wall time, CPU
seconds, peak RSS, throughput, and compression ratio. With no argument it
generates a deterministic 30-minute input so runs are reproducible across
machines:

```bash
scripts/bench-encoders.sh          # generated reproducible input
scripts/bench-encoders.sh my.wav   # your own WAV
```

It requires GNU `time`; `flac`, `sox`, and `ffmpeg` are each optional and skipped
if absent.

`go run ./tools/quality` adds the encoded size of each test signal and level
against the committed baseline, and the speed next to `flac` and `ffmpeg`. Pass
`.flac` recordings to run the speed comparison on your own audio.

Results on the default input (deterministic 30-minute mono 48 kHz/16-bit mix,
level 5, single-threaded), best of at least ten runs; throughput is input MB/s, ratio is
encoded size over input size:

| Encoder | amd64 (i7-1260P) | arm64 (Cortex-A76) | Compression ratio |
| ------- | ---------------: | -----------------: | :---------------: |
| go-flac |        229 MB/s  |          85 MB/s   |      0.8523       |
| libFLAC |        189 MB/s  |          74 MB/s   |      0.8523       |
| SoX     |        167 MB/s  |          62 MB/s   |      0.8519       |
| ffmpeg  |        135 MB/s  |          49 MB/s   |      0.8519       |

go-flac matches libFLAC's compression ratio and is faster than the flac 1.5.0 that
Ubuntu and Debian package: by 21% and 15% here, and by 26% and 15% on stereo music.
This is the code after v1.5.0, which reaches 157 and 51 MB/s. Numbers vary with
hardware and input, so re-run the script to reproduce them on your own machine.

## Sponsor

go-flac is maintained in my own time. If it is useful to you or your project, you
can support continued maintenance through GitHub Sponsors; sponsorship is
entirely optional and never gates any feature.

[![Sponsor on GitHub](https://img.shields.io/github/sponsors/tphakala?logo=githubsponsors&color=ea4aaa&label=Sponsor%20%40tphakala)](https://github.com/sponsors/tphakala)

## License

MIT. See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md). go-flac is an
independent reimplementation; no third-party source is copied.
