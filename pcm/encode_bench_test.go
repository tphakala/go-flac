package pcm

import (
	"bytes"
	"testing"
)

// BenchmarkEncode measures encode throughput on ~1s of 16-bit stereo at level 5.
func BenchmarkEncode(b *testing.B) {
	cfg := Config{SampleRate: 44100, BitDepth: 16, Channels: 2, CompressionLevel: 5}
	pcmBytes := genPCM(cfg, 44100)
	b.SetBytes(int64(len(pcmBytes)))
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		var sink seekBuffer
		enc, err := NewEncoder(&sink, cfg)
		if err != nil {
			b.Fatal(err)
		}
		if _, err := enc.Write(pcmBytes); err != nil {
			b.Fatal(err)
		}
		if err := enc.Close(); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkEncodeReuse encodes 16-bit stereo music with a reused encoder. The
// files are the ones the BenchmarkDecodeReuse pair decodes. Music matters here:
// genRealisticPCM overstates what a faster residual coder gains.
func BenchmarkEncodeReuse(b *testing.B) {
	benchEncodeReuseCorpus(b, "01 - blocksize 4096.flac")
}

// BenchmarkEncodeReuse24 is BenchmarkEncodeReuse on a 24-bit file.
func BenchmarkEncodeReuse24(b *testing.B) {
	benchEncodeReuseCorpus(b, "28 - high resolution audio, default settings.flac")
}

// BenchmarkEncodeReuse32 covers the int64 path (25 to 32 bits) with synthetic
// PCM, since the subset corpus has no 32-bit file.
func BenchmarkEncodeReuse32(b *testing.B) {
	cfg := Config{SampleRate: 48000, BitDepth: 32, Channels: 2, CompressionLevel: 5}
	benchEncodeReuse(b, cfg, genRealisticPCM(cfg, 48000))
}

func benchEncodeReuseCorpus(b *testing.B, name string) {
	b.Helper()
	pcmBytes, si, err := DecodeInterleaved(bytes.NewReader(benchCorpusFile(b, name)))
	if err != nil {
		b.Fatal(err)
	}
	cfg := Config{SampleRate: si.SampleRate, BitDepth: si.BitDepth, Channels: si.Channels, CompressionLevel: 5}
	benchEncodeReuse(b, cfg, pcmBytes)
}

// benchEncodeReuse times steady-state encoding of pcmBytes: one encoder is built
// before the loop and rebound with Reset for each iteration, and the sink's
// backing array is reused too, so allocation and GC do not hide the encode work.
func benchEncodeReuse(b *testing.B, cfg Config, pcmBytes []byte) {
	b.Helper()
	var sink seekBuffer
	enc, err := NewEncoder(&sink, cfg)
	if err != nil {
		b.Fatal(err)
	}
	b.SetBytes(int64(len(pcmBytes)))
	b.ReportAllocs()
	for b.Loop() {
		sink.data = sink.data[:0]
		sink.pos = 0
		if err := enc.Reset(&sink, cfg); err != nil {
			b.Fatal(err)
		}
		if _, err := enc.Write(pcmBytes); err != nil {
			b.Fatal(err)
		}
		if err := enc.Close(); err != nil {
			b.Fatal(err)
		}
	}
}
