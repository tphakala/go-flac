package pcm

import (
	"bytes"
	"context"
	"crypto/md5"
	"errors"
	"io"
	"sync"
	"testing"
	"time"

	flac "github.com/tphakala/go-flac"
)

// TestEncodeInterleavedRoundTripSeekable encodes a complete in-memory PCM buffer
// in one call to a seekable sink and checks the stream decodes back exactly, that
// STREAMINFO totals/MD5 are finalized, and that the bytes match the manual
// NewEncoder/Write/Close sequence (the helper must reproduce that finalization).
func TestEncodeInterleavedRoundTripSeekable(t *testing.T) {
	cfg := Config{SampleRate: 44100, BitDepth: 16, Channels: 2, CompressionLevel: 5}
	pcmBytes := genPCM(cfg, 4096*2+321)

	sb := &seekBuffer{}
	if err := EncodeInterleaved(sb, cfg, pcmBytes); err != nil {
		t.Fatalf("EncodeInterleaved: %v", err)
	}

	si, got := decodeAll(t, bytes.NewReader(sb.Bytes()))
	if !bytes.Equal(got, pcmBytes) {
		t.Fatalf("round trip mismatch (got %d bytes, want %d)", len(got), len(pcmBytes))
	}
	var zero [16]byte
	if si.MD5 == zero {
		t.Error("seekable EncodeInterleaved should finalize a non-zero MD5")
	}
	bytesPS := (cfg.BitDepth + 7) / 8
	wantTotal := uint64(len(pcmBytes) / (cfg.Channels * bytesPS))
	if si.TotalSamples != wantTotal {
		t.Errorf("TotalSamples=%d, want %d", si.TotalSamples, wantTotal)
	}

	// Byte-identical to the manual encode dance.
	manual := &seekBuffer{}
	enc, err := NewEncoder(manual, cfg)
	if err != nil {
		t.Fatalf("NewEncoder: %v", err)
	}
	if _, err := enc.Write(pcmBytes); err != nil {
		t.Fatalf("Write: %v", err)
	}
	if err := enc.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if !bytes.Equal(sb.Bytes(), manual.Bytes()) {
		t.Fatal("EncodeInterleaved output differs from manual NewEncoder/Write/Close")
	}
}

// TestEncodeInterleavedPlainWriter checks that the helper finalizes total_samples
// and MD5 on a non-seekable sink (it holds the whole buffer, so it derives the
// total from len(pcm) and hashes up front). The min/max sizes still fall to the
// unknown sentinels there, which is spec-legal.
func TestEncodeInterleavedPlainWriter(t *testing.T) {
	cfg := Config{SampleRate: 44100, BitDepth: 16, Channels: 1, CompressionLevel: 2}
	const nSamples = 3000
	pcmBytes := genPCM(cfg, nSamples)

	var buf bytes.Buffer // *bytes.Buffer is not an io.Seeker
	if err := EncodeInterleaved(&buf, cfg, pcmBytes); err != nil {
		t.Fatalf("EncodeInterleaved: %v", err)
	}

	si, got := decodeAll(t, bytes.NewReader(buf.Bytes()))
	if !bytes.Equal(got, pcmBytes) {
		t.Fatalf("round trip mismatch (got %d bytes, want %d)", len(got), len(pcmBytes))
	}
	if si.TotalSamples != nSamples {
		t.Errorf("TotalSamples = %d, want %d", si.TotalSamples, nSamples)
	}
	if want := md5.Sum(pcmBytes); si.MD5 != want {
		t.Errorf("MD5 = %x, want md5(input PCM) = %x", si.MD5, want)
	}
}

// TestEncodeInterleavedPlainWriterMatchesSeekable verifies that the finalized
// non-seekable one-shot header carries the same total_samples and MD5 as the
// seekable one-shot path (only the min/max sizes, which need a seek-back, differ).
func TestEncodeInterleavedPlainWriterMatchesSeekable(t *testing.T) {
	cfg := Config{SampleRate: 48000, BitDepth: 24, Channels: 2, CompressionLevel: 8}
	pcmBytes := genPCM(cfg, 4096*2+777) // two full frames + a short final frame

	var plain bytes.Buffer
	if err := EncodeInterleaved(&plain, cfg, pcmBytes); err != nil {
		t.Fatalf("EncodeInterleaved(plain): %v", err)
	}
	var sb seekBuffer
	if err := EncodeInterleaved(&sb, cfg, pcmBytes); err != nil {
		t.Fatalf("EncodeInterleaved(seekable): %v", err)
	}

	plainSI, _ := decodeAll(t, bytes.NewReader(plain.Bytes()))
	seekSI, _ := decodeAll(t, bytes.NewReader(sb.Bytes()))
	// Both sinks must finalize the same total_samples and MD5 as the known input;
	// asserting each against the expected value also proves the two sinks agree.
	wantSamples := uint64(4096*2 + 777)
	if plainSI.TotalSamples != wantSamples || seekSI.TotalSamples != wantSamples {
		t.Errorf("TotalSamples: plain=%d seekable=%d, want %d", plainSI.TotalSamples, seekSI.TotalSamples, wantSamples)
	}
	wantMD5 := md5.Sum(pcmBytes)
	if plainSI.MD5 != wantMD5 || seekSI.MD5 != wantMD5 {
		t.Errorf("MD5: plain=%x seekable=%x, want %x", plainSI.MD5, seekSI.MD5, wantMD5)
	}
}

// TestEncodeInterleavedEmpty checks the degenerate empty-buffer one-shot: it
// produces a valid, decodable zero-sample stream and, like every other one-shot
// encode, finalizes total_samples (0) and MD5 (of the empty input) identically for
// a non-seekable and a seekable sink. A caller-set Config.TotalSamples is ignored
// (the buffer length is authoritative) rather than tripping the Close mismatch
// check.
func TestEncodeInterleavedEmpty(t *testing.T) {
	cfg := Config{SampleRate: 44100, BitDepth: 16, Channels: 2, CompressionLevel: 5}

	var plain bytes.Buffer
	if err := EncodeInterleaved(&plain, cfg, nil); err != nil {
		t.Fatalf("EncodeInterleaved(empty, non-seekable): %v", err)
	}
	var sb seekBuffer
	if err := EncodeInterleaved(&sb, cfg, nil); err != nil {
		t.Fatalf("EncodeInterleaved(empty, seekable): %v", err)
	}

	plainSI, got := decodeAll(t, bytes.NewReader(plain.Bytes()))
	seekSI, _ := decodeAll(t, bytes.NewReader(sb.Bytes()))
	if len(got) != 0 {
		t.Fatalf("empty encode decoded to %d bytes, want 0", len(got))
	}
	if plainSI.TotalSamples != 0 || seekSI.TotalSamples != 0 {
		t.Errorf("empty total: non-seekable=%d seekable=%d, want 0", plainSI.TotalSamples, seekSI.TotalSamples)
	}
	if want := md5.Sum(nil); plainSI.MD5 != want || seekSI.MD5 != want {
		t.Errorf("empty MD5: non-seekable=%x seekable=%x, want md5(empty)=%x", plainSI.MD5, seekSI.MD5, want)
	}

	// A stray caller-set TotalSamples must not survive an empty buffer.
	cfg.TotalSamples = 12345
	if err := EncodeInterleaved(&bytes.Buffer{}, cfg, nil); err != nil {
		t.Fatalf("EncodeInterleaved(empty, caller TotalSamples set): %v", err)
	}
}

// TestEncodeInterleavedErrors checks that the helper surfaces config validation
// errors and the trailing-partial-sample error (which arises in Close).
func TestEncodeInterleavedErrors(t *testing.T) {
	cfg := Config{SampleRate: 44100, BitDepth: 16, Channels: 2}
	good := genPCM(cfg, 100)

	if err := EncodeInterleaved(&bytes.Buffer{}, Config{}, good); err == nil {
		t.Error("invalid config = nil error, want error")
	}
	if err := EncodeInterleaved(nil, cfg, good); err == nil {
		t.Error("nil writer = nil error, want error")
	}
	// One stray byte: the buffer no longer ends on a whole inter-channel sample.
	stray := append(bytes.Clone(good), 0x01)
	if err := EncodeInterleaved(&bytes.Buffer{}, cfg, stray); err == nil {
		t.Error("trailing partial sample = nil error, want error")
	}
}

// TestEncodeInterleavedSeekTable runs the pooled one-shot path with a SEEKTABLE
// config so the placeholder-reserve and Close patch-back are exercised through
// Reset/pool reuse, not just the plain NewEncoder path.
func TestEncodeInterleavedSeekTable(t *testing.T) {
	cfg := Config{SampleRate: 44100, BitDepth: 16, Channels: 2, CompressionLevel: 5, SeekTableInterval: 4096}
	pcmBytes := genPCM(cfg, 4096*3+77)

	sb := &seekBuffer{}
	if err := EncodeInterleaved(sb, cfg, pcmBytes); err != nil {
		t.Fatalf("EncodeInterleaved: %v", err)
	}

	si, got := decodeAll(t, bytes.NewReader(sb.Bytes()))
	if !bytes.Equal(got, pcmBytes) {
		t.Fatalf("round trip mismatch (got %d bytes, want %d)", len(got), len(pcmBytes))
	}
	bytesPS := (cfg.BitDepth + 7) / 8
	wantTotal := uint64(len(pcmBytes) / (cfg.Channels * bytesPS))
	if si.TotalSamples != wantTotal {
		t.Errorf("TotalSamples=%d, want %d", si.TotalSamples, wantTotal)
	}
}

// TestEncodeInterleavedPoolReuse calls the helper many times back to back with
// varying stream lengths; each call must yield an independent, correct stream,
// proving the internal encoder pool plus Reset do not bleed state between calls.
func TestEncodeInterleavedPoolReuse(t *testing.T) {
	cfg := Config{SampleRate: 22050, BitDepth: 16, Channels: 1, CompressionLevel: 5}
	for i := 1; i <= 8; i++ {
		pcmBytes := genPCM(cfg, 1000*i)
		sb := &seekBuffer{}
		if err := EncodeInterleaved(sb, cfg, pcmBytes); err != nil {
			t.Fatalf("iter %d: EncodeInterleaved: %v", i, err)
		}
		if _, got := decodeAll(t, bytes.NewReader(sb.Bytes())); !bytes.Equal(got, pcmBytes) {
			t.Fatalf("iter %d: round trip mismatch", i)
		}
	}
}

// TestEncodeInterleavedPoolShapeChange alternates the config shape across calls so
// a pooled encoder is repeatedly handed back for a different channel count and LPC
// order, exercising the realloc-on-shape-change branch of Reset through the pool.
// Each stream must still decode back exactly.
func TestEncodeInterleavedPoolShapeChange(t *testing.T) {
	shapes := []Config{
		{SampleRate: 44100, BitDepth: 16, Channels: 1, CompressionLevel: 0},
		{SampleRate: 48000, BitDepth: 24, Channels: 2, CompressionLevel: 8},
		{SampleRate: 22050, BitDepth: 16, Channels: 2, CompressionLevel: 5},
	}
	for i := range 9 {
		cfg := shapes[i%len(shapes)]
		pcmBytes := genPCM(cfg, 4096+101*i)
		sb := &seekBuffer{}
		if err := EncodeInterleaved(sb, cfg, pcmBytes); err != nil {
			t.Fatalf("iter %d (%+v): EncodeInterleaved: %v", i, cfg, err)
		}
		if _, got := decodeAll(t, bytes.NewReader(sb.Bytes())); !bytes.Equal(got, pcmBytes) {
			t.Fatalf("iter %d (%+v): round trip mismatch", i, cfg)
		}
	}
}

// TestEncodeInterleavedConcurrent hammers the helper from many goroutines so the
// race detector validates that the internal sync.Pool usage is concurrency-safe
// and that no encoder is shared mid-stream. Decoding runs after the goroutines
// join (t.Fatalf is only safe on the test goroutine).
func TestEncodeInterleavedConcurrent(t *testing.T) {
	cfg := Config{SampleRate: 44100, BitDepth: 16, Channels: 2, CompressionLevel: 5}
	pcmBytes := genPCM(cfg, 4096+200)

	const n = 16
	results := make([][]byte, n)
	errs := make([]error, n)
	var wg sync.WaitGroup
	for i := range n {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			sb := &seekBuffer{}
			errs[i] = EncodeInterleaved(sb, cfg, pcmBytes)
			results[i] = sb.Bytes()
		}(i)
	}
	wg.Wait()

	for i := range n {
		if errs[i] != nil {
			t.Fatalf("goroutine %d: %v", i, errs[i])
		}
		if _, got := decodeAll(t, bytes.NewReader(results[i])); !bytes.Equal(got, pcmBytes) {
			t.Fatalf("goroutine %d: round trip mismatch", i)
		}
	}
}

// countingCtx is a deterministic context whose Err reports context.Canceled from its
// k-th call on (0-based) and counts every call, so a test can cancel the one-shot at
// an exact check.
type countingCtx struct {
	context.Context
	k, calls int
}

func (c *countingCtx) Err() error {
	c.calls++
	if c.calls > c.k {
		return context.Canceled
	}
	return nil
}

// streamSink is a seekBuffer that also records the stream as it was before the first
// Seek (Close's patching starts with one) and its length after each Write.
type streamSink struct {
	seekBuffer
	streamed []byte
	ends     []int
	seeks    int
}

func (s *streamSink) Write(p []byte) (int, error) {
	if s.seeks == 0 {
		s.streamed = append(s.streamed, p...)
		s.ends = append(s.ends, len(s.streamed))
	}
	return s.seekBuffer.Write(p)
}

func (s *streamSink) Seek(off int64, whence int) (int64, error) {
	s.seeks++
	return s.seekBuffer.Seek(off, whence)
}

// TestEncodeInterleavedContextCancel cancels the one-shot at every check in turn.
// frames lists, for a cancel at check k, how many frames the sink holds after it
// (none: not even the header), so its length pins the number of checks: a cancel past
// the last one is not reported. All calls share one Encoder, as the pool would, and are
// compared with a fresh one, so each call also checks the reuse after the cancel before
// it.
func TestEncodeInterleavedContextCancel(t *testing.T) {
	const none = -1
	const block = encoderBlockSize
	tests := []struct {
		name     string
		samples  int
		skipMD5  bool
		seekable bool
		frames   []int
	}{
		// Three blocks to hash, the header, three to encode, Close.
		{"short final block, plain", 2*block + 100, false, false, []int{none, none, none, none, 0, 1, 2, 2}},
		{"short final block, seekable", 2*block + 100, false, true, []int{none, none, none, none, 0, 1, 2, 2}},
		// Nothing is left for Close on a plain writer, so there is no check before it.
		{"whole blocks, plain", 2 * block, false, false, []int{none, none, none, 0, 1}},
		{"whole blocks, seekable", 2 * block, false, true, []int{none, none, none, 0, 1, 2}},
		{"empty, plain", 0, false, false, []int{none}},
		{"empty, seekable", 0, false, true, []int{none, 0}},
		{"SkipMD5", 2*block + 100, true, false, []int{none, 0, 1, 2, 2}},
	}
	enc := new(Encoder)
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := Config{
				SampleRate: 44100, BitDepth: 16, Channels: 2, CompressionLevel: 5, SkipMD5: tc.skipMD5,
				Tags: []flac.Tag{{Name: tagTitle, Value: "clip"}}, Vendor: "caller",
			}
			pcmBytes := genPCM(cfg, tc.samples)
			encode := func(ctx context.Context, enc *Encoder) (*streamSink, error) {
				t.Helper()
				sink := &streamSink{}
				var w io.Writer = sink
				if !tc.seekable {
					w = struct{ io.Writer }{sink}
				}
				err := encodeInterleaved(ctx, enc, w, cfg, pcmBytes)
				// The one-shot hands enc back to the pool, where these would stay
				// reachable. The check is on enc because sync.Pool may drop it.
				if enc.w != nil || enc.ws != nil || enc.cfg.Tags != nil || enc.cfg.Vendor != "" {
					t.Fatal("Encoder still references the caller's sink, tags or vendor after return")
				}
				return sink, err
			}
			full, err := encode(t.Context(), new(Encoder))
			if err != nil {
				t.Fatalf("complete encode: %v", err)
			}
			total := (tc.samples + block - 1) / block
			header := len(full.ends) - 1 - total // index in ends of the last header write

			for k, frames := range tc.frames {
				ctx := &countingCtx{Context: t.Context(), k: k}
				sink, err := encode(ctx, enc)
				if !errors.Is(err, context.Canceled) {
					t.Fatalf("check %d: err = %v, want it to wrap context.Canceled", k, err)
				}
				if ctx.calls != k+1 {
					t.Errorf("check %d: ctx.Err called %d times, want %d (stop at the first failing check)", k, ctx.calls, k+1)
				}
				var want []byte
				if frames != none {
					want = full.streamed[:full.ends[header+frames]]
				}
				if !bytes.Equal(sink.Bytes(), want) {
					t.Errorf("check %d: sink holds %d bytes, want the first %d of the stream", k, len(sink.Bytes()), len(want))
				}
				if sink.seeks != 0 {
					t.Errorf("check %d: %d seeks after a cancel, want 0", k, sink.seeks)
				}
				if _, _, err := DecodeInterleaved(bytes.NewReader(sink.Bytes())); err == nil && frames < total {
					t.Errorf("check %d: a stream missing frames decoded without an error", k)
				}
			}

			sink, err := encode(&countingCtx{Context: t.Context(), k: len(tc.frames)}, enc)
			if err != nil {
				t.Fatalf("cancel past the last check: err = %v, want nil", err)
			}
			if !bytes.Equal(sink.Bytes(), full.Bytes()) {
				t.Error("cancel past the last check: the stream is not complete")
			}
		})
	}
}

// TestEncodeInterleavedContextCancelShapeChange cancels a call of another shape between
// two encodes of the same one. prepare decides buffer reuse from the shape it recorded
// last, so a canceled call must leave that record matching the buffers it resized: a
// stale LPC order costs compression without breaking the round trip, hence the
// comparison with a fresh encoder's bytes.
func TestEncodeInterleavedContextCancelShapeChange(t *testing.T) {
	cfg := Config{SampleRate: 44100, BitDepth: 16, Channels: 2, CompressionLevel: 8}
	mono, lowerOrder := cfg, cfg
	mono.Channels = 1
	lowerOrder.CompressionLevel = 5
	pcmBytes := genPCM(cfg, encoderBlockSize+100)
	encode := func(enc *Encoder) []byte {
		t.Helper()
		var buf bytes.Buffer
		if err := encodeInterleaved(t.Context(), enc, &buf, cfg, pcmBytes); err != nil {
			t.Fatalf("encodeInterleaved: %v", err)
		}
		return buf.Bytes()
	}
	want := encode(new(Encoder))

	enc := new(Encoder)
	encode(enc)
	canceled, cancel := context.WithCancel(t.Context())
	cancel()
	for _, other := range []Config{mono, lowerOrder} {
		if err := encodeInterleaved(canceled, enc, io.Discard, other, pcmBytes); !errors.Is(err, context.Canceled) {
			t.Fatalf("canceled call: err = %v, want it to wrap context.Canceled", err)
		}
		if !bytes.Equal(encode(enc), want) {
			t.Errorf("after a canceled call with %d channels at level %d: output differs from a fresh encoder's", other.Channels, other.CompressionLevel)
		}
	}
}

// TestEncodeInterleavedContextDone covers the exported function with a context that is
// already done: it must pass the caller's context on, wrap the cause and leave the
// sink untouched.
func TestEncodeInterleavedContextDone(t *testing.T) {
	cfg := Config{SampleRate: 44100, BitDepth: 16, Channels: 2}
	canceled, cancel := context.WithCancel(t.Context())
	cancel()
	expired, cancelExpired := context.WithDeadline(t.Context(), time.Unix(0, 0))
	defer cancelExpired()
	for _, tc := range []struct {
		name string
		ctx  context.Context
		want error
	}{
		{"canceled", canceled, context.Canceled},
		{"deadline exceeded", expired, context.DeadlineExceeded},
	} {
		var buf bytes.Buffer
		if err := EncodeInterleavedContext(tc.ctx, &buf, cfg, genPCM(cfg, 100)); !errors.Is(err, tc.want) {
			t.Errorf("%s: err = %v, want it to wrap %v", tc.name, err, tc.want)
		}
		if buf.Len() != 0 {
			t.Errorf("%s: wrote %d bytes, want 0", tc.name, buf.Len())
		}
	}
}

// TestEncodeInterleavedContextValidation checks that invalid arguments are reported
// even when the context is already done, before anything reaches the sink.
func TestEncodeInterleavedContextValidation(t *testing.T) {
	done, cancel := context.WithCancel(t.Context())
	cancel()
	good := Config{SampleRate: 44100, BitDepth: 16, Channels: 2}
	badTag := good
	badTag.Tags = []flac.Tag{{Name: "A=B", Value: "x"}}
	seekTable := good
	seekTable.SeekTableInterval = 4096
	var buf bytes.Buffer // not an io.WriteSeeker, which SeekTableInterval requires
	for _, tc := range []struct {
		name string
		ctx  context.Context
		w    io.Writer
		cfg  Config
		pcm  []byte
	}{
		{"nil writer", done, nil, good, make([]byte, 8)},
		{"bad config", done, &buf, Config{}, make([]byte, 8)},
		{"partial sample", done, &buf, good, make([]byte, 7)},
		{"bad tag", done, &buf, badTag, make([]byte, 8)},
		{"seek table on a plain writer", done, &buf, seekTable, make([]byte, 8)},
		{"nil context", nil, &buf, good, make([]byte, 8)},
	} {
		err := EncodeInterleavedContext(tc.ctx, tc.w, tc.cfg, tc.pcm)
		if err == nil || errors.Is(err, context.Canceled) {
			t.Errorf("%s: err = %v, want the argument error", tc.name, err)
		}
		if buf.Len() != 0 {
			t.Fatalf("%s: wrote %d bytes, want 0", tc.name, buf.Len())
		}
	}
}
