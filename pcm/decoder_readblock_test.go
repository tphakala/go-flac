package pcm

import (
	"bytes"
	"errors"
	"io"
	"runtime"
	"testing"
)

// readCountingSeeker counts Read calls and the bytes they return on a seekable
// in-memory source, so a test can see how many requests the decoder's buffered reader
// issues and how much a seek reads. Seeks are forwarded untouched and are not counted.
type readCountingSeeker struct {
	*bytes.Reader
	reads int
	bytes int
}

func (c *readCountingSeeker) Read(p []byte) (int, error) {
	n, err := c.Reader.Read(p)
	c.reads++
	c.bytes += n
	return n, err
}

// TestDecoderReadsSourceInLargeBlocks pins the decoder's source read size. The
// decoder reads the caller's source directly (no bufio), so each refill is one
// Read call, which is one syscall on an *os.File. Each row covers one way the
// decoder's reader is built or rebound: a fresh decoder, a Reset onto a decoder
// that already owns a buffer, a seek that reuses the reader, and a seek that must
// build a new one because a failed seek dropped it. Decoding to the end also
// verifies the STREAMINFO MD5 on the first two rows, so frames that straddle 64
// KiB refills are checked end to end.
func TestDecoderReadsSourceInLargeBlocks(t *testing.T) {
	const block = 64 << 10 // hard-coded: the contract is a 64 KiB request, not whatever the constant says
	stream := makeStream(t, resetShapes["stereo16"], 100000)
	maxReads := len(stream)/block + 2 // one request per block, plus the EOF read

	drain := func(t *testing.T, d *Decoder) {
		t.Helper()
		if _, err := io.Copy(io.Discard, d); err != nil {
			t.Fatalf("decode: %v", err)
		}
	}

	t.Run("fresh", func(t *testing.T) {
		src := &readCountingSeeker{Reader: bytes.NewReader(stream)}
		d, err := NewDecoder(src)
		if err != nil {
			t.Fatalf("NewDecoder: %v", err)
		}
		drain(t, d)
		if src.reads > maxReads {
			t.Errorf("fresh decoder issued %d reads for %d bytes, want <= %d", src.reads, len(stream), maxReads)
		}
	})

	t.Run("reset_keeps_block", func(t *testing.T) {
		other := makeStream(t, resetShapes["mono24"], 9000)
		d, err := NewDecoder(bytes.NewReader(other))
		if err != nil {
			t.Fatalf("NewDecoder: %v", err)
		}
		drain(t, d)
		src := &readCountingSeeker{Reader: bytes.NewReader(stream)}
		if err := d.Reset(src); err != nil {
			t.Fatalf("Reset: %v", err)
		}
		drain(t, d)
		if src.reads > maxReads {
			t.Errorf("reset decoder issued %d reads for %d bytes, want <= %d", src.reads, len(stream), maxReads)
		}
	})

	t.Run("after_seek", func(t *testing.T) {
		src := &readCountingSeeker{Reader: bytes.NewReader(stream)}
		d, err := NewDecoder(src)
		if err != nil {
			t.Fatalf("NewDecoder: %v", err)
		}
		if _, err := d.SeekToSample(50000); err != nil {
			t.Fatalf("SeekToSample: %v", err)
		}
		src.reads = 0 // count only the reads the reused reader issues after the seek
		drain(t, d)
		if src.reads > maxReads {
			t.Errorf("post-seek decode issued %d reads, want <= %d", src.reads, maxReads)
		}
	})

	t.Run("after_failed_seek", func(t *testing.T) {
		src := newFailingSource(stream)
		d, err := NewDecoder(src)
		if err != nil {
			t.Fatalf("NewDecoder: %v", err)
		}
		src.arm(0) // the seek's first source read fails and the decoder drops its reader
		if _, err := d.SeekToSample(60000); !errors.Is(err, errSourceIO) {
			t.Fatalf("SeekToSample err = %v, want errSourceIO", err)
		}
		src.disarm()
		if _, err := d.SeekToSample(50000); err != nil {
			t.Fatalf("retried SeekToSample: %v", err)
		}
		src.reads = 0 // count only the reads the rebuilt reader issues
		drain(t, d)
		if src.reads > maxReads {
			t.Errorf("decode after a failed seek issued %d reads, want <= %d", src.reads, maxReads)
		}
	})
}

// allocatedBytes returns how many bytes op allocates. TotalAlloc is cumulative, so GC
// timing does not matter. A test that calls it must not be parallel: a concurrent test's
// allocations would be counted.
func allocatedBytes(op func()) uint64 {
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	op()
	runtime.ReadMemStats(&after)
	return after.TotalAlloc - before.TotalAlloc
}

// TestDecoderReusesReadBuffer measures bytes allocated, not objects, because the
// read buffer is a single large object that an allocation count barely notices
// (see TestDecodeResetReuseAllocs). Both a Reset and a seek must reuse the
// decoder's read buffer; a path that built a fresh one would allocate at least the
// 8 KiB bitio default, far above the bound.
func TestDecoderReusesReadBuffer(t *testing.T) {
	const perOpLimit = 4096 // bytes; measured per-op churn is a few hundred bytes
	const iters = 20
	stream := makeStream(t, resetShapes["stereo16"], 100000)
	targets := []int64{10000, 60000, 30000, 90000}

	d, err := NewDecoder(bytes.NewReader(stream))
	if err != nil {
		t.Fatalf("NewDecoder: %v", err)
	}
	if _, err := io.Copy(io.Discard, d); err != nil {
		t.Fatalf("warm decode: %v", err)
	}
	for _, s := range targets { // warm the probe buffer and the seek path
		if _, err := d.SeekToSample(s); err != nil {
			t.Fatalf("warm seek: %v", err)
		}
	}
	sr := bytes.NewReader(stream)

	perOp := func(op func(i int)) uint64 {
		return allocatedBytes(func() {
			for i := range iters {
				op(i)
			}
		}) / iters
	}

	resetBytes := perOp(func(int) {
		sr.Reset(stream)
		if err := d.Reset(sr); err != nil {
			t.Fatalf("Reset: %v", err)
		}
		if _, err := io.Copy(io.Discard, d); err != nil {
			t.Fatalf("decode: %v", err)
		}
	})
	t.Logf("Reset+decode allocates %d B/op", resetBytes)
	if resetBytes >= perOpLimit {
		t.Errorf("Reset+decode allocated %d B/op, want < %d (read buffer not reused)", resetBytes, perOpLimit)
	}

	seekBytes := perOp(func(i int) {
		if _, err := d.SeekToSample(targets[i%len(targets)]); err != nil {
			t.Fatalf("SeekToSample: %v", err)
		}
	})
	t.Logf("SeekToSample allocates %d B/op", seekBytes)
	if seekBytes >= perOpLimit {
		t.Errorf("SeekToSample allocated %d B/op, want < %d (read buffer not reused)", seekBytes, perOpLimit)
	}
}

// TestDecoderMemoryIndependentOfFrameSize pins that Read and WriteTo hold one read block of
// the source at a time and never a whole frame. DefaultMaxDecodedBytes sends callers to
// NewDecoder for that. The frame here is valid, 16 samples long and larger than 16 MiB.
func TestDecoderMemoryIndependentOfFrameSize(t *testing.T) {
	const limit = 1 << 20 // bytes; the read block is 64 KiB, everything else is far smaller
	stream := wideMonoStream(t, rangeFrameSamples, rangeFrameSamples, rangeFrameSamples, oversizedFrame(0))

	for _, c := range []struct {
		name string
		src  func(*Decoder) io.Reader
	}{
		{"WriteTo", func(d *Decoder) io.Reader { return d }},          // io.Copy prefers it to Read
		{"Read", func(d *Decoder) io.Reader { return readerOnly{d} }}, // hides WriteTo
	} {
		t.Run(c.name, func(t *testing.T) {
			got := allocatedBytes(func() {
				n, err := io.Copy(io.Discard, c.src(mustDecoder(t, bytes.NewReader(stream))))
				if err != nil || n != 4*rangeFrameSamples {
					t.Fatalf("decoded %d bytes, err %v, want %d and no error", n, err, 4*rangeFrameSamples)
				}
			})
			if got > limit {
				t.Errorf("decoding a stream of %d bytes allocated %d bytes, want at most %d", len(stream), got, limit)
			}
		})
	}
}
