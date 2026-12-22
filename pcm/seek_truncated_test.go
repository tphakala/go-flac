package pcm

import (
	"bytes"
	"errors"
	"io"
	"math/rand"
	"testing"

	flac "github.com/tphakala/go-flac"
)

// encodeNoise encodes seeded noise at level 2 (4096-sample blocks). Noise barely
// compresses, so the stream size is predictable from the shape. A seekable sink
// records TotalSamples; a plain bytes.Buffer leaves it 0 (unknown length).
func encodeNoise(tb testing.TB, channels, bps, samples int, knownTotal bool) []byte {
	tb.Helper()
	cfg := Config{SampleRate: 48000, Channels: channels, BitDepth: bps, CompressionLevel: 2}
	r := rand.New(rand.NewSource(int64(samples)))
	pcm := make([]byte, samples*channels*((bps+7)/8))
	for i := range pcm {
		pcm[i] = byte(r.Intn(256))
	}
	var sb seekBuffer
	var buf bytes.Buffer
	var w io.Writer = &buf
	if knownTotal {
		w = &sb
	}
	enc, err := NewEncoder(w, cfg)
	if err != nil {
		tb.Fatal(err)
	}
	if _, err := enc.Write(pcm); err != nil {
		tb.Fatal(err)
	}
	if err := enc.Close(); err != nil {
		tb.Fatal(err)
	}
	if knownTotal {
		return sb.Bytes()
	}
	return buf.Bytes()
}

// TestSeekIntoCutLastFrame pins that a seek whose target lies in a final frame cut
// short by the end of the source reports ErrTruncatedStream (wrapping
// io.ErrUnexpectedEOF), sticky like the other seek failures, instead of a position
// before the target with a nil error. Targets in the intact frames before the cut
// still land exactly, and reading on from them reports the cut when it is reached.
func TestSeekIntoCutLastFrame(t *testing.T) {
	const block = 4096 // level 2 block size
	for _, c := range []struct {
		name                   string
		channels, bps, samples int
		knownTotal, overLinear bool
	}{
		{"large known total", 8, 24, 6 * block, true, true},
		{"large unknown total", 8, 24, 6 * block, false, true},
		{"small known total", 2, 16, 12000, true, false},
		{"small unknown total", 2, 16, 12000, false, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			full := encodeNoise(t, c.channels, c.bps, c.samples, c.knownTotal)
			frameBytes := c.channels * ((c.bps + 7) / 8)
			want, err := io.ReadAll(mustDecoder(t, bytes.NewReader(full)))
			if err != nil {
				t.Fatal(err)
			}
			lastFirst := (c.samples - 1) / block * block
			lastStart := len(truncateAtFrameBoundary(t, full, lastFirst/block))
			cut := full[:lastStart+(len(full)-lastStart)/2] // mid-body of the last frame
			const linearWindow = 1 << 16                    // searchFrame's linear-scan threshold
			if c.overLinear != (len(cut) > linearWindow) {
				t.Fatalf("cut stream is %d bytes; the case needs it on the other side of the 64 KiB linear window", len(cut))
			}

			cutTargets := []int64{int64(lastFirst), int64(c.samples - 1)}
			if !c.knownTotal {
				cutTargets = append(cutTargets, int64(c.samples+5000))
			}
			for _, tg := range cutTargets {
				dec, err := NewDecoder(bytes.NewReader(cut), SkipMD5Verification())
				if err != nil {
					t.Fatal(err)
				}
				landed, err := dec.SeekToSample(tg)
				if !errors.Is(err, flac.ErrTruncatedStream) || !errors.Is(err, io.ErrUnexpectedEOF) {
					t.Fatalf("SeekToSample(%d) = (%d, %v), want an error wrapping ErrTruncatedStream and io.ErrUnexpectedEOF", tg, landed, err)
				}
				if n, rerr := dec.Read(make([]byte, 4)); n != 0 || !errors.Is(rerr, flac.ErrTruncatedStream) {
					t.Fatalf("Read after the failed seek = (%d, %v), want (0, the sticky ErrTruncatedStream)", n, rerr)
				}
			}

			// The last sample of the last intact frame. For the large shape the binary
			// search probes the cut frame on the way here, so a search that treated a
			// cut probe as fatal fails this target.
			tg := int64(lastFirst - 1)
			dec, err := NewDecoder(bytes.NewReader(cut), SkipMD5Verification())
			if err != nil {
				t.Fatal(err)
			}
			landed, err := dec.SeekToSample(tg)
			if err != nil || landed != tg {
				t.Fatalf("SeekToSample(%d) = (%d, %v), want (%d, nil)", tg, landed, err, tg)
			}
			got, rerr := io.ReadAll(dec)
			if !errors.Is(rerr, flac.ErrTruncatedStream) || !errors.Is(rerr, io.ErrUnexpectedEOF) {
				t.Fatalf("read on from %d: err = %v, want ErrTruncatedStream wrapping io.ErrUnexpectedEOF", tg, rerr)
			}
			if wantRest := want[int(tg)*frameBytes : lastFirst*frameBytes]; !bytes.Equal(got, wantRest) {
				t.Fatalf("read on from %d: got %d bytes, want the %d intact bytes before the cut frame", tg, len(got), len(wantRest))
			}
		})
	}
}

// TestSeekPastMissingOrDamagedEnd pins that a seek fails, sticky, with the error a
// sequential Read reports when the target is below the STREAMINFO total but no good
// frame holds it or follows it, or, for an unknown length, when the last frame is there
// but damaged. It must not return a position with a nil error.
func TestSeekPastMissingOrDamagedEnd(t *testing.T) {
	const samples = 12000 // frames start at 0, 4096 and 8192
	full := encodeNoise(t, 2, 16, samples, true)
	table := encodeRampSeektable(t, 2, 16, samples, 4096) // its last point is the last frame
	large := encodeNoise(t, 2, 24, 4*4096, true)
	noFrames := truncateAtFrameBoundary(t, full, 0)
	cut := truncateAtFrameBoundary(t, full, 2) // the last frame is gone
	last := len(cut)
	unknown := encodeNoise(t, 2, 16, samples, false) // same frame offsets as full
	flip := func(stream []byte, off int) []byte {
		b := bytes.Clone(stream)
		b[off] ^= 1
		return b
	}
	cutTable := truncateAtFrameBoundary(t, table, 2)
	cutLarge := truncateAtFrameBoundary(t, large, 3)
	for _, c := range []struct {
		name     string
		stream   []byte
		target   int64
		want     error
		midFrame bool // the error also wraps io.ErrUnexpectedEOF
	}{
		{name: "missing frame", stream: cut, target: samples - 1, want: flac.ErrTruncatedStream},
		{name: "missing frame, target at the cut", stream: cut, target: 8192, want: flac.ErrTruncatedStream},
		{name: "missing frame, seek table", stream: cutTable, target: samples - 1, want: flac.ErrTruncatedStream},
		{name: "missing frame, seek table, target at the cut", stream: cutTable, target: 8192, want: flac.ErrTruncatedStream},
		{name: "missing frame, large stream", stream: cutLarge, target: 4*4096 - 1, want: flac.ErrTruncatedStream},
		{name: "no frames, target 0", stream: noFrames, target: 0, want: flac.ErrTruncatedStream},
		{name: "one byte of the last frame", stream: full[:last+1], target: samples - 1, want: flac.ErrTruncatedStream, midFrame: true},
		{name: "last frame CRC", stream: flip(full, len(full)-1), target: samples - 1, want: flac.ErrCRCMismatch},
		{name: "last frame sync code", stream: flip(full, last), target: samples - 1, want: flac.ErrUnsupported},
		// The reserved bit of byte 3 gives ErrUnsupported, as a missing sync code does,
		// but here the sync code is intact, so this is a frame and not a trailing tag.
		{name: "last frame reserved bit, unknown length", stream: flip(unknown, last+3), target: samples + 5000, want: flac.ErrUnsupported},
		{name: "damaged frame before a cut one", stream: flip(full, last-1)[:last+100], target: samples - 1, want: flac.ErrCRCMismatch},
	} {
		t.Run(c.name, func(t *testing.T) {
			check := func(op string, err error) {
				t.Helper()
				if !errors.Is(err, c.want) || errors.Is(err, io.ErrUnexpectedEOF) != c.midFrame {
					t.Fatalf("%s error = %v, want %v (wrapping io.ErrUnexpectedEOF: %v)", op, err, c.want, c.midFrame)
				}
			}
			dec := mustDecoder(t, bytes.NewReader(c.stream), SkipMD5Verification())
			_, err := io.Copy(io.Discard, dec)
			check("sequential decode", err)

			if err := dec.Reset(bytes.NewReader(c.stream), SkipMD5Verification()); err != nil {
				t.Fatal(err)
			}
			landed, err := dec.SeekToSample(c.target)
			check("SeekToSample", err)
			n, err := dec.Read(make([]byte, 4))
			check("Read after the failed seek", err)
			if landed != 0 || n != 0 {
				t.Fatalf("SeekToSample = %d and Read = %d bytes with an error, want 0 and 0", landed, n)
			}
		})
	}
}

// TestSeekPastEndUnknownLengthIntact pins the case those errors must stay silent for: an
// intact unknown-length stream sought past its last frame positions at end-of-stream,
// returns the total sample count and reads io.EOF. The trailing-bytes row ends the stream
// with bytes that hold no sync code, so the last probe reads a non-empty tail and must
// report no frame rather than a cut one. The large row is over the 64 KiB linear window
// with its last frame in the upper half, so the search passes that frame while it is
// still halving the range.
func TestSeekPastEndUnknownLengthIntact(t *testing.T) {
	for _, c := range []struct {
		name         string
		bps, samples int
		trailing     []byte
	}{
		{"exact end", 16, 12000, nil},
		{"trailing bytes without a sync code", 16, 12000, []byte{0x00, 0x01, 0x02}},
		{"one trailing byte", 16, 12000, []byte{0xFF}},
		{"trailing bytes with the reserved sync bit set", 16, 12000, []byte{0xFF, 0xFB, 0x90}},
		{"large", 24, 3 * 4096, nil},
		{"no frames", 16, 0, nil},
	} {
		t.Run(c.name, func(t *testing.T) {
			stream := append(encodeNoise(t, 2, c.bps, c.samples, false), c.trailing...)
			dec := mustDecoder(t, bytes.NewReader(stream), SkipMD5Verification())
			if dec.Info().TotalSamples != 0 {
				t.Fatalf("TotalSamples = %d, the stream must be unknown-length", dec.Info().TotalSamples)
			}
			landed, err := dec.SeekToSample(int64(c.samples) + 5000)
			if err != nil || landed != int64(c.samples) {
				t.Fatalf("SeekToSample past the end = (%d, %v), want (%d, nil)", landed, err, c.samples)
			}
			if n, rerr := dec.Read(make([]byte, 4)); n != 0 || !errors.Is(rerr, io.EOF) {
				t.Fatalf("Read after the past-end seek = (%d, %v), want (0, io.EOF)", n, rerr)
			}
		})
	}
}
