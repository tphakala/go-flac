package pcm

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"slices"
	"testing"

	flac "github.com/tphakala/go-flac"
	"github.com/tphakala/go-flac/internal/bitio"
	"github.com/tphakala/go-flac/internal/crc"
	"github.com/tphakala/go-flac/internal/frame"
	"github.com/tphakala/go-flac/internal/meta"
)

// seekEndUnsupported is an io.ReadSeeker that supports SeekStart and SeekCurrent but
// rejects SeekEnd, like some streaming sources. NewDecoder must degrade to forward-only
// instead of failing construction.
type seekEndUnsupported struct{ r *bytes.Reader }

func (s seekEndUnsupported) Read(p []byte) (int, error) { return s.r.Read(p) }

func (s seekEndUnsupported) Seek(off int64, whence int) (int64, error) {
	if whence == io.SeekEnd {
		return 0, errors.New("SeekEnd not supported")
	}
	return s.r.Seek(off, whence)
}

func TestNewDecoderDegradesWhenSeekEndUnsupported(t *testing.T) {
	data, _ := encodeRamp(t, 2, 16, 2*4096)
	dec, err := NewDecoder(seekEndUnsupported{bytes.NewReader(data)})
	if err != nil {
		t.Fatalf("NewDecoder should degrade to forward-only, not fail: %v", err)
	}
	// Seeking is unsupported on a source whose length we could not measure.
	if _, err := dec.SeekToSample(100); !errors.Is(err, flac.ErrSeekUnsupported) {
		t.Fatalf("SeekToSample err = %v, want ErrSeekUnsupported", err)
	}
	// Forward decode still reads the whole stream cleanly.
	if _, err := io.Copy(io.Discard, dec); err != nil {
		t.Fatalf("forward decode after degrade: %v", err)
	}
}

// encodeRampUnknownMaxBlock encodes the ramp, then zeroes STREAMINFO's min/max
// block-size fields to synthesize a stream whose max block size is unknown
// (MaxBlock == 0). go-flac's own encoder no longer emits 0 there (it now finalizes a
// spec-legal block size up front even on a non-seekable sink, see upfrontBlockSize),
// but foreign streams, notably libFLAC streaming output, still can, and the decoder
// must seek in them by discovering the nominal block size from the first frame. This
// keeps that decoder path covered now that the encoder cannot produce the input for it.
func encodeRampUnknownMaxBlock(t *testing.T, channels, bps, samples int) []byte {
	t.Helper()
	var buf bytes.Buffer // io.Writer but NOT io.WriteSeeker
	enc, err := NewEncoder(&buf, Config{SampleRate: 44100, Channels: channels, BitDepth: bps, CompressionLevel: 2})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := enc.Write(rawRamp(channels, bps, samples)); err != nil {
		t.Fatal(err)
	}
	if err := enc.Close(); err != nil {
		t.Fatal(err)
	}
	data := buf.Bytes()
	// STREAMINFO body starts at byte 8 ("fLaC" marker + 4-byte block header); the min
	// block size is bytes 8..9 and the max block size bytes 10..11 (big-endian uint16).
	// Zero both to reproduce the "unknown block size" stream the decoder's
	// discover-from-first-frame seek path handles. The block-size fields are covered by
	// no checksum, so patching them yields a well-formed metadata block.
	data[8], data[9], data[10], data[11] = 0, 0, 0, 0
	return data
}

func TestSeekStreamWithoutMaxBlockSize(t *testing.T) {
	// A stream with STREAMINFO max block size 0 (unknown), as a foreign streaming
	// encoder can produce. Seeking from a seekable source must still land
	// sample-accurately by discovering the nominal block size from the first frame.
	const ch, bps, n = 2, 16, 5*4096 + 13
	data := encodeRampUnknownMaxBlock(t, ch, bps, n)
	sm, err := meta.ReadMetadata(bitio.NewReader(bytes.NewReader(data)))
	if err != nil {
		t.Fatal(err)
	}
	if sm.MaxBlock != 0 {
		t.Fatalf("precondition: MaxBlock = %d, want 0 (non-seekable encode)", sm.MaxBlock)
	}
	for _, tg := range []int64{0, 1, 4096, 9000} {
		dec, err := NewDecoder(bytes.NewReader(data))
		if err != nil {
			t.Fatal(err)
		}
		got, err := dec.SeekToSample(tg)
		if err != nil {
			t.Fatalf("seek %d: %v", tg, err)
		}
		if got != tg {
			t.Fatalf("seek %d returned %d", tg, got)
		}
		if v := readChan0(t, dec, ch, bps); v != rampValue(tg, bps) {
			t.Fatalf("seek %d: chan0 = %d, want %d", tg, v, rampValue(tg, bps))
		}
	}
}

func TestNarrowBySeekTableIgnoresCorruptOffset(t *testing.T) {
	// A corrupt SEEKTABLE point (byte offset overflowing int64, or pointing past the
	// stream) must not push the search bounds outside [audioStart, streamEnd].
	d := &Decoder{audioStart: 100, streamEnd: 10000}
	d.seekPoints = []meta.SeekPoint{
		{SampleNumber: 4096, ByteOffset: 5000},            // valid: brackets below the target
		{SampleNumber: 0, ByteOffset: 1 << 40},            // corrupt: huge offset, sample <= target
		{SampleNumber: 9000, ByteOffset: uint64(1) << 63}, // corrupt: negative as int64
	}
	const target = 5000
	lo, hi := d.narrowBySeekTable(target, d.audioStart, d.streamEnd)
	if lo < d.audioStart || lo > d.streamEnd || hi < d.audioStart || hi > d.streamEnd || lo > hi {
		t.Fatalf("corrupt seek points pushed bounds out of range: lo=%d hi=%d (audioStart=%d streamEnd=%d)",
			lo, hi, d.audioStart, d.streamEnd)
	}
}

// oversizedFrame builds a CRC-valid mono frame of rangeFrameSamples samples, numbered
// num, that is larger than maxProbeWindow. The subframe is FIXED order 0 with Rice
// parameter 0, so a residual is a run of zero bits and a one, and the first run is
// longer than the window. Its value needs a stream of 28 bits per sample or more. No
// encoder writes such a frame.
func oversizedFrame(num byte) []byte {
	hdr := []byte{0xFF, 0xF8, 0x60, 0x00, num, rangeFrameSamples - 1} // rate and depth from STREAMINFO
	f := make([]byte, 0, maxProbeWindow+16)
	f = append(f, hdr...)
	f = append(f, crc.Checksum8(hdr), 0x10) // FIXED, order 0; the Rice header is ten zero bits
	f = f[:len(f)+maxProbeWindow]
	f = append(f, 0xFF, 0xFF) // ends the long run, then 15 zero residuals
	return binary.BigEndian.AppendUint16(f, crc.Checksum16(f))
}

// TestSeekFrameLargerThanProbeWindow pins that the probe window bounds memory, not what
// a seek can find: a frame that does not fit it is decoded from the source, and one the
// strict decode does not reach is an error, never taken for the end of the stream.
func TestSeekFrameLargerThanProbeWindow(t *testing.T) {
	const samples = 2 * rangeFrameSamples // one ordinary frame, then the oversized one
	oversized := oversizedFrame(1)
	for _, c := range []struct {
		name         string
		total        uint64
		junk         []byte // between the two frames
		target, want int64
		wantErr      error
	}{
		{"target inside it", samples, nil, rangeFrameSamples, rangeFrameSamples, nil},
		{"past it, unknown length", 0, nil, 100, samples, nil},
		{"after bytes without a sync code, unknown length", 0, []byte{0x00, 0x01, 0x02}, 100, 0, flac.ErrUnsupported},
	} {
		t.Run(c.name, func(t *testing.T) {
			si := flac.StreamInfo{SampleRate: 44100, Channels: 1, BitDepth: 32, TotalSamples: c.total}
			var b bytes.Buffer
			if err := meta.WriteStreamHeader(&b, meta.EncodeStreamInfo(si, rangeFrameSamples, rangeFrameSamples, 0, 1<<24-1)); err != nil {
				t.Fatal(err)
			}
			b.Write(rangeTestFrame(0, rangeTestSamples(0)))
			b.Write(c.junk)
			b.Write(oversized)
			dec := mustDecoder(t, bytes.NewReader(b.Bytes()))
			// A point past every target at the first frame leaves only the forward scan;
			// halving 16 MiB of zeros would be most of the test's work.
			dec.seekPoints = []meta.SeekPoint{{SampleNumber: 1 << 35, ByteOffset: 0}}
			landed, err := dec.SeekToSample(c.target)
			if landed != c.want || !errors.Is(err, c.wantErr) {
				t.Fatalf("SeekToSample(%d) = (%d, %v), want (%d, %v)", c.target, landed, err, c.want, c.wantErr)
			}
			if c.target == rangeFrameSamples {
				if v := readChan0(t, dec, 1, 32); v <= maxProbeWindow {
					t.Fatalf("first sample = %d, want the oversized residual", v)
				}
			}
		})
	}
}

// TestSeekPastDamagedFrameLargerThanWindow pins that a seek lands on the frame after a
// damaged one when neither fits the first probe window, because STREAMINFO claims too
// small a max frame size. The bytes read for the frames before end inside the damaged
// one, so only a new read, with a window that grows, reaches the good frame. In those
// bytes the damaged frame looks cut, or like no frame when its sync code is gone.
func TestSeekPastDamagedFrameLargerThanWindow(t *testing.T) {
	const block, damaged = 4096, 2 // level 2 block size, frame number
	for _, name := range []string{"CRC", "sync code"} {
		t.Run(name, func(t *testing.T) {
			stream := encodeNoise(t, 8, 24, 4*block, false) // about 98 KB per frame
			stream[15], stream[16], stream[17] = 0, 0, 16   // STREAMINFO max frame size
			off := len(truncateAtFrameBoundary(t, stream, damaged))
			if name == "CRC" {
				off = len(truncateAtFrameBoundary(t, stream, damaged+1)) - 1
			}
			stream[off] ^= 1
			landed, err := mustDecoder(t, bytes.NewReader(stream)).SeekToSample(damaged * block)
			if want := int64(damaged+1) * block; err != nil || landed != want {
				t.Fatalf("SeekToSample(%d) = (%d, %v), want (%d, nil)", damaged*block, landed, err, want)
			}
		})
	}
}

// smallFrameStream builds an unknown-length 16-bit mono stream of frames CONSTANT frames
// of rangeFrameSamples samples each, about 13 bytes per frame. Every sample is value.
func smallFrameStream(t *testing.T, frames, maxFrame int, value int32) []byte {
	t.Helper()
	si := flac.StreamInfo{SampleRate: 44100, Channels: 1, BitDepth: 16}
	var b bytes.Buffer
	if err := meta.WriteStreamHeader(&b, meta.EncodeStreamInfo(si, rangeFrameSamples, rangeFrameSamples, 0, maxFrame)); err != nil {
		t.Fatal(err)
	}
	ch := [][]int32{slices.Repeat([]int32{value}, rangeFrameSamples)}
	bw, ws := bitio.NewWriter(), new(frame.Workspace)
	for num := range frames {
		bw.Reset()
		b.Write(frame.EncodeFrame(bw, ws, frame.Params{}, si, ch, uint64(num)))
	}
	return b.Bytes()
}

// TestSeekReadsSmallFramesOnce pins that the forward scan of a seek steps through the
// bytes it has already read, instead of reading a new window for each frame it passes.
// The first window needs both its limits: the max frame size of the first row asks for one
// that holds only two frames, and that of the second row for one that holds the whole
// stream, which every halving step would read to its end.
func TestSeekReadsSmallFramesOnce(t *testing.T) {
	for _, c := range []struct{ maxFrame, frames int }{
		{16, 20000},
		{1<<24 - 1, 160000},
	} {
		t.Run(fmt.Sprintf("max frame size %d", c.maxFrame), func(t *testing.T) {
			stream := smallFrameStream(t, c.frames, c.maxFrame, 1)
			src := &readCountingSeeker{Reader: bytes.NewReader(stream)}
			dec := mustDecoder(t, src)
			total := int64(c.frames) * rangeFrameSamples
			for _, target := range []int64{rangeFrameSamples, total / 2, total + 1} {
				src.reads, src.bytes = 0, 0
				landed, err := dec.SeekToSample(target)
				if want := min(target, total); err != nil || landed != want {
					t.Fatalf("SeekToSample(%d) = (%d, %v), want (%d, nil)", target, landed, err, want)
				}
				if limit := 4 * len(stream); src.bytes > limit {
					t.Errorf("SeekToSample(%d) read %d bytes of a %d-byte stream, want at most %d", target, src.bytes, len(stream), limit)
				}
				if src.reads > 16 { // it takes 2 to 7
					t.Errorf("SeekToSample(%d) made %d reads, want at most 16", target, src.reads)
				}
			}
		})
	}
}
