package pcm

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"
	"weak"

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
			stream := wideMonoStream(t, c.total, rangeFrameSamples, rangeFrameSamples,
				rangeTestFrame(0, rangeTestSamples(0)), c.junk, oversized)
			dec := mustDecoder(t, bytes.NewReader(stream))
			landed, err := dec.SeekToSample(c.target)
			if landed != c.want || !errors.Is(err, c.wantErr) {
				t.Fatalf("SeekToSample(%d) = (%d, %v), want (%d, %v)", c.target, landed, err, c.want, c.wantErr)
			}
			if kept := cap(dec.probeBuf); kept > probeChunkMax {
				t.Errorf("the seek keeps a window of %d bytes", kept)
			}
			if c.target == rangeFrameSamples {
				if v := readChan0(t, dec, 1, 32); v <= maxProbeWindow {
					t.Fatalf("first sample = %d, want the oversized residual", v)
				}
			}
		})
	}
}

// TestSeekWindowKept pins that a seek leaves a window of ordinary size for the next one, and
// that nothing holds on to a larger one.
func TestSeekWindowKept(t *testing.T) {
	stream := wideMonoStream(t, 2*rangeFrameSamples, rangeFrameSamples, rangeFrameSamples,
		rangeTestFrame(0, rangeTestSamples(0)), rangeTestFrame(1, rangeTestSamples(500)))
	for _, size := range []int{probeChunkMax, probeChunkMax + 1} {
		dec := mustDecoder(t, bytes.NewReader(stream))
		dec.probeBuf = make([]byte, size) // the seek reads into it
		window := weak.Make(&dec.probeBuf[0])
		checkMonoSeek(t, dec, rangeFrameSamples+3, rangeFrameSamples+3, 32, 503)
		runtime.GC()
		if kept, want := window.Value() != nil, size <= probeChunkMax; kept != want {
			t.Errorf("window of %d bytes kept: %v, want %v", size, kept, want)
		}
		runtime.KeepAlive(dec)
	}
}

// wideMonoStream builds a 32-bit mono stream from the bytes of its frames. The total and
// the block sizes go into STREAMINFO as they are.
func wideMonoStream(t *testing.T, total uint64, minBlock, maxBlock int, frames ...[]byte) []byte {
	t.Helper()
	si := flac.StreamInfo{SampleRate: 44100, Channels: 1, BitDepth: 32, TotalSamples: total}
	var b bytes.Buffer
	if err := meta.WriteStreamHeader(&b, meta.EncodeStreamInfo(si, minBlock, maxBlock, 0, 1<<24-1)); err != nil {
		t.Fatal(err)
	}
	for _, f := range frames {
		b.Write(f)
	}
	return b.Bytes()
}

// TestSeekLearnsFromFrameLargerThanProbeWindow pins that a frame that does not fit the
// probe window still shows how the frames are numbered, as the first frame, as the second
// and as both.
func TestSeekLearnsFromFrameLargerThanProbeWindow(t *testing.T) {
	const block = rangeFrameSamples
	small := func(num int) []byte { return rangeTestFrame(num, rangeTestSamples(500)) }
	for _, c := range []struct {
		name               string
		minBlock, maxBlock int
		frames             [][]byte
	}{
		{"first frame, frame numbers", 0, 0, [][]byte{oversizedFrame(0), small(1), small(2)}},
		{"second frame, sample numbers", block, 2 * block, [][]byte{small(0), oversizedFrame(block), small(2 * block)}},
	} {
		t.Run(c.name, func(t *testing.T) {
			dec := mustDecoder(t, bytes.NewReader(wideMonoStream(t, 3*block, c.minBlock, c.maxBlock, c.frames...)))
			checkMonoSeek(t, dec, 2*block+3, 2*block+3, 32, 503)
		})
	}
	t.Run("both frames, sample numbers", func(t *testing.T) {
		dec := mustDecoder(t, bytes.NewReader(wideMonoStream(t, 2*block, block, 2*block, oversizedFrame(0), oversizedFrame(block))))
		checkMonoSeek(t, dec, block+3, block+3, 32, 0)
	})
}

// TestLearnNumberingFromOnlyFrame pins that a frame larger than the probe window that ends
// the stream is enough: nothing is left that a probe could have missed. A seek learns from
// it only when bytes inside the frame happen to form a small one, so this calls the method.
func TestLearnNumberingFromOnlyFrame(t *testing.T) {
	dec := mustDecoder(t, bytes.NewReader(wideMonoStream(t, rangeFrameSamples, 0, 0, oversizedFrame(0))))
	dec.scanBudget = maxScanCost
	if err := dec.learnNumbering(); err != nil || dec.nominalBlock != rangeFrameSamples {
		t.Fatalf("learnNumbering = %v with nominalBlock %d, want nil and %d", err, dec.nominalBlock, rangeFrameSamples)
	}
}

// failBlockAt is a source that fails the reads of the decoder's bit reader at one offset
// until it is cleared. The larger reads of a seek probe pass.
type failBlockAt struct {
	*bytes.Reader
	off int64 // 0 when cleared
}

func (f *failBlockAt) Read(p []byte) (int, error) {
	if pos := f.Size() - int64(f.Len()); f.off > 0 && pos == f.off && len(p) <= streamReadBlock {
		return 0, errSourceIO
	}
	return f.Reader.Read(p)
}

// TestSeekLearningSourceError pins that a read error while a seek learns the numbering
// fails the seek and leaves no guess behind for the retry.
func TestSeekLearningSourceError(t *testing.T) {
	const block = rangeFrameSamples
	stream := wideMonoStream(t, 3*block, block, 2*block,
		rangeTestFrame(0, rangeTestSamples(0)),
		oversizedFrame(block), // too large for a probe, so the bit reader reads it
		rangeTestFrame(2*block, rangeTestSamples(500)))
	second := frameOffsets(t, stream, 1)[1]
	src := &failBlockAt{Reader: bytes.NewReader(stream), off: int64(second)}
	dec := mustDecoder(t, src)
	const target = 2*block + 3
	if landed, err := dec.SeekToSample(target); !errors.Is(err, errSourceIO) {
		t.Errorf("SeekToSample(%d) = (%d, %v), want the source error", target, landed, err)
	}
	src.off = 0
	checkMonoSeek(t, dec, target, target, 32, 503)
}

// TestSeekNumberingUnknownPastProbeWindow pins that a seek does not guess the numbering
// when good frames may follow a damaged one that no probe window reaches the end of.
func TestSeekNumberingUnknownPastProbeWindow(t *testing.T) {
	const block, target = rangeFrameSamples, 3000
	stream, offs, _ := numberedStream(t, block, 2*block, slices.Repeat([]int{block}, 1000), bySample)
	damaged := oversizedFrame(block)
	damaged[len(damaged)-1] ^= 1
	stream = slices.Replace(stream, offs[1], offs[2], damaged...)
	landed, err := mustDecoder(t, bytes.NewReader(stream)).SeekToSample(target)
	if !errors.Is(err, flac.ErrCRCMismatch) {
		t.Fatalf("SeekToSample(%d) = (%d, %v), want ErrCRCMismatch", target, landed, err)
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

// byIndex and bySample are the two ways a frame number can count: the frames, or the
// samples before the frame, which the fixed-blocksize frames of some old encoders do.
func byIndex(i, _ int) uint64      { return uint64(i) }
func bySample(_, first int) uint64 { return uint64(first) }

// oldFormatBlocks are block sizes as an encoder of the old variable-blocksize format
// writes them. Only bySample numbers can place such blocks.
var oldFormatBlocks = []int{4608, 2304, 2304, 1152, 576, 4608, 2304, 100}

// numberedStream builds a 16-bit mono stream of fixed-blocksize frames of noise, one per
// element of blocks, that number gives their frame numbers from the frame's index and
// first sample. minBlock and maxBlock go into STREAMINFO as they are. offs holds the
// byte offsets of the frames and of the end of the stream.
func numberedStream(tb testing.TB, minBlock, maxBlock int, blocks []int, number func(i, first int) uint64) (stream []byte, offs []int, samples []int32) {
	tb.Helper()
	r := rand.New(rand.NewSource(1))
	for _, n := range blocks {
		for range n {
			samples = append(samples, int32(int16(r.Uint32())))
		}
	}
	si := flac.StreamInfo{SampleRate: 44100, Channels: 1, BitDepth: 16, TotalSamples: uint64(len(samples))}
	var b bytes.Buffer
	if err := meta.WriteStreamHeader(&b, meta.EncodeStreamInfo(si, minBlock, maxBlock, 0, 0)); err != nil {
		tb.Fatal(err)
	}
	bw, ws := bitio.NewWriter(), new(frame.Workspace)
	first := 0
	for i, n := range blocks {
		offs = append(offs, b.Len())
		b.Write(frame.EncodeFrame(bw, ws, frame.Params{}, si, [][]int32{samples[first : first+n]}, number(i, first)))
		first += n
	}
	return b.Bytes(), append(offs, b.Len()), samples
}

// checkMonoSeek seeks to target in a mono stream of the given bit depth and checks the
// position reported and the sample read there.
func checkMonoSeek(t *testing.T, dec *Decoder, target, want int64, bps int, sample int32) {
	t.Helper()
	landed, err := dec.SeekToSample(target)
	if err != nil || landed != want {
		t.Errorf("SeekToSample(%d) = (%d, %v), want (%d, nil)", target, landed, err, want)
		return
	}
	if v := readChan0(t, dec, 1, bps); v != sample {
		t.Errorf("SeekToSample(%d): first sample = %d, want %d", target, v, sample)
	}
}

// checkSeekFails checks that a seek fails with all the errors in want, and that it fails
// in the same way when it is repeated: a failed seek must leave nothing for the next one.
func checkSeekFails(t *testing.T, dec *Decoder, target int64, want ...error) {
	t.Helper()
	for try := range 2 {
		landed, err := dec.SeekToSample(target)
		for _, w := range want {
			if !errors.Is(err, w) {
				t.Errorf("SeekToSample(%d), try %d = (%d, %v), want %v", target, try+1, landed, err, w)
			}
		}
	}
}

// TestSeekLearnsFrameNumbering pins that a seek finds out from the frames whether their
// numbers count frames or samples when STREAMINFO does not say, or says something the
// frames contradict. Every seek runs on a new decoder, because the result must not
// depend on what an earlier seek met.
func TestSeekLearnsFrameNumbering(t *testing.T) {
	for _, c := range []struct {
		name               string
		minBlock, maxBlock int
		blocks             []int
		number             func(i, first int) uint64
		damaged            []int // frames with a wrong CRC-16
		wantErr            error // of every seek
	}{
		{"sample numbers", 100, 4608, oldFormatBlocks, bySample, nil, nil},
		{"sample numbers, frame 1 damaged", 100, 4608, oldFormatBlocks, bySample, []int{1}, nil},
		{"sample numbers, frames 0 to 2 damaged", 100, 4608, oldFormatBlocks, bySample, []int{0, 1, 2}, nil},
		{"one good frame is not enough to tell", 100, 4608, oldFormatBlocks, bySample, []int{0, 1, 2, 3, 5, 6, 7}, flac.ErrCRCMismatch},
		{"sample numbers, first block of 1", 1, 4608, []int{1, 4608, 100, 7}, bySample, nil, nil},
		{"frame numbers, short last block as the minimum", 100, 4096, []int{4096, 4096, 4096, 4096, 100}, byIndex, nil, nil},
		{"frame numbers, frame 1 damaged", 100, 4096, []int{4096, 4096, 4096, 4096, 100}, byIndex, []int{1}, nil},
		{"frame numbers, frames 0 and 1 damaged", 100, 4096, []int{4096, 4096, 4096, 4096, 100}, byIndex, []int{0, 1}, nil},
		{"frame numbers, claimed maximum too small", 4096, 4096, []int{16384, 16384, 16384, 3000}, byIndex, nil, nil},
		{"single frame", 16, 4608, []int{3000}, byIndex, nil, nil},
	} {
		t.Run(c.name, func(t *testing.T) {
			stream, offs, samples := numberedStream(t, c.minBlock, c.maxBlock, c.blocks, c.number)
			for _, i := range c.damaged {
				damageFrames(stream, offs, i, i+1)
			}
			first := 0
			for i, n := range c.blocks {
				landing := first // a target in a damaged frame lands on the next good one
				for good := i; slices.Contains(c.damaged, good); good++ {
					landing += c.blocks[good]
				}
				for _, target := range []int{first, first + n/2, first + n - 1} {
					dec := mustDecoder(t, bytes.NewReader(stream))
					if c.wantErr != nil {
						checkSeekFails(t, dec, int64(target), c.wantErr)
						continue
					}
					want := max(target, landing)
					checkMonoSeek(t, dec, int64(target), int64(want), 16, samples[want])
				}
				first += n
			}
		})
	}
}

// TestSeekNumberingWithOneGoodFrame pins what a seek does when only the first frame is
// good. Number 0 is sample 0 however the frames are numbered, so that frame is still found,
// whether the next one is cut or damaged; with any other number the seek reports what
// follows it.
func TestSeekNumberingWithOneGoodFrame(t *testing.T) {
	stream, offs, samples := numberedStream(t, 100, 4608, []int{4608, 2304}, byIndex)
	checkMonoSeek(t, mustDecoder(t, bytes.NewReader(stream[:len(stream)-3])), 100, 100, 16, samples[100])
	damageFrames(stream, offs, 1, 2)
	checkMonoSeek(t, mustDecoder(t, bytes.NewReader(stream)), 100, 100, 16, samples[100])

	fromSeven := func(i, _ int) uint64 { return uint64(i) + 7 }
	stream, _, _ = numberedStream(t, 100, 4608, []int{4608, 2304}, fromSeven)
	dec := mustDecoder(t, bytes.NewReader(stream[:len(stream)-3]))
	checkSeekFails(t, dec, 5000, flac.ErrTruncatedStream, io.ErrUnexpectedEOF)
}

// TestSeekNumberingShrunkSource pins that a seek does not learn the numbering from a source
// that is shorter than when the decoder was built, so a retry lands once it is whole again.
func TestSeekNumberingShrunkSource(t *testing.T) {
	const target = 9000
	stream, offs, samples := numberedStream(t, 100, 4608, oldFormatBlocks, bySample)
	src := bytes.NewReader(stream)
	dec := mustDecoder(t, src)
	src.Reset(stream[:offs[1]])
	if landed, err := dec.SeekToSample(100); !errors.Is(err, flac.ErrTruncatedStream) {
		t.Errorf("SeekToSample(100) = (%d, %v), want ErrTruncatedStream", landed, err)
	}
	src.Reset(stream)
	checkMonoSeek(t, dec, target, target, 16, samples[target])
}

// TestSeekNumberingGrownSource pins that a seek does not place a frame before the numbering
// is known when only the strict decode reaches it, here because the source has grown since
// the decoder was built. The frame has number 7, so it does not start at sample 0.
func TestSeekNumberingGrownSource(t *testing.T) {
	fromSeven := func(i, _ int) uint64 { return uint64(i) + 7 }
	stream, offs, _ := numberedStream(t, 100, 4608, []int{4608, 2304}, fromSeven)
	src := bytes.NewReader(stream[:offs[0]+100])
	dec := mustDecoder(t, src)
	src.Reset(stream)
	checkSeekFails(t, dec, 100, flac.ErrTruncatedStream)
}

// TestSeekSingleFrameAfterScanLimit pins that a stream of one good frame is still found when
// bytes inside that frame have used up the budget for rejected frame starts: nothing, or
// only a tag, follows the frame, so the seek has missed nothing.
func TestSeekSingleFrameAfterScanLimit(t *testing.T) {
	const block = 65535
	stream, offs, samples := numberedStream(t, 16, block, []int{block}, byIndex)
	start := []byte{0xFF, 0xF8, 0x70, 0x70, 0x00, 0xFF, 0xFF, 0, 0x80} // 8 channels of 65536 samples, bad subframe
	start[7] = crc.Checksum8(start[:7])
	f := stream[offs[0]:]                         // the samples are stored verbatim
	copy(f[len(f)/2+8:], bytes.Repeat(start, 20)) // where the first probe of the seek begins
	binary.BigEndian.PutUint16(f[len(f)-2:], crc.Checksum16(f[:len(f)-2]))
	for _, trailer := range [][]byte{nil, append([]byte("TAG"), make([]byte, 125)...)} {
		src := bytes.NewReader(append(bytes.Clone(stream), trailer...))
		checkMonoSeek(t, mustDecoder(t, src), 100, 100, 16, samples[100])
	}
}

// TestSeekVariableBlockSizeFrames pins that a seek takes the numbers of frames of the
// variable-blocksize kind for sample numbers without learning them from other frames: one
// good frame is enough.
func TestSeekVariableBlockSizeFrames(t *testing.T) {
	stream, offs, samples := numberedStream(t, 100, 4608, oldFormatBlocks, bySample)
	f := stream[offs[4]:offs[5]]
	n := 5 // the length of the header, which ends before the CRC-8 that matches it
	for crc.Checksum8(f[:n]) != f[n] {
		n++
	}
	f[1] |= 1 // blocking strategy bit
	f[n] = crc.Checksum8(f[:n])
	binary.BigEndian.PutUint16(f[len(f)-2:], crc.Checksum16(f[:len(f)-2]))
	damageFrames(stream, offs, 0, 4)
	damageFrames(stream, offs, 5, len(oldFormatBlocks))
	const target = 10400 // in frame 4
	checkMonoSeek(t, mustDecoder(t, bytes.NewReader(stream)), target, target, 16, samples[target])
}

// TestResetForgetsFrameNumbering pins that what a seek learned from one stream is not
// applied to the next.
func TestResetForgetsFrameNumbering(t *testing.T) {
	old, _, _ := numberedStream(t, 100, 4608, oldFormatBlocks, bySample)
	dec := mustDecoder(t, bytes.NewReader(old))
	if _, err := dec.SeekToSample(9000); err != nil {
		t.Fatal(err)
	}
	stream, _, samples := numberedStream(t, 100, 4096, []int{4096, 4096, 4096, 100}, byIndex)
	if err := dec.Reset(bytes.NewReader(stream)); err != nil {
		t.Fatal(err)
	}
	checkMonoSeek(t, dec, 9000, 9000, 16, samples[9000])
}

// TestSeekCorpusFrameNumbering checks the two corpus files whose STREAMINFO does not
// explain their frame numbers against a full decode.
func TestSeekCorpusFrameNumbering(t *testing.T) {
	if _, err := os.Stat(filepath.Join(corpusRoot, "subset")); err != nil {
		t.Skipf("corpus unavailable (submodule not checked out?): %v", err)
	}
	for _, name := range []string{
		"subset/27 - old format variable blocksize file created with Flake 0.11.flac",
		"faulty/01 - wrong max blocksize.flac",
	} {
		t.Run(name, func(t *testing.T) {
			data, err := os.ReadFile(filepath.Join(corpusRoot, filepath.FromSlash(name)))
			if err != nil {
				t.Fatal(err)
			}
			want, info, err := DecodeInterleaved(bytes.NewReader(data))
			if err != nil {
				t.Fatal(err)
			}
			frameBytes := info.Channels * ((info.BitDepth + 7) / 8)
			total := len(want) / frameBytes
			for i := range 20 {
				target := i * total / 20
				dec := mustDecoder(t, bytes.NewReader(data))
				landed, err := dec.SeekToSample(int64(target))
				if err != nil || landed != int64(target) {
					t.Errorf("SeekToSample(%d) = (%d, %v), want (%d, nil)", target, landed, err, target)
					continue
				}
				got := make([]byte, 16*frameBytes)
				if _, err := io.ReadFull(dec, got); err != nil {
					t.Fatal(err)
				}
				if !bytes.Equal(got, want[target*frameBytes:][:len(got)]) {
					t.Errorf("SeekToSample(%d): the audio is not that of a full decode there", target)
				}
			}
		})
	}
}

// TestSeekPastFrameThatSeemsCut pins that a damaged frame does not hide the good one
// after it, in particular when the damage makes it seem to run past the end of the
// source, as a flipped bit in a block size or in a Rice parameter can.
func TestSeekPastFrameThatSeemsCut(t *testing.T) {
	stream, samples := encodeRamp(t, 2, 16, 3*4096)
	offs := frameOffsets(t, stream, 3)
	target := int64(samples) - 1
	for bit := range 8 * (offs[2] - offs[1]) {
		data := bytes.Clone(stream)
		data[offs[1]+bit/8] ^= 0x80 >> (bit % 8)
		landed, err := mustDecoder(t, bytes.NewReader(data)).SeekToSample(target)
		if err != nil || landed != target {
			t.Errorf("bit %d of frame 1 flipped: SeekToSample(%d) = (%d, %v), want (%d, nil)", bit, target, landed, err, target)
		}
	}
}

// TestSeekPastLongDamagedRun pins that a seek charges a damaged frame once per probe. The
// rows differ in the max frame size of STREAMINFO, which sets the first read window, and
// so in what would charge the run again and use up the budget before the good frame after
// it: a small window that has to grow, or a large one that goes back to bytes the probe
// before it read.
func TestSeekPastLongDamagedRun(t *testing.T) {
	const frames, block = 150, 4096
	stream := encodeNoise(t, 2, 16, frames*block, true)
	offs := frameOffsets(t, stream, frames)
	for _, c := range []struct {
		name     string
		maxFrame byte // the high byte of the 24-bit field
		from, to int  // the damaged frames
	}{
		{"window grows", 0, 20, 90},
		{"bytes read before", 8, 21, 105},
	} {
		t.Run(c.name, func(t *testing.T) {
			data := bytes.Clone(stream)
			data[15] = c.maxFrame // STREAMINFO max frame size
			damageFrames(data, offs, c.from, c.to)
			target, want := int64(c.from)*block, int64(c.to)*block
			landed, err := mustDecoder(t, bytes.NewReader(data)).SeekToSample(target)
			if err != nil || landed != want {
				t.Fatalf("SeekToSample(%d) = (%d, %v), want (%d, nil)", target, landed, err, want)
			}
		})
	}
}

// TestSeekScanLimit pins the limit on the frame starts a seek may reject: a seek that
// reaches it fails rather than taking the frames it did not look at for missing.
func TestSeekScanLimit(t *testing.T) {
	const block = rangeFrameSamples

	t.Run("600 damaged frames", func(t *testing.T) {
		stream := smallFrameStream(t, 700, 16, 1)
		damageFrames(stream, frameOffsets(t, stream, 700), 50, 650)
		dec := mustDecoder(t, bytes.NewReader(stream))
		for range 2 { // each seek has its own limit
			landed, err := dec.SeekToSample(50 * block)
			if err != nil || landed != 650*block {
				t.Fatalf("SeekToSample = (%d, %v), want (%d, nil)", landed, err, 650*block)
			}
		}
	})
	t.Run("1200 damaged frames", func(t *testing.T) {
		stream := smallFrameStream(t, 1300, 16, 1)
		damageFrames(stream, frameOffsets(t, stream, 1300), 50, 1250)
		dec := mustDecoder(t, bytes.NewReader(stream))
		landed, err := dec.SeekToSample(50 * block)
		if !errors.Is(err, flac.ErrCRCMismatch) {
			t.Fatalf("SeekToSample = (%d, %v), want ErrCRCMismatch", landed, err)
		}
		if _, rerr := dec.Read(make([]byte, 2)); !errors.Is(rerr, flac.ErrCRCMismatch) {
			t.Fatalf("Read after the failed seek: %v, want ErrCRCMismatch", rerr)
		}
	})
	t.Run("not the end of an unknown-length stream", func(t *testing.T) {
		stream := smallFrameStream(t, 1300, 16, 1)
		offs := frameOffsets(t, stream, 1300)
		damageFrames(stream, offs, 1, 1300)
		stream = slices.Insert(stream, offs[1], 0) // on its own, a byte that is no frame ends the stream
		landed, err := mustDecoder(t, bytes.NewReader(stream)).SeekToSample(10 * block)
		if !errors.Is(err, flac.ErrUnsupported) {
			t.Fatalf("SeekToSample = (%d, %v), want ErrUnsupported", landed, err)
		}
	})
	t.Run("too many damaged frames to tell how they are numbered", func(t *testing.T) {
		stream, offs, _ := numberedStream(t, block, 4096, slices.Repeat([]int{block}, 1300), bySample)
		damageFrames(stream, offs, 1, 1250)
		landed, err := mustDecoder(t, bytes.NewReader(stream)).SeekToSample(0)
		if !errors.Is(err, flac.ErrCRCMismatch) {
			t.Fatalf("SeekToSample = (%d, %v), want ErrCRCMismatch", landed, err)
		}
	})
	t.Run("reads no more once it is reached", func(t *testing.T) {
		const frames = 40000
		stream := smallFrameStream(t, frames, 16, 1)
		damageFrames(stream, frameOffsets(t, stream, frames), frames/4, 3*frames/4)
		src := &readCountingSeeker{Reader: bytes.NewReader(stream)}
		dec := mustDecoder(t, src)
		const early = frames / 8 * block
		if landed, err := dec.SeekToSample(early); err != nil || landed != early {
			t.Fatalf("SeekToSample(%d) = (%d, %v), want (%d, nil)", early, landed, err, early)
		}
		src.bytes = 0
		if landed, err := dec.SeekToSample(frames / 2 * block); !errors.Is(err, flac.ErrCRCMismatch) {
			t.Fatalf("SeekToSample(%d) = (%d, %v), want ErrCRCMismatch", frames/2*block, landed, err)
		}
		if src.bytes > len(stream) {
			t.Errorf("the failed seek read %d bytes of a %d-byte stream", src.bytes, len(stream))
		}
	})
}

// TestSeekWrongSeekTableUpperBound pins that a SEEKTABLE point past the target whose
// offset lies far before it does not make the seek step through all the frames between.
func TestSeekWrongSeekTableUpperBound(t *testing.T) {
	const frames, target = 160000, 120000 * rangeFrameSamples
	stream := smallFrameStream(t, frames, 16, 1)
	offs := frameOffsets(t, stream, 20)
	src := &readCountingSeeker{Reader: bytes.NewReader(stream)}
	dec := mustDecoder(t, src)
	dec.seekPoints = []meta.SeekPoint{
		{SampleNumber: target - rangeFrameSamples, ByteOffset: uint64(offs[10] - offs[0])},
		{SampleNumber: target + rangeFrameSamples, ByteOffset: uint64(offs[20] - offs[0])},
	}
	src.reads, src.bytes = 0, 0
	landed, err := dec.SeekToSample(target)
	if err != nil || landed != target {
		t.Fatalf("SeekToSample(%d) = (%d, %v), want (%d, nil)", target, landed, err, target)
	}
	if src.reads > 16 || src.bytes > 10*probeChunkMin {
		t.Errorf("SeekToSample(%d) made %d reads and read %d bytes, want at most 16 and %d", target, src.reads, src.bytes, 10*probeChunkMin)
	}
}
