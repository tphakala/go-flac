package pcm

import (
	"bytes"
	"errors"
	"io"
	"testing"
)

// buildRamp is encodeRamp without a *testing.T, for use in fuzz seed construction
// where no test context exists. It panics on the encode errors that cannot occur for
// these fixed, valid inputs.
func buildRamp(channels, bps, samples int) (data []byte, count int) {
	var sb seekBuffer
	enc, err := NewEncoder(&sb, Config{SampleRate: 44100, Channels: channels, BitDepth: bps, CompressionLevel: 2})
	if err != nil {
		panic(err)
	}
	bytesPS := (bps + 7) / 8
	pcm := make([]byte, samples*channels*bytesPS)
	idx := 0
	for s := range samples {
		for c := range channels {
			v := uint32(int32(s + c))
			for b := range bytesPS {
				pcm[idx] = byte(v >> (uint(b) * 8))
				idx++
			}
		}
	}
	if _, err := enc.Write(pcm); err != nil {
		panic(err)
	}
	if err := enc.Close(); err != nil {
		panic(err)
	}
	return sb.Bytes(), samples
}

// sequentialEnd returns the sample count of an intact stream: one that decodes from its
// first frame to a clean end, with the frames numbered in one of the ways a seek can
// follow. Either every number is the count of samples before the frame, which a seek
// assumes only for frames of the variable kind or when STREAMINFO names no single block
// size, or every number is the frame index and all blocks but the last have one size, the
// one in STREAMINFO if it names one. ok is false for any other stream, whose frame
// numbers say nothing about its length.
func sequentialEnd(data []byte) (end int64, ok bool) {
	d, err := NewDecoder(bytes.NewReader(data), SkipMD5Verification())
	if err != nil {
		return 0, false
	}
	bySample, byIndex := true, true
	block := d.nominalBlock // the size of all blocks but the last, 0 while unknown
	for i := uint64(0); ; i++ {
		start := d.decoded
		err := d.decodeNextFrame()
		if errors.Is(err, io.EOF) {
			return int64(d.decoded), bySample || byIndex
		}
		if err != nil {
			return 0, false
		}
		fr := &d.frame
		bySample = bySample && fr.Number == start && (fr.VariableBlockSize || d.nominalBlock == 0)
		byIndex = byIndex && fr.Number == i && !fr.VariableBlockSize && start == i*uint64(block)
		if block == 0 {
			block = fr.BlockSize
		}
	}
}

// FuzzSeek checks what a nil error from SeekToSample promises: below a known total, a
// position at or after the target with audio to read; for an unknown length, a position
// before the target only at the end of the stream, and then the right one.
func FuzzSeek(f *testing.F) {
	base, total := buildRamp(2, 16, 4096*3+50)
	f.Add(base, int64(0))
	f.Add(base, int64(total)-1)
	f.Add(base, int64(total)+5)
	// The last frame is missing: a target inside it, and one at the cut.
	cut := truncateAtFrameBoundary(f, base, 3)
	f.Add(cut, int64(total)-1)
	f.Add(cut, int64(3*4096))
	// Unknown length, with a last frame the search passes while it halves the range.
	f.Add(encodeNoise(f, 2, 24, 3*4096, false), int64(20000))
	// Fixed-blocksize frames that code sample numbers.
	old, _, _ := numberedStream(f, 100, 4608, oldFormatBlocks, bySample)
	f.Add(old, int64(9000))
	// A damaged middle frame that seems to run past the end of the source.
	cutLooking := bytes.Clone(base)
	cutLooking[frameOffsets(f, base, 1)[1]+16] ^= 0x80
	f.Add(cutLooking, int64(total)-1)
	f.Fuzz(func(t *testing.T, data []byte, target int64) {
		dec, err := NewDecoder(bytes.NewReader(data))
		if err != nil {
			return // not a valid stream; nothing to seek
		}
		got, err := dec.SeekToSample(target)
		if err != nil {
			return
		}
		if got < 0 {
			t.Fatalf("seek returned negative sample %d", got)
		}
		n, rerr := dec.Read(make([]byte, 1))
		tot := int64(dec.Info().TotalSamples)
		switch {
		case tot > 0 && target >= tot:
			if got != tot {
				t.Fatalf("seek to %d returned %d, want TotalSamples %d", target, got, tot)
			}
		case tot > 0:
			if got < target || got > tot || n != 1 {
				t.Fatalf("seek to %d of %d returned %d, then Read = (%d, %v); want a position from the target on, with audio", target, tot, got, n, rerr)
			}
		case got < target:
			if n != 0 || !errors.Is(rerr, io.EOF) {
				t.Fatalf("seek to %d returned %d, then Read = (%d, %v); want io.EOF", target, got, n, rerr)
			}
			if end, ok := sequentialEnd(data); ok && got != end {
				t.Fatalf("seek past the end returned %d, want the stream end %d", got, end)
			}
		}
	})
}
