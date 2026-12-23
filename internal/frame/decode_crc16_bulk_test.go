package frame

import (
	"bytes"
	"errors"
	"testing"

	flac "github.com/tphakala/go-flac"
	"github.com/tphakala/go-flac/internal/bitio"
)

// randStereo16 builds one block of deterministic near-random 16-bit stereo PCM. The high
// entropy defeats compression, so the encoded frame is large (well over the 8 KiB reader
// block), which is what forces the decoder across a readMore refill.
func randStereo16(bs int, seed uint32) (left, right []int32) {
	left = make([]int32, bs)
	right = make([]int32, bs)
	s := seed
	nxt := func() int32 { s = s*1664525 + 1013904223; return int32(s>>16&0xFFFF) - 32768 } // full signed 16-bit
	for i := range left {
		left[i] = nxt()
		right[i] = nxt()
	}
	return left, right
}

// TestDecodeLargeFrameCrossesReaderRefill encodes one frame large enough to span several
// 8 KiB reader buffers, so decoding it drives the deferred CRC-16 tap through multiple
// readMore refills. The CRC-16, continued from one run of bytes to the next, must still
// match the stored frame CRC-16, and every sample must round-trip. Sabotage: dropping the
// readMore deferred flush loses the pre-refill bytes, and starting each run at 0 loses the
// runs before it, so Decode returns ErrCRCMismatch here.
//
// Then a damaged byte of the first block, folded before the first refill, must make the
// CRC-16 reject the frame. The encoder stores this noise in VERBATIM subframes, so byte
// 4096 is part of a raw sample, and nothing else in the decode fails before the CRC-16
// does.
func TestDecodeLargeFrameCrossesReaderRefill(t *testing.T) {
	si := flac.StreamInfo{SampleRate: 44100, Channels: 2, BitDepth: 16}
	const bs = 8192
	p := Params{Stereo: StereoFull, MaxPartitionOrder: 6, MaxLPCOrder: 8, LPCPrecision: 14, ExhaustiveFixed: true}
	l, r := randStereo16(bs, 0x12345678)

	bw := bitio.NewWriter()
	fb := EncodeFrame(bw, NewWorkspace(bs, 2, 8), p, si, [][]int32{l, r}, 0)
	if len(fb) <= 8192 {
		t.Fatalf("encoded frame is %d bytes; the test needs > 8192 to cross a reader refill", len(fb))
	}

	var fr Frame
	if err := Decode(bitio.NewReader(bytes.NewReader(fb)), si, &fr); err != nil {
		t.Fatalf("decode large multi-refill frame: %v", err)
	}
	if fr.BlockSize != bs || len(fr.Channels) != 2 {
		t.Fatalf("bs=%d nch=%d", fr.BlockSize, len(fr.Channels))
	}
	for i := range bs {
		if fr.Channels[0][i] != l[i] || fr.Channels[1][i] != r[i] {
			t.Fatalf("sample %d: got (%d,%d) want (%d,%d)", i, fr.Channels[0][i], fr.Channels[1][i], l[i], r[i])
		}
	}

	fb[4096] ^= 0xFF
	if err := Decode(bitio.NewReader(bytes.NewReader(fb)), si, &fr); !errors.Is(err, flac.ErrCRCMismatch) {
		t.Fatalf("corrupted pre-refill body byte: err = %v, want ErrCRCMismatch", err)
	}
}
