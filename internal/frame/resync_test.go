package frame

import (
	"bytes"
	"testing"

	flac "github.com/tphakala/go-flac"
	"github.com/tphakala/go-flac/internal/bitio"
	"github.com/tphakala/go-flac/internal/crc"
)

func TestFindNextFrameLocatesAndVerifies(t *testing.T) {
	frameBytes, si := oneFrameBytes(t) // 2ch, 16bps, 64-sample block

	// Embed the frame after some junk that includes a false 0xFF 0xF8 sync
	// and ends with a 0xFF right before the sync code of the frame.
	junk := []byte{0x00, 0x11, 0xFF, 0xF8, 0x99, 0xAA, 0xFF}
	data := append(bytes.Clone(junk), frameBytes...)

	var fr Frame
	var r bitio.Reader
	start, consumed, res := FindNextFrame(&r, data, true, new(1<<30), si, &fr)
	if res != FrameFound {
		t.Fatalf("res = %v, want FrameFound", res)
	}
	if start != len(junk) {
		t.Fatalf("start = %d, want %d (false sync in junk must be rejected by CRC-16)", start, len(junk))
	}
	if consumed != len(frameBytes) {
		t.Fatalf("consumed = %d, want %d", consumed, len(frameBytes))
	}
}

func TestFindNextFrameTruncatedTail(t *testing.T) {
	frameBytes, si := oneFrameBytes(t)
	data := frameBytes[:len(frameBytes)-3] // cut the CRC-16 / tail off
	var fr Frame
	var r bitio.Reader
	_, _, res := FindNextFrame(&r, data, true, new(1<<30), si, &fr)
	if res != FrameTruncated {
		t.Fatalf("res = %v, want FrameTruncated", res)
	}
}

func TestFindNextFrameNotFound(t *testing.T) {
	_, si := oneFrameBytes(t)
	var fr Frame
	var r bitio.Reader
	_, _, res := FindNextFrame(&r, []byte{0x01, 0x02, 0x03, 0x04}, true, new(1<<30), si, &fr)
	if res != FrameNotFound {
		t.Fatalf("res = %v, want FrameNotFound", res)
	}
}

func oneFrameBytes(t *testing.T) ([]byte, flac.StreamInfo) {
	t.Helper()
	si := flac.StreamInfo{SampleRate: 44100, Channels: 2, BitDepth: 16}
	ch := [][]int32{make([]int32, 64), make([]int32, 64)}
	for i := range ch[0] {
		ch[0][i] = int32(i - 32)
		ch[1][i] = int32(64 - i)
	}
	bw := bitio.NewWriter()
	buf := EncodeFrame(bw, NewWorkspace(len(ch[0]), len(ch), 12), Params{}, si, ch, 0)
	out := make([]byte, len(buf))
	copy(out, buf)
	return out, si
}

// withCRC8 returns the header bytes h followed by their CRC-8.
func withCRC8(h ...byte) []byte { return append(h, crc.Checksum8(h)) }

// cutStart is the header of a CRC-8-valid stereo frame of 65536 samples per channel.
// Decoded, it runs past any data these tests put behind it.
func cutStart() []byte {
	return append(withCRC8(0xFF, 0xF8, 0x70, 0x10, 0x00, 0xFF, 0xFF), 0x02) // first subframe VERBATIM
}

// TestFindNextFrameCutStart pins what the scan does with a frame start that runs past
// the data: more data may complete it, unless there is none.
func TestFindNextFrameCutStart(t *testing.T) {
	good, si := oneFrameBytes(t)
	cut := cutStart()
	both := append(bytes.Clone(cut), good...)
	for _, c := range []struct {
		name      string
		data      []byte
		atEnd     bool
		res       FindResult
		start     int
		wantSpent bool
	}{
		{"good frame after it, at the end", both, true, FrameFound, len(cut), true},
		{"good frame after it, not at the end", both, false, FrameTruncated, 0, false},
		{"nothing after it", cut, true, FrameTruncated, len(cut) - 1, true},
		{"cut before the header CRC-8", cut[:5], true, FrameTruncated, 4, true},
		{"cut after the sync code", cut[:2], true, FrameTruncated, 1, true},
		{"cut inside the sync code", cut[:1], true, FrameNotFound, 0, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			var fr Frame
			var r bitio.Reader
			const limit = 1000
			budget := limit
			start, _, res := FindNextFrame(&r, c.data, c.atEnd, &budget, si, &fr)
			if res != c.res || start != c.start {
				t.Errorf("= (start %d, %v), want (%d, %v)", start, res, c.start, c.res)
			}
			if spent := limit - budget; (spent > 0) != c.wantSpent {
				t.Errorf("charged %d to the budget, want a charge: %v", spent, c.wantSpent)
			}
		})
	}
}

// TestFindNextFrameBudget pins that the scan stops at the first damaged frame the budget
// does not cover, and then says that it cannot tell instead of that there is no frame.
func TestFindNextFrameBudget(t *testing.T) {
	good, si := oneFrameBytes(t)
	const damaged = 5
	bad := bytes.Clone(good)
	bad[len(bad)-1] ^= 1
	data := append(bytes.Repeat(bad, damaged), good...)
	for _, c := range []struct {
		budget int
		res    FindResult
	}{
		{damaged - 1, FrameTruncated},
		{damaged, FrameFound},
	} {
		var fr Frame
		var r bitio.Reader
		budget := c.budget
		if _, _, res := FindNextFrame(&r, data, true, &budget, si, &fr); res != c.res {
			t.Errorf("%d damaged frames with a budget of %d: %v, want %v", damaged, c.budget, res, c.res)
		}
	}
}

// TestFindNextFrameCharge pins that a rejected frame start is charged for the samples it
// claims and the bytes it reads, which is what decoding it costs. The rows share a Frame,
// so the last one also checks that a rejected header is not charged for the one before.
func TestFindNextFrameCharge(t *testing.T) {
	longRun := append(withCRC8(0xFF, 0xF8, 0x60, 0x08, 0x00, 15), 0x10) // FIXED, then a run of zeros in the first residual
	si := flac.StreamInfo{SampleRate: 44100, Channels: 1, BitDepth: 16}
	var fr Frame
	var r bitio.Reader
	for _, c := range []struct {
		name string
		data []byte
		want int
	}{
		{"claims 16 samples, reads 1 MiB", append(longRun, make([]byte, 1<<20)...), 1 + 16},
		{"claims 8 x 65536 samples", withCRC8(0xFF, 0xF8, 0x70, 0x70, 0x00, 0xFF, 0xFF), 1 + 64},
		{"reserved channel assignment", withCRC8(0xFF, 0xF8, 0x70, 0xF0, 0x00, 0xFF, 0xFF), 1},
	} {
		const limit = 1000
		budget := limit
		FindNextFrame(&r, c.data, true, &budget, si, &fr)
		if spent := limit - budget; spent != c.want {
			t.Errorf("%s: charged %d, want %d", c.name, spent, c.want)
		}
	}
}

// TestFindNextFrameSkipsBareSyncCodes pins that a sync code without a valid header CRC-8
// is passed without a decode, and so without the error value a decode allocates.
func TestFindNextFrameSkipsBareSyncCodes(t *testing.T) {
	_, si := oneFrameBytes(t)
	data := bytes.Repeat([]byte{0xFF, 0xF8}, 32<<10)
	var fr Frame
	var r bitio.Reader
	allocs := testing.AllocsPerRun(3, func() {
		budget := 1000
		FindNextFrame(&r, data, true, &budget, si, &fr)
	})
	if allocs > 50 {
		t.Errorf("%v allocations for %d sync codes, want at most 50", allocs, len(data)/2)
	}
}

// TestHeaderCRCMatchesDecode pins that headerCRCOK finds the CRC-8 where the header
// parser does. A header it wrongly turned down would hide a good frame from a seek.
func TestHeaderCRCMatchesDecode(t *testing.T) {
	si := flac.StreamInfo{SampleRate: 44100, Channels: 1, BitDepth: 16}
	for _, lead := range []byte{0x05, 0xC5, 0xE5, 0xF1, 0xF9, 0xFD, 0xFE, 0x85, 0xFF} {
		accepted := 0
		for b2 := range 256 {
			for n := 5; n <= 15; n++ { // the shortest and the longest header before its CRC-8
				data := bytes.Repeat([]byte{0x85}, 20) // 0x85 can continue a coded number
				copy(data, []byte{0xFF, 0xF8, byte(b2), 0x08, lead})
				data[n] = crc.Checksum8(data[:n])
				var hdr header
				if readHeader(bitio.NewReader(bytes.NewReader(data)), si, &hdr) != nil {
					continue
				}
				accepted++
				if !headerCRCOK(data) {
					t.Fatalf("% x: a valid header, passed over by the scan", data[:n+1])
				}
			}
		}
		if valid := lead != 0x85 && lead != 0xFF; valid != (accepted > 0) {
			t.Errorf("coded number starting with %#x: %d headers accepted, want some: %v", lead, accepted, valid)
		}
	}
}
