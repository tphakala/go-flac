package pcm

import (
	"bytes"
	"slices"
	"testing"

	"github.com/tphakala/go-flac/internal/frame"
)

func TestDeinterleaveInverseOfPack(t *testing.T) {
	for _, bytesPS := range []int{1, 2, 3, 4} {
		const nch, bs = 2, 64
		// Use int64 so 1<<31 does not overflow when bytesPS==4.
		lim := int64(1) << (8*bytesPS - 1)
		ch := make([][]int32, nch)
		for c := range ch {
			ch[c] = make([]int32, bs)
			for i := range ch[c] {
				v := int32(int64(i*37+c*13)%(2*lim) - lim) // span the signed range
				ch[c][i] = v
			}
		}
		fr := &frame.Frame{BlockSize: bs, Channels: ch}
		packed := appendPacked(nil, fr, bytesPS)

		got := make([][]int32, nch)
		for c := range got {
			got[c] = make([]int32, bs)
		}
		deinterleaveSamples(got, packed, bs, nch, bytesPS)
		for c := range ch {
			for i := range ch[c] {
				if got[c][i] != ch[c][i] {
					t.Fatalf("bytesPS=%d ch=%d i=%d: got %d, want %d", bytesPS, c, i, got[c][i], ch[c][i])
				}
			}
		}
	}
}

// TestDeinterleave16MonoAllValues exhaustively checks the 16-bit mono fast path
// against every possible little-endian sample pattern, pinning sign extension
// for all 65536 values including 0x8000 (min), 0x7FFF (max), and 0xFFFF (-1).
func TestDeinterleave16MonoAllValues(t *testing.T) {
	const n = 1 << 16
	src := make([]byte, 2*n)
	for v := range n {
		src[2*v] = byte(v)
		src[2*v+1] = byte(v >> 8)
	}
	got := make([]int32, n)
	deinterleave16Mono(got, src, n)
	for v := range n {
		want := int32(int16(uint16(v))) //nolint:gosec // v < 1<<16 by loop bound
		if got[v] != want {
			t.Fatalf("v=%#04x: got %d, want %d", v, got[v], want)
		}
	}
}

// TestDeinterleave16MonoTails exercises the scalar tail of the unrolled mono
// loop across block sizes that are not multiples of the unroll factor.
func TestDeinterleave16MonoTails(t *testing.T) {
	for _, n := range []int{0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 63, 64, 65, 255, 256, 4095, 4096, 4097} {
		src := make([]byte, 2*n)
		for i := range src {
			src[i] = byte(i*131 + 7) // deterministic, spans negative samples
		}
		want := make([]int32, n)
		for i := range n {
			want[i] = int32(int16(uint16(src[2*i]) | uint16(src[2*i+1])<<8))
		}
		got := make([]int32, n)
		deinterleave16Mono(got, src, n)
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("n=%d i=%d: got %d, want %d", n, i, got[i], want[i])
			}
		}
	}
}

// TestDeinterleave16StereoAllValues exhaustively checks the 16-bit stereo fast
// path. Each sample index carries a distinct left value and a scrambled right
// value so a channel swap or shared-load bug cannot pass.
func TestDeinterleave16StereoAllValues(t *testing.T) {
	const n = 1 << 16
	src := make([]byte, 4*n)
	scramble := func(i int) int { return (i * 0x9E37) & 0xFFFF }
	for i := range n {
		l, r := i, scramble(i)
		src[4*i] = byte(l)
		src[4*i+1] = byte(l >> 8)
		src[4*i+2] = byte(r)
		src[4*i+3] = byte(r >> 8)
	}
	left := make([]int32, n)
	right := make([]int32, n)
	deinterleave16Stereo(left, right, src, n)
	for i := range n {
		wl := int32(int16(uint16(i)))           //nolint:gosec // i < 1<<16
		wr := int32(int16(uint16(scramble(i)))) //nolint:gosec // masked to 16 bits
		if left[i] != wl || right[i] != wr {
			t.Fatalf("i=%#04x: got L=%d R=%d, want L=%d R=%d", i, left[i], right[i], wl, wr)
		}
	}
}

// TestDeinterleave16StereoTails exercises the scalar tail of the unrolled stereo
// loop across block sizes that are not multiples of the unroll factor.
func TestDeinterleave16StereoTails(t *testing.T) {
	for _, n := range []int{0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 63, 64, 65, 255, 256, 4095, 4096, 4097} {
		src := make([]byte, 4*n)
		for i := range src {
			src[i] = byte(i*197 + 11) // deterministic, spans negative samples
		}
		wantL := make([]int32, n)
		wantR := make([]int32, n)
		for i := range n {
			wantL[i] = int32(int16(uint16(src[4*i]) | uint16(src[4*i+1])<<8))
			wantR[i] = int32(int16(uint16(src[4*i+2]) | uint16(src[4*i+3])<<8))
		}
		gotL := make([]int32, n)
		gotR := make([]int32, n)
		deinterleave16Stereo(gotL, gotR, src, n)
		for i := range n {
			if gotL[i] != wantL[i] || gotR[i] != wantR[i] {
				t.Fatalf("n=%d i=%d: got L=%d R=%d, want L=%d R=%d", n, i, gotL[i], gotR[i], wantL[i], wantR[i])
			}
		}
	}
}

// TestDeinterleave24MatchesGeneric checks the 24-bit fast paths against the byte
// unpacker. The sizes put the end of src at every offset from the last 64-bit
// load, and src has no spare capacity, so a load past the end panics.
func TestDeinterleave24MatchesGeneric(t *testing.T) {
	sizes := []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 4095, 4096, 4097}
	for _, nch := range []int{1, 2} {
		for _, n := range sizes {
			src := make([]byte, 3*nch*n)
			for i := range src {
				src[i] = byte(i*197 + i>>8 + 11) // both signs, no short period
			}
			var got, want [2][]int32
			for c := range nch {
				got[c], want[c] = make([]int32, n), make([]int32, n)
			}
			deinterleaveSamplesGeneric(want[:nch], src, n, nch, 3)
			if nch == 1 {
				deinterleave24Mono(got[0], src, n)
			} else {
				deinterleave24Stereo(got[0], got[1], src, n)
			}
			for c := range nch {
				if !slices.Equal(got[c], want[c]) {
					t.Fatalf("%d channels, n=%d: channel %d differs from the generic unpacker", nch, n, c)
				}
			}
		}
	}
}

// TestAppendPackedMatchesScalar pins appendPacked at every sample width, on top of a
// non-empty prefix, for mono, stereo and the byte loops. The samples use all 32 bits, so
// bits that leak from one sample into the next show up, and the channels differ, so a
// swap does too.
func TestAppendPackedMatchesScalar(t *testing.T) {
	prefix := []byte{0xDE, 0xAD, 0xBE, 0xEF, 0x55}
	for bytesPS := 1; bytesPS <= 4; bytesPS++ {
		for _, nch := range []int{1, 2, 3} {
			for _, n := range []int{0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 4095, 4096, 4097} {
				fr := &frame.Frame{BlockSize: n, Channels: make([][]int32, nch)}
				for c := range fr.Channels {
					fr.Channels[c] = make([]int32, n)
				}
				samples := make([]int32, 0, n*nch)
				for i := range n {
					for c := range nch {
						v := int32(uint32(i*nch+c+1) * 0x9E3779B1) // scrambled, about half of them negative
						fr.Channels[c][i] = v
						samples = append(samples, v)
					}
				}
				want := append(bytes.Clone(prefix), packLE(samples, 8*bytesPS)...)
				if got := appendPacked(bytes.Clone(prefix), fr, bytesPS); !bytes.Equal(got, want) {
					t.Errorf("%d bytes per sample, channels=%d n=%d: packed bytes differ from the scalar reference", bytesPS, nch, n)
				}
			}
		}
	}
}
