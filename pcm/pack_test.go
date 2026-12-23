package pcm

import (
	"bytes"
	"testing"

	"github.com/tphakala/go-flac/internal/frame"
)

// TestDeinterleaveMatchesScalar is TestAppendPackedMatchesScalar in the other direction.
func TestDeinterleaveMatchesScalar(t *testing.T) {
	for bytesPS := 1; bytesPS <= 4; bytesPS++ {
		for _, nch := range []int{1, 2, 3} {
			for _, n := range []int{0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 4095, 4096, 4097} {
				src := make([]byte, bytesPS*nch*n)
				for i := range src {
					src[i] = byte(i*197 + i>>8 + 11) // both signs, no short period
				}
				got := make([][]int32, nch)
				for c := range got {
					got[c] = make([]int32, n)
				}
				deinterleaveSamples(got, src, bytesPS)
				for i, want := range unpackLE(src, bytesPS) {
					if v := got[i%nch][i/nch]; v != want {
						t.Fatalf("%d bytes per sample, channels=%d n=%d: sample %d of channel %d = %d, want %d", bytesPS, nch, n, i/nch, i%nch, v, want)
					}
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
