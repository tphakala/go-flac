package pcm

import (
	"github.com/tphakala/go-flac/internal/frame"
	simdi32 "github.com/tphakala/simd/i32"
)

// shiftSamples rescales every decoded sample of fr in place by shift bits: left for
// shift > 0 (widening, exact), arithmetic right for shift < 0 (narrowing, truncating
// toward negative infinity). shift is -31..31 and not 0.
func shiftSamples(fr *frame.Frame, shift int) {
	if shift > 0 {
		s := uint(shift)
		for _, c := range fr.Channels {
			c = c[:fr.BlockSize]
			for i, v := range c {
				c[i] = v << s
			}
		}
		return
	}
	for _, c := range fr.Channels {
		c = c[:fr.BlockSize]
		simdi32.ShiftRight(c, c, -shift)
	}
}
