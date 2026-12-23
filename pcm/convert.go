package pcm

import (
	"github.com/tphakala/go-flac/internal/frame"
	simdi32 "github.com/tphakala/simd/i32"
)

// shiftSamples rescales every decoded sample of fr in place by shift bits: left for
// shift > 0 (widening, exact), arithmetic right for shift < 0 (narrowing, truncating
// toward negative infinity). shift is -31..31.
func shiftSamples(fr *frame.Frame, shift int) {
	for _, c := range fr.Channels {
		if shift > 0 {
			simdi32.ShiftLeft(c, c, shift)
		} else {
			simdi32.ShiftRight(c, c, -shift)
		}
	}
}
