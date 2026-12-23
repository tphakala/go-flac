package lpc

import (
	"math"
	"math/rand"
	"testing"
)

// TestAnalyzeLPCGenericParity pins that AnalyzeLPC gives the same plan for []int32, which
// it windows with a simd kernel, as for []int64 of the same values, which it windows in a
// scalar loop. The block lengths cover every tail of the kernel, and each short block comes
// after a longer one in the same Scratch, so a sample the kernel skips keeps an old value.
func TestAnalyzeLPCGenericParity(t *testing.T) {
	const maxBlock, maxOrder = 1024, 12
	rng := rand.New(rand.NewSource(1))
	sc := NewScratch(maxBlock, maxOrder)
	for _, full := range []bool{false, true} { // a random walk, or samples at either end of the range
		for _, n := range []int{1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 100, 101, 102, 103, 104, 105, 106, 107, 1000} {
			for _, length := range []int{maxBlock, n} {
				s32, s64, v := make([]int32, length), make([]int64, length), int32(0)
				for i := range s32 {
					v += int32(rng.Intn(2001) - 1000)
					if full {
						v = [2]int32{math.MinInt32, math.MaxInt32}[rng.Intn(2)]
					}
					s32[i], s64[i] = v, int64(v)
				}
				win := TukeyWindow(length, 0.5)
				var q32, q64 [32]int32
				o32, sh32, n32, ok32 := AnalyzeLPC(s32, win, maxOrder, 15, 32, sc, q32[:])
				o64, sh64, n64, ok64 := AnalyzeLPC(s64, win, maxOrder, 15, 32, sc, q64[:])
				if o32 != o64 || sh32 != sh64 || n32 != n64 || ok32 != ok64 || q32 != q64 {
					t.Errorf("full scale %v, %d samples: int32 gives order %d, shift %d, %v (%v), int64 order %d, shift %d, %v (%v)",
						full, length, o32, sh32, q32[:n32], ok32, o64, sh64, q64[:n64], ok64)
				}
			}
		}
	}
}
