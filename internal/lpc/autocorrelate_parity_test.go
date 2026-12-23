package lpc

import (
	"math"
	"math/rand"
	"testing"

	"github.com/tphakala/simd/f64"
)

// TestAutocorrelateSIMDParity asserts the SIMD-accelerated f64.Autocorrelate
// used by AnalyzeLPC is bit-for-bit identical to the scalar autocorrelateInto
// reference across realistic windowed blocks and the full LPC order range. This
// is the contract that keeps the quantized LPC coefficients, and therefore the
// encoded stream, byte-identical whether or not SIMD is active.
//
// Run it both ways to cover the kernel and the pure-Go fallback:
//
//	go test ./internal/lpc/
//	SIMD_DISABLE=all go test -count=1 ./internal/lpc/   (forces the fallback)
func TestAutocorrelateSIMDParity(t *testing.T) {
	rng := rand.New(rand.NewSource(0x10C))
	// Block sizes span the FLAC subset (and the short-block fallback); maxLag
	// spans every supported LPC order plus the multiples-of-4/2 lane boundaries.
	blockSizes := []int{1, 2, 3, 4, 8, 9, 12, 15, 16, 31, 32, 33, 192, 576, 1152, 4096, 4608}
	maxLags := []int{0, 1, 2, 3, 4, 8, 11, 12, 16, 31, 32}

	for _, n := range blockSizes {
		// Windowed PCM: integer samples shaped by a Tukey(0.5) window, what AnalyzeLPC
		// feeds the autocorrelation. The window is cut from a longer one, without the
		// zeros at its ends, which would hide a kernel that gets the last sample wrong.
		win := TukeyWindow(n+2, 0.5)[1 : n+1]
		for range 25 {
			x := make([]float64, n)
			for i := range x {
				s := float64(rng.Intn(1<<24) - (1 << 23)) // up to 24-bit PCM
				x[i] = s * win[i]
			}
			for _, maxLag := range maxLags {
				if maxLag >= n {
					continue
				}
				want := make([]float64, maxLag+1)
				autocorrelateInto(want, x, maxLag)

				got := make([]float64, maxLag+1)
				f64.Autocorrelate(got, x, maxLag)

				for lag := range want {
					if math.Float64bits(got[lag]) != math.Float64bits(want[lag]) {
						t.Fatalf("n=%d maxLag=%d lag=%d: SIMD=%v (%#x) scalar=%v (%#x)",
							n, maxLag, lag, got[lag], math.Float64bits(got[lag]),
							want[lag], math.Float64bits(want[lag]))
					}
				}
			}
		}
	}
}

// TestWindowSIMDParity asserts that f64.Int32ToFloat64Mul, which AnalyzeLPC windows
// []int32 samples with, gives the bits of the scalar product it replaces, for every tail
// length of its kernels and for samples at both ends of the range. The weights are random,
// because the zeros at the ends of a Tukey window would hide a wrong last sample, and dst
// starts as NaN, so an entry the kernel leaves out shows up.
func TestWindowSIMDParity(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for n := range 100 {
		samples, window, got := make([]int32, n), make([]float64, n), make([]float64, n)
		for i := range samples {
			samples[i] = [...]int32{math.MinInt32, math.MaxInt32, int32(rng.Uint32())}[rng.Intn(3)]
			window[i], got[i] = rng.Float64(), math.NaN()
		}
		f64.Int32ToFloat64Mul(got, samples, window)
		for i, s := range samples {
			if want := float64(s) * window[i]; math.Float64bits(got[i]) != math.Float64bits(want) {
				t.Fatalf("n=%d: product %d is %v, want %v", n, i, got[i], want)
			}
		}
	}
}
