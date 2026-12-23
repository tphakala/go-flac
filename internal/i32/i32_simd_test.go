//go:build amd64 || arm64

package i32

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"
)

// Shared helpers for the architecture-specific SIMD parity tests
// (i32_amd64_test.go, i32_arm64_test.go).

// fillPattern fills a/b with values that exercise sign and high bits so a
// lane-corrupting kernel cannot hide behind small positive integers.
func fillPattern(a, b []int32) {
	for i := range a {
		a[i] = int32(i*2) ^ math.MinInt32
		b[i] = int32(-(i*2 + 1))
	}
	if len(a) > 0 {
		a[0] = math.MinInt32
		b[0] = math.MaxInt32
	}
}

// paritySizes straddle both SIMD block sizes (4 lanes on NEON, 8 on AVX) so the
// vector body and the scalar tail are both covered on either architecture.
var paritySizes = []int{0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 100, 1000, 1023, 1024, 1025}

// TestLPCResidualEncodeDispatch_ParityWithGo runs the dispatcher over every order the
// kernels take and one more, at every length of the last, overlapping block, and with
// shifts on both sides of the AVX2 kernel's limit. On arm64 this covers the head in front
// of the kernel at every remainder of the order. The sums wrap: samples and coefficients
// are full-range.
func TestLPCResidualEncodeDispatch_ParityWithGo(t *testing.T) {
	const guard, sentinel = 8, 0x5A5A5A5A
	rng := rand.New(rand.NewSource(13))
	samples := randResiduals(rng, 4096, 32)
	got, want := make([]int32, len(samples)+guard), make([]int32, len(samples)+guard)
	for order := 1; order <= maxLPCRestoreOrder+1; order++ {
		coeffs := randResiduals(rng, order, 32)
		coeffs[rng.Intn(order)] = math.MinInt32
		check := func(n int, shift uint) {
			for i := range n + guard {
				got[i], want[i] = sentinel, sentinel
			}
			lpcResidualEncodeI32(got[:n], samples[:n], coeffs, shift)
			lpcResidualEncodeGo(want[:n], samples[:n], coeffs, shift)
			sameI32(t, got[:n+guard], want[:n+guard], func() string {
				return fmt.Sprintf("order=%d n=%d shift=%d", order, n, shift)
			})
		}
		for _, shift := range []uint{0, 1, 12, 31, 32, 33, 63} {
			for n := order + 1; n <= order+52; n++ {
				check(n, shift)
			}
		}
		check(len(samples), 12)
	}
}

// TestLPCResidualEncodeDispatch_Gate checks that the dispatcher runs the kernel with the
// CPU gate on and only Go with it off. Both give the same output, so it calls them in
// place, which LPCResidualEncode does not allow: the Go loop then predicts from residuals
// it has just written, while a kernel loads a whole block before it stores one.
func TestLPCResidualEncodeDispatch_Gate(t *testing.T) {
	saved := *encodeGate
	if !saved {
		t.Skip("no SIMD residual kernel on this CPU")
	}
	t.Cleanup(func() { *encodeGate = saved })
	samples := make([]int32, 100)
	fillLPCSamples(samples)
	coeffs := benchLPCCoeffs(8)
	inGo := slices.Clone(samples)
	lpcResidualEncodeGo(inGo, inGo, coeffs, 12)
	for _, gate := range []bool{true, false} {
		*encodeGate = gate
		got := slices.Clone(samples)
		lpcResidualEncodeI32(got, got, coeffs, 12)
		if ranGo := slices.Equal(got, inGo); ranGo == gate {
			t.Errorf("gate=%v: dispatcher ran Go = %v", gate, ranGo)
		}
	}
}
