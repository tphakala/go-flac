//go:build amd64 || arm64

package i32

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// TestLPCRestoreSIMD_ParityWithGo checks the SIMD restore against lpcRestoreGo
// at every order, including those the routing keeps on the scalar kernels. The
// block sizes run from the shortest LPCRestore dispatches past the longest scalar
// head (restoreScalarTaps + maxLPCRestoreOrder), so each order crosses from the
// all-scalar case into the kernel. Coefficients and residuals span the full int32
// range, so a swapped lane or a dropped tap changes the output.
func TestLPCRestoreSIMD_ParityWithGo(t *testing.T) {
	if !hasRestoreSIMD {
		t.Skip("no SIMD restore kernel on this CPU")
	}
	const pastHead = restoreScalarTaps + maxLPCRestoreOrder + 9
	sizes := make([]int, 0, pastHead)
	for n := 2; n <= pastHead; n++ {
		sizes = append(sizes, n)
	}
	sizes = append(sizes, 4096)
	const tail = 8 // sentinels past the block, one full AVX2 vector
	r := rand.New(rand.NewPCG(61, 67))
	for order := 1; order <= maxLPCRestoreOrder; order++ {
		coeffs := fillCoeffs(order, func(int) int32 { return int32(r.Uint32()) })
		coeffs[r.IntN(order)] = math.MinInt32
		for _, n := range sizes {
			if n <= order {
				continue // LPCRestore copies these without a kernel
			}
			res := make([]int32, n)
			for i := range res {
				res[i] = int32(r.Uint32())
			}
			res[r.IntN(n)] = math.MinInt32
			want := make([]int32, n+tail)
			constFill(math.MaxInt32)(want)
			got := slices.Clone(want)
			inPlace := slices.Clone(want)
			for _, shift := range []uint{0, 1, 12, 31, maxLPCShift} {
				label := func() string { return "order=" + itoa(order) + " n=" + itoa(n) + " shift=" + itoa(int(shift)) }
				lpcRestoreGo(want[:n], res, coeffs, shift)
				lpcRestoreSIMD(got[:n], res, coeffs, shift)
				sameI32(t, got, want, label)

				copy(inPlace, res)
				lpcRestoreSIMD(inPlace[:n], inPlace[:n], coeffs, shift)
				sameI32(t, inPlace, want, func() string { return "in place " + label() })
			}
		}
	}
}

// TestLPCRestoreSIMD_Gate forces the CPU gate off and checks that no order is
// reported as SIMD, and that LPCRestore still restores every order. Nothing else
// runs the fallback at orders 1 to 32 on arm64, where every CPU has NEON.
func TestLPCRestoreSIMD_Gate(t *testing.T) {
	saved := hasRestoreSIMD
	hasRestoreSIMD = false
	t.Cleanup(func() { hasRestoreSIMD = saved })
	if got := FirstSIMDRestoreOrder(); got != 0 {
		t.Errorf("FirstSIMDRestoreOrder() = %d with the gate off, want 0", got)
	}
	t.Run("fallback parity", TestLPCRestoreDispatch_ParityWithGo)
}

// BenchmarkLPCRestoreSIMDOrder times the SIMD restore directly, whatever
// LPCRestore routes, so its side of the scalar cutovers stays measurable. n1000
// compares with the scalar and narrow_scalar benchmarks, n4096 is the usual FLAC
// block size.
func BenchmarkLPCRestoreSIMDOrder(b *testing.B) {
	if !hasRestoreSIMD {
		b.Skip("no SIMD restore kernel on this CPU")
	}
	for _, order := range []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 20, 21, 28, 32} {
		coeffs := benchLPCCoeffs(order)
		for _, n := range []int{benchN, 4096} {
			src, dst := benchSrcDstN(n)
			b.Run("o"+itoa(order)+"/n"+itoa(n), func(b *testing.B) {
				b.SetBytes(int64(n) * 4 * 2)
				for b.Loop() {
					lpcRestoreSIMD(dst, src, coeffs, 12)
				}
			})
		}
	}
}
