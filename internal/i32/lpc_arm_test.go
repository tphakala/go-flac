//go:build arm

package i32

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestLPCRestoreArm_MatchesGo checks lpcRestoreI32 (lpcRestoreAsm) against
// lpcRestoreGo across shift boundaries (including 31 and the >=32 fallback),
// extreme int32 values, exact in-place aliasing, and tail sentinels.
func TestLPCRestoreArm_MatchesGo(t *testing.T) {
	const sentinel int32 = 0x5a5a5a5a
	orders := []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 32, 33}
	shifts := []uint{0, 1, 15, 31, 32, 33, 63, 64}
	rng := rand.New(rand.NewPCG(0x1234, 0x5678))

	for _, order := range orders {
		coeffs := make([]int32, order)
		for i := range coeffs {
			coeffs[i] = int32(rng.IntN(8001) - 4000)
		}
		if order >= 2 {
			coeffs[0] = math.MaxInt32
			coeffs[1] = math.MinInt32
		}
		for _, n := range []int{0, 1, max(0, order-1), order, order + 1, order + 2, 64} {
			res := make([]int32, n)
			for i := range res {
				res[i] = int32(rng.Uint32())
			}
			if n >= 2 {
				res[0] = math.MinInt32
				res[1] = math.MaxInt32
			}
			resCopy := append([]int32(nil), res...)
			for _, shift := range shifts {
				want := make([]int32, n)
				lpcRestoreGo(want, res, coeffs, shift)

				// Two-buffer with tail sentinel.
				gotBuf := make([]int32, n+1)
				gotBuf[n] = sentinel
				lpcRestoreI32(gotBuf[:n], res, coeffs, shift)
				if gotBuf[n] != sentinel {
					t.Fatalf("order=%d n=%d shift=%d: overwrote sentinel", order, n, shift)
				}
				for i := range n {
					if gotBuf[i] != want[i] {
						t.Fatalf("two-buf order=%d n=%d shift=%d i=%d: got %d want %d", order, n, shift, i, gotBuf[i], want[i])
					}
					if res[i] != resCopy[i] {
						t.Fatalf("order=%d n=%d shift=%d: mutated residual[%d]", order, n, shift, i)
					}
				}

				// In-place aliasing (out == residual).
				inPlace := append([]int32(nil), res...)
				lpcRestoreI32(inPlace, inPlace, coeffs, shift)
				for i := range n {
					if inPlace[i] != want[i] {
						t.Fatalf("in-place order=%d n=%d shift=%d i=%d: got %d want %d", order, n, shift, i, inPlace[i], want[i])
					}
				}
			}
		}
	}
}
