package i32

import (
	"math"
	"math/rand"
	"testing"
)

// Tests for the Rice zigzag cost search (ZigzagSumMax, RiceSums8).
//
// zigzag maps a signed residual to its unsigned Rice symbol,
// zigzag(r) = (r<<1) ^ (r>>31): 0,-1,1,-2,2 -> 0,1,2,3,4.

// maxRiceParam is the largest parameter FLAC's 5-bit partition method can encode.
const maxRiceParam = 30

// zigzag is the scalar reference fold used by the oracles below.
func zigzag(r int32) uint64 {
	return uint64(uint32((r << 1) ^ (r >> 31)))
}

func zigzagSum(res []int32) (sum uint64) {
	for _, r := range res {
		sum += zigzag(r)
	}
	return sum
}

// randResiduals returns n residuals over the full range of a bits-wide integer.
func randResiduals(rng *rand.Rand, n int, bits uint) []int32 {
	res := make([]int32, n)
	for i := range res {
		res[i] = int32(rng.Uint32()) >> (32 - bits)
	}
	return res
}

// checkRiceSums8 compares RiceSums8 with an oracle that adds one shifted symbol at
// a time. sums starts out as junk with a guard word on either side: the planner
// does not clear its rows, and an empty partition has to read as zeros.
func checkRiceSums8(t *testing.T, res []int32, kLo uint) {
	t.Helper()
	const junk = 0xDEADBEEFDEADBEEF
	var buf [10]uint64
	for i := range buf {
		buf[i] = junk
	}
	RiceSums8((*[8]uint64)(buf[1:]), res, kLo, zigzagSum(res))
	want := [10]uint64{0: junk, 9: junk}
	for _, r := range res {
		for j := range uint(8) {
			want[1+j] += zigzag(r) >> (kLo + j)
		}
	}
	if buf != want {
		t.Fatalf("n=%d kLo=%d: guard, sums, guard =\n%d, want\n%d", len(res), kLo, buf, want)
	}
}

func TestRiceSums8(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for _, n := range []int{0, 1, 3, 4, 5, 7, 8, 9, 11, 12, 15, 16, 17, 100, 1000} {
		// 32-bit residuals mostly exceed 32-bit totals, 12-bit ones never do.
		for _, bits := range []uint{12, 32} {
			res := randResiduals(rng, n, bits)
			for kLo := range uint(maxRiceParam + 1) {
				checkRiceSums8(t, res, kLo)
			}
		}
	}
	// Totals of 2^32-1, the largest a 32-bit lane holds, and of 2^32, both in one
	// lane and spread over two. zigzag(MinInt32) is 2^32-1 and zigzag(-1) is 1.
	for _, extra := range []int{-1, 8, 1} {
		res := make([]int32, 16)
		res[0] = math.MinInt32
		if extra >= 0 {
			res[extra] = -1
		}
		checkRiceSums8(t, res, 0)
	}
}

func checkZigzagSumMax(t *testing.T, res []int32) {
	t.Helper()
	var wantMax uint64
	for _, r := range res {
		wantMax = max(wantMax, zigzag(r))
	}
	sum, maxU := ZigzagSumMax(res)
	if want := zigzagSum(res); sum != want || uint64(maxU) != wantMax {
		t.Fatalf("n=%d: ZigzagSumMax = (%d, %d), want (%d, %d)", len(res), sum, maxU, want, wantMax)
	}
}

func TestZigzagSumMax(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for _, n := range []int{0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100, 1000, 1025} {
		checkZigzagSumMax(t, randResiduals(rng, n, 32))
	}
	// A unique maximum at every position of an 8-block, a 4-block and a scalar
	// tail. MinInt32 folds to 2^32-1, which a signed compare takes for -1.
	for i := range 15 {
		for _, extreme := range []int32{math.MinInt32, 1000} {
			res := randResiduals(rng, 15, 8)
			res[i] = extreme
			checkZigzagSumMax(t, res)
		}
	}
}

func TestRiceAllocFree(t *testing.T) {
	res := randResiduals(rand.New(rand.NewSource(1)), 1024, 12)
	var sums [8]uint64
	if got := testing.AllocsPerRun(100, func() { RiceSums8(&sums, res, 5, zigzagSum(res)) }); got != 0 {
		t.Errorf("RiceSums8 allocated %v times per run, want 0", got)
	}
	if got := testing.AllocsPerRun(100, func() { ZigzagSumMax(res) }); got != 0 {
		t.Errorf("ZigzagSumMax allocated %v times per run, want 0", got)
	}
}
