//go:build linux && (amd64 || arm64)

package i32

import (
	"testing"

	"github.com/tphakala/go-flac/internal/memtest"
)

// checkInside runs f and fails the test if it touches a guard page. A vector load from
// outside a block is otherwise invisible: the samples it adds meet zero coefficients at
// orders with padded groups, or are dropped, and the output stays correct.
func checkInside(t *testing.T, f func(), format string, args ...any) {
	t.Helper()
	if fault := memtest.Faults(f); fault != nil {
		t.Fatalf(format+": access outside the block: %v", append(args, fault)...)
	}
}

// TestLPCRestoreSIMD_StaysInsideBlock restores in place with the block flush
// against an inaccessible page, once at its start and once at its end.
func TestLPCRestoreSIMD_StaysInsideBlock(t *testing.T) {
	if !hasRestoreSIMD {
		t.Skip("no SIMD restore kernel on this CPU")
	}
	restore := func(block, coeffs []int32, place string) {
		fillLPCSamples(block)
		checkInside(t, func() { lpcRestoreSIMD(block, block, coeffs, 12) }, "order=%d n=%d %s", len(coeffs), len(block), place)
	}
	const pastHead = restoreScalarTaps + maxLPCRestoreOrder + 9
	atStart, atEnd := memtest.AfterGuard[int32](t, pastHead), memtest.BeforeGuard[int32](t, pastHead)
	for order := 1; order <= maxLPCRestoreOrder; order++ {
		coeffs := benchLPCCoeffs(order)
		for n := order + 1; n <= pastHead; n++ {
			restore(atStart[:n], coeffs, "at the start")
			restore(atEnd[pastHead-n:], coeffs, "at the end")
		}
	}
}

// TestEncodeKernels_StayInsideBlock is the same for the encoder's kernels, whose last
// block overlaps the one before it (the LPC residual) or stops short of a scalar tail
// (the fixed-predictor sums).
func TestEncodeKernels_StayInsideBlock(t *testing.T) {
	const pastHead, maxLen = 40, maxLPCRestoreOrder + 40
	startRes, startSrc := memtest.AfterGuard[int32](t, maxLen), memtest.AfterGuard[int32](t, maxLen)
	endRes, endSrc := memtest.BeforeGuard[int32](t, maxLen), memtest.BeforeGuard[int32](t, maxLen)
	fillLPCSamples(startSrc)
	fillLPCSamples(endSrc)
	for order := 1; order <= maxLPCRestoreOrder; order++ {
		coeffs := benchLPCCoeffs(order)
		for n := order + 1; n <= order+pastHead; n++ {
			checkInside(t, func() { lpcResidualEncodeI32(startRes[:n], startSrc[:n], coeffs, 12) },
				"LPC residual order=%d n=%d at the start", order, n)
			checkInside(t, func() { lpcResidualEncodeI32(endRes[maxLen-n:], endSrc[maxLen-n:], coeffs, 12) },
				"LPC residual order=%d n=%d at the end", order, n)
		}
	}

	const maxSums = 80
	start, end := memtest.AfterGuard[int32](t, maxSums), memtest.BeforeGuard[int32](t, maxSums)
	var sums [5]uint64
	for n := fixedAbsMinLen; n <= maxSums; n++ {
		checkInside(t, func() { FixedAbsSums(start[:n], &sums) }, "abs sums n=%d at the start", n)
		checkInside(t, func() { FixedAbsSums(end[maxSums-n:], &sums) }, "abs sums n=%d at the end", n)
	}
}
