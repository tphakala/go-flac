//go:build linux && (amd64 || arm64)

package i32

import (
	"testing"

	"github.com/tphakala/go-flac/internal/memtest"
)

// TestLPCRestoreSIMD_StaysInsideBlock restores in place with the block flush
// against an inaccessible page, once at its start and once at its end. A vector
// load from before the block is otherwise invisible: at orders with padded groups
// the samples it adds meet zero coefficients and the output stays correct.
func TestLPCRestoreSIMD_StaysInsideBlock(t *testing.T) {
	if !hasRestoreSIMD {
		t.Skip("no SIMD restore kernel on this CPU")
	}
	restore := func(block, coeffs []int32, place string) {
		fillLPCSamples(block)
		if fault := memtest.Faults(func() { lpcRestoreSIMD(block, block, coeffs, 12) }); fault != nil {
			t.Fatalf("order=%d n=%d %s: access outside the block: %v", len(coeffs), len(block), place, fault)
		}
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
