//go:build linux && (amd64 || arm64)

package i32

import (
	"os"
	"runtime/debug"
	"syscall"
	"testing"
	"unsafe"
)

// TestLPCRestoreSIMD_StaysInsideBlock restores in place with the block flush
// against an inaccessible page, once at its start and once at its end. A vector
// load from before the block is otherwise invisible: at orders with padded groups
// the samples it adds meet zero coefficients and the output stays correct.
func TestLPCRestoreSIMD_StaysInsideBlock(t *testing.T) {
	if !hasRestoreSIMD {
		t.Skip("no SIMD restore kernel on this CPU")
	}
	page := os.Getpagesize()
	mem, err := syscall.Mmap(-1, 0, 3*page, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		t.Fatalf("mmap: %v", err)
	}
	t.Cleanup(func() {
		if err := syscall.Munmap(mem); err != nil {
			t.Errorf("munmap: %v", err)
		}
	})
	for _, guard := range [][]byte{mem[:page], mem[2*page:]} {
		if err := syscall.Mprotect(guard, syscall.PROT_NONE); err != nil {
			t.Fatalf("mprotect: %v", err)
		}
	}
	middle := unsafe.Slice((*int32)(unsafe.Pointer(&mem[page])), page/4)

	// An access to a guard page panics instead of killing the test binary.
	defer debug.SetPanicOnFault(debug.SetPanicOnFault(true))
	restore := func(block, coeffs []int32, place string) {
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("order=%d n=%d %s: access outside the block: %v", len(coeffs), len(block), place, r)
			}
		}()
		fillLPCSamples(block)
		lpcRestoreSIMD(block, block, coeffs, 12)
	}
	const pastHead = restoreScalarTaps + maxLPCRestoreOrder + 9
	for order := 1; order <= maxLPCRestoreOrder; order++ {
		coeffs := benchLPCCoeffs(order)
		for n := order + 1; n <= pastHead; n++ {
			restore(middle[:n], coeffs, "at the start")
			restore(middle[len(middle)-n:], coeffs, "at the end")
		}
	}
}
