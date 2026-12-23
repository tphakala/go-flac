//go:build linux

package memtest

import (
	"os"
	"runtime/debug"
	"testing"
	"unsafe"
)

// faults reports whether reading the byte at p faults.
func faults(p unsafe.Pointer) (fault bool) {
	defer debug.SetPanicOnFault(debug.SetPanicOnFault(true))
	defer func() { fault = recover() != nil }()
	sink = *(*byte)(p)
	return false
}

var sink byte

// TestGuards checks that every element can be written, and that the byte right after the
// last one or right before the first one cannot be read.
func TestGuards(t *testing.T) {
	perPage := os.Getpagesize() / 4
	for _, n := range []int{1, 3, perPage - 1, perPage, perPage + 1} {
		before, after := BeforeGuard[int32](t, n), AfterGuard[int32](t, n)
		for i := range n {
			before[i], after[i] = 1, 1
		}
		if !faults(unsafe.Add(unsafe.Pointer(&before[n-1]), 4)) {
			t.Errorf("BeforeGuard(%d): the byte after the last element can be read", n)
		}
		if !faults(unsafe.Add(unsafe.Pointer(&after[0]), -1)) {
			t.Errorf("AfterGuard(%d): the byte before the first element can be read", n)
		}
	}
}
