//go:build linux

// Package memtest gives tests slices in places where a wrong load or store faults.
package memtest

import (
	"os"
	"runtime/debug"
	"syscall"
	"testing"
	"unsafe"
)

// BeforeGuard returns n zeroed elements, at least one, followed by a page that can be
// neither read nor written. A kernel that loads past the end of its input and drops the
// value still returns the right result, so only a fault shows the read; see Faults.
//
// The memory is unmapped when the test ends. A test that sweeps many lengths should map
// the longest one and reslice it: a mapping per length can run into the kernel's limit.
func BeforeGuard[T any](tb testing.TB, n int) []T {
	tb.Helper()
	data, size := guarded[T](tb, n)
	return unsafe.Slice((*T)(unsafe.Pointer(&data[len(data)-size])), n)
}

// AfterGuard is BeforeGuard with the guard page in front of the elements.
func AfterGuard[T any](tb testing.TB, n int) []T {
	tb.Helper()
	data, _ := guarded[T](tb, n)
	return unsafe.Slice((*T)(unsafe.Pointer(&data[0])), n)
}

// Faults runs f and returns what it panicked with, or nil. An access to a guard page
// panics in f instead of killing the test binary.
func Faults(f func()) (fault any) {
	defer debug.SetPanicOnFault(debug.SetPanicOnFault(true))
	defer func() { fault = recover() }()
	f()
	return nil
}

// guarded maps whole pages for n elements between two guard pages. It returns those pages
// and the size of the elements in bytes.
func guarded[T any](tb testing.TB, n int) (data []byte, size int) {
	tb.Helper()
	var elem T
	size = n * int(unsafe.Sizeof(elem))
	page := os.Getpagesize()
	end := page + (size+page-1)/page*page
	mem, err := syscall.Mmap(-1, 0, end+page, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		tb.Fatalf("mmap: %v", err)
	}
	tb.Cleanup(func() {
		if err := syscall.Munmap(mem); err != nil {
			tb.Errorf("munmap: %v", err)
		}
	})
	for _, guard := range [][]byte{mem[:page], mem[end:]} {
		if err := syscall.Mprotect(guard, syscall.PROT_NONE); err != nil {
			tb.Fatalf("mprotect: %v", err)
		}
	}
	return mem[page:end], size
}
