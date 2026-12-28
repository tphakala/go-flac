//go:build amd64

package bitio

import (
	"testing"

	"github.com/tphakala/simd/cpu"
)

// TestRiceKernelGates pins the CPU features the kernels are dispatched on. Every CPU in CI has
// all of them, so only the runs that mask one can see a gate that stopped testing for it.
func TestRiceKernelGates(t *testing.T) {
	if want := cpu.X86.AVX2 && cpu.X86.BMI2; hasRiceWriteKernel != want {
		t.Errorf("hasRiceWriteKernel = %v, want %v", hasRiceWriteKernel, want)
	}
	if want := cpu.X86.AVX2 && cpu.X86.BMI2 && cpu.X86.LZCNT; hasRiceReadKernel != want {
		t.Errorf("hasRiceReadKernel = %v, want %v", hasRiceReadKernel, want)
	}
}
